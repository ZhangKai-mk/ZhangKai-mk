#include "snapshot_service.hpp"

#include <string>

#include "image_probe.hpp"
#include "../json_models.hpp"

namespace app::services {
namespace {

// 与 Python 的 message[:512] 等价。
//
// ⚠️ 必须按**字符**而不是字节截断：VARCHAR(512) 在 utf8mb4 下算的是字符数，
// 而一个中文字符占 3 字节。如果按字节截断，会把一个汉字劈成半个 ——
// 那半个字节序列写入 MySQL 时要么报错，要么变成乱码。
std::string truncate_chars(const std::string& text, std::size_t limit) {
    std::size_t count = 0;
    std::size_t index = 0;
    while (index < text.size() && count < limit) {
        const auto byte = static_cast<unsigned char>(text[index]);
        // 只在 UTF-8 首字节处计数（首字节不以 10 开头）
        if ((byte & 0xC0) != 0x80) ++count;
        ++index;
    }
    if (index >= text.size()) return text;
    // 回退到字符边界，保证不会截出半个字符
    while (index > 0 && (static_cast<unsigned char>(text[index]) & 0xC0) == 0x80) --index;
    return text.substr(0, index);
}

}  // namespace

const char* SnapshotService::meta_columns() {
    // 顺序 = SnapshotMeta 的字段声明顺序，这样 SELECT 出来直接按序放进 JSON 就对
    return "id, alarm_id, camera_id, alarm_type, confidence, message, "
           "width, height, mime_type, image_size, created_at";
}

http::Json SnapshotService::to_meta(const db::Result& result, std::size_t row) {
    using app::db::value_or_empty;
    http::Json meta = http::Json::object();

    // id / alarm_id / width / height / image_size 是数值列，
    // 用 get_int 而不是 get —— get 返回的是原始字符串，JSON 里会变成 "92" 而不是 92。
    const auto id = result.get_int(row, "id");
    meta["id"] = id.has_value() ? http::Json(*id) : http::Json(nullptr);

    // alarm_id / confidence / width / height / mime_type / message 都可为空
    const auto alarm_id = result.get_int(row, "alarm_id");
    meta["alarm_id"] = alarm_id.has_value() ? http::Json(*alarm_id) : http::Json(nullptr);

    meta["camera_id"] = value_or_empty(result.get(row, "camera_id"));
    meta["alarm_type"] = value_or_empty(result.get(row, "alarm_type"));

    // confidence 是 FLOAT 列：必须走 get_double。
    // （第 1 阶段踩过：用两阶段 fetch_column 读 FLOAT 会得到 null）
    const auto confidence = result.get_double(row, "confidence");
    meta["confidence"] = confidence.has_value() ? http::Json(*confidence) : http::Json(nullptr);

    // message 是 VARCHAR(512) DEFAULT NULL：NULL 与空串是两种不同的值，
    // 不能统一成 ""。get() 返回 nullopt 表示 SQL NULL。
    const auto message = result.get(row, "message");
    meta["message"] = message.has_value() ? http::Json(*message) : http::Json(nullptr);

    const auto width = result.get_int(row, "width");
    meta["width"] = width.has_value() ? http::Json(*width) : http::Json(nullptr);
    const auto height = result.get_int(row, "height");
    meta["height"] = height.has_value() ? http::Json(*height) : http::Json(nullptr);

    const auto mime_type = result.get(row, "mime_type");
    meta["mime_type"] = mime_type.has_value() ? http::Json(*mime_type) : http::Json(nullptr);

    const auto image_size = result.get_int(row, "image_size");
    meta["image_size"] = image_size.has_value() ? http::Json(*image_size) : http::Json(nullptr);

    // created_at：DATETIME → "2026-09-23T02:29:57"（**不带 Z**）。
    // 与 Python 的 naive datetime 序列化一致；只有 MQTT 载荷才带 Z。
    meta["created_at"] = http::Json(app::models::iso_without_zone(result.get(row, "created_at")));
    return meta;
}

SnapshotCreated SnapshotService::create(const std::string& camera_id,
                                        const std::string& alarm_type,
                                        const std::string& image_base64,
                                        const std::string& message, double confidence,
                                        const std::optional<std::int64_t>& alarm_id) {
    // 校验放在最前面：不合法就直接抛，不碰数据库
    ImageProbeResult probe;
    std::string error;
    if (!decode_and_validate_image(image_base64, probe, error)) {
        throw SnapshotError(error);
    }

    const std::string trimmed = truncate_chars(message, 512);

    db::DbConn conn = pool_.acquire();
    const auto result = conn.execute(
        "INSERT INTO alarm_snapshots"
        " (camera_id, alarm_type, message, confidence, alarm_id,"
        "  width, height, mime_type, image_size, image, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, UTC_TIMESTAMP())",
        {db::Param::text(camera_id),
         db::Param::text(alarm_type),
         db::Param::text(trimmed),
         db::Param::of(confidence),
         alarm_id.has_value() ? db::Param::of(*alarm_id) : db::Param::null(),
         db::Param::of(static_cast<std::int64_t>(probe.width)),
         db::Param::of(static_cast<std::int64_t>(probe.height)),
         db::Param::text(probe.mime_type),
         db::Param::of(static_cast<std::int64_t>(probe.bytes.size())),
         db::Param::blob(probe.bytes),
         // 不传 created_at 参数：SQL 里用 UTC_TIMESTAMP() 生成。
         // 为什么不用 C++ 侧的时间字符串：MySQL 的 DATETIME 无时区语义，
         // 而库连接可能带会话时区；用 UTC_TIMESTAMP() 让"谁写入"和"写什么"
         // 都发生在同一处，避免两边时区认知不一致。
         // （Python 版用的是 ORM 的 default=datetime.utcnow，同样是 UTC 无时区）
         });

    if (!result.ok) {
        throw SnapshotError("截图写入失败: " + result.error);
    }

    SnapshotCreated created;
    created.id = static_cast<std::int64_t>(conn.last_insert_id());
    created.camera_id = camera_id;
    created.alarm_type = alarm_type;
    created.image_size = static_cast<std::int64_t>(probe.bytes.size());

    // 回读 created_at：不能自己拼时间字符串，必须读库里的值，
    // 否则响应里的时间与行里存的时间可能差几毫秒（甚至因时区而差几小时）。
    const auto rows = conn.query(
        "SELECT created_at FROM alarm_snapshots WHERE id = ?",
        {db::Param::of(created.id)});
    if (rows.ok && rows.size() > 0) {
        created.created_at = app::models::iso_without_zone(rows.get(0, "created_at"));
    }
    return created;
}

std::pair<std::int64_t, std::vector<http::Json>> SnapshotService::list(
    const std::string& camera_id, const std::string& alarm_type, int limit, int offset) {
    db::DbConn conn = pool_.acquire();

    // 过滤条件的拼装：空串等于不过滤（Python 的 `if camera_id:`）
    std::string where;
    std::vector<db::Param> params;
    if (!camera_id.empty()) {
        where += " AND camera_id = ?";
        params.push_back(db::Param::text(camera_id));
    }
    if (!alarm_type.empty()) {
        where += " AND alarm_type = ?";
        params.push_back(db::Param::text(alarm_type));
    }

    // total 用的是**过滤后**的总数（未分页），与 Python 的 query.count() 一致 ——
    // 前端靠它算页数，如果这里用错成"当前页条数"，分页器会永远只有一页
    std::int64_t total = 0;
    {
        const auto count_params = params;  // 计数与列表用同一套过滤条件
        std::string count_sql = "SELECT COUNT(*) AS c FROM alarm_snapshots WHERE 1 = 1";
        count_sql += where;
        const auto rows = conn.query(count_sql, count_params);
        if (rows.ok && rows.size() > 0) {
            total = rows.get_int(0, "c").value_or(0);
        }
    }

    // 元数据列：绝不包含 image（见头文件说明）
    std::string sql = "SELECT ";
    sql += meta_columns();
    sql += " FROM alarm_snapshots WHERE 1 = 1";
    sql += where;
    // 排序必须带 id 作为第二关键字：created_at 只精确到秒，
    // 同一秒内插入的多条记录如果只按时间排，顺序是不确定的，
    // 翻页时会出现"某条记录重复出现、另一条永不出现"。
    sql += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?";
    params.push_back(db::Param::of(static_cast<std::int64_t>(limit)));
    params.push_back(db::Param::of(static_cast<std::int64_t>(offset)));

    std::vector<http::Json> items;
    const auto rows = conn.query(sql, params);
    if (rows.ok) {
        items.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            items.push_back(to_meta(rows, i));
        }
    }
    return {total, std::move(items)};
}

std::optional<http::Json> SnapshotService::get(std::int64_t snapshot_id) {
    db::DbConn conn = pool_.acquire();
    std::string sql = "SELECT ";
    sql += meta_columns();
    sql += " FROM alarm_snapshots WHERE id = ?";
    const auto rows = conn.query(sql, {db::Param::of(snapshot_id)});
    if (!rows.ok || rows.size() == 0) return std::nullopt;
    return to_meta(rows, 0);
}

std::optional<std::pair<std::string, std::string>> SnapshotService::get_image(
    std::int64_t snapshot_id) {
    db::DbConn conn = pool_.acquire();
    // 只有这个接口会拉 BLOB，而且一次只拉一条
    const auto rows = conn.query(
        "SELECT image, mime_type FROM alarm_snapshots WHERE id = ?",
        {db::Param::of(snapshot_id)});
    if (!rows.ok || rows.size() == 0) return std::nullopt;

    const auto image = rows.get(0, "image");
    if (!image.has_value()) return std::nullopt;  // 理论上不会：image 列 NOT NULL
    // `record.mime_type or "image/jpeg"` —— 空串也走默认值
    std::string mime = app::db::value_or_empty(rows.get(0, "mime_type"));
    if (mime.empty()) mime = "image/jpeg";
    return std::make_pair(*image, mime);
}

bool SnapshotService::remove(std::int64_t snapshot_id) {
    db::DbConn conn = pool_.acquire();
    // 先确认存在，再删。为什么不做成"DELETE 后看 affected_rows"：
    // MySQL 的 affected_rows 对"删了 0 行"和"删了但内容相同"都返回 0，
    // 虽然 DELETE 没有"内容相同"这回事，但显式检查让 =404 的判断不依赖
    // 驱动的 affected_rows 语义，更不容易被将来换驱动坑到。
    if (!get(snapshot_id).has_value()) return false;
    const auto result = conn.execute("DELETE FROM alarm_snapshots WHERE id = ?",
                                     {db::Param::of(snapshot_id)});
    return result.ok;
}

}  // namespace app::services
