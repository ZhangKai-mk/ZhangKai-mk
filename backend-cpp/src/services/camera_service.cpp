#include "camera_service.hpp"

#include "db.hpp"
#include "json_models.hpp"
#include "log.hpp"

namespace app::services {
namespace {

// 把一行查询结果映射成 CameraRow。
// 长度不同的字段读作空串（见 json_models.hpp 里"有意差异"的说明）：
// Python 的 Camera 模型里这些字段是非 Optional 的 str，遇到 NULL 会 500，
// 而实测库里没有 NULL，所以容错读法对现有数据完全等价、且更健壮。
models::CameraRow row_to_camera(const db::Result& result, size_t index) {
    models::CameraRow row;
    row.id = result.get_int(index, "id").value_or(0);
    row.camera_id = db::value_or_empty(result.get(index, "camera_id"));
    row.name = db::value_or_empty(result.get(index, "name"));
    row.location = db::value_or_empty(result.get(index, "location"));
    row.ip = db::value_or_empty(result.get(index, "ip"));
    row.status = db::value_or_empty(result.get(index, "status"));
    row.created_at = result.get(index, "created_at");
    row.updated_at = result.get(index, "updated_at");
    return row;
}

constexpr const char* kSelectColumns =
    "id, camera_id, name, location, ip, status, created_at, updated_at";

}  // namespace

std::vector<models::CameraRow> CameraService::list(bool online_only, std::string& error) {
    std::vector<models::CameraRow> out;

    std::string sql = std::string("SELECT ") + kSelectColumns + " FROM cameras";
    if (online_only) {
        // 与 Python 的 filter(status == "online") 一致：精确匹配，大小写敏感
        sql += " WHERE status = ?";
    }
    sql += " ORDER BY id ASC";

    const db::Result result = online_only
                                  ? db_.query(sql, {db::Param::text("online")})
                                  : db_.query(sql);
    if (!result.ok) {
        error = result.error;
        return out;
    }
    out.reserve(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        out.push_back(row_to_camera(result, i));
    }
    return out;
}

std::optional<models::CameraRow> CameraService::get(const std::string& camera_id,
                                                    std::string& error) {
    const db::Result result = db_.query(
        std::string("SELECT ") + kSelectColumns + " FROM cameras WHERE camera_id = ?",
        {db::Param::text(camera_id)});
    if (!result.ok) {
        error = result.error;
        return std::nullopt;
    }
    if (result.size() == 0) return std::nullopt;
    return row_to_camera(result, 0);
}

std::optional<models::CameraRow> CameraService::create(const std::string& camera_id,
                                                       const std::string& name,
                                                       const std::string& location,
                                                       const std::string& ip,
                                                       const std::string& status,
                                                       std::string& error) {
    // created_at / updated_at 显式写入，与 Python 的 default=datetime.utcnow 对齐。
    // 不用 MySQL 的 DEFAULT CURRENT_TIMESTAMP：那样列定义会和 Python 建的库不一致，
    // 而且 DEFAULT 用的是数据库服务器的时区，不是 UTC。
    const std::string now = models::utc_now_string();

    const db::Result inserted = db_.execute(
        "INSERT INTO cameras (camera_id, name, location, ip, status, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?)",
        {db::Param::text(camera_id), db::Param::text(name), db::Param::text(location),
         db::Param::text(ip), db::Param::text(status),
         db::Param::timestamp(now), db::Param::timestamp(now)});
    if (!inserted.ok) {
        error = inserted.error;
        return std::nullopt;
    }

    // 回读一次而不是用 last_insert_id 拼对象：
    // created_at/updated_at 的真实值由数据库落盘，回读才能保证返回给前端的
    // 与库里存的完全一致（Python 也是 commit + refresh 后再序列化）。
    return get(camera_id, error);
}

std::optional<models::CameraRow> CameraService::update(const std::string& camera_id,
                                                       const CameraPatch& patch,
                                                       std::string& error) {
    const auto existing = get(camera_id, error);
    if (!error.empty()) return std::nullopt;
    if (!existing.has_value()) return std::nullopt;  // 404

    // 与 Python 的 update_camera 一致：**patch 为空时不发 UPDATE**。
    // 原因：SQLAlchemy 在没有任何属性变化时不会产生 UPDATE 语句，
    // 于是 onupdate 不触发、updated_at 保持不变。
    // 这里如果无条件写一次 updated_at，行为就不一样了。
    if (patch.empty()) return existing;

    std::string sql = "UPDATE cameras SET ";
    std::vector<db::Param> params;
    auto append = [&](const std::string& column, const std::string& value) {
        sql += column + " = ?, ";
        params.push_back(db::Param::text(value));
    };
    if (patch.name.has_value()) append("name", *patch.name);
    if (patch.location.has_value()) append("location", *patch.location);
    if (patch.ip.has_value()) append("ip", *patch.ip);
    if (patch.status.has_value()) append("status", *patch.status);

    // onupdate=datetime.utcnow 的对应物
    sql += "updated_at = ?";
    params.push_back(db::Param::timestamp(models::utc_now_string()));

    sql += " WHERE camera_id = ?";
    params.push_back(db::Param::text(camera_id));

    const db::Result updated = db_.execute(sql, params);
    if (!updated.ok) {
        error = updated.error;
        return std::nullopt;
    }
    return get(camera_id, error);
}

bool CameraService::remove(const std::string& camera_id, std::string& error) {
    const db::Result deleted = db_.execute("DELETE FROM cameras WHERE camera_id = ?",
                                           {db::Param::text(camera_id)});
    if (!deleted.ok) {
        error = deleted.error;
        return false;
    }
    // 这里用 affected_rows 是安全的：DELETE 的"删了 0 行"就是"记录不存在"，
    // 不存在 UPDATE 那种"值没变所以返回 0"的歧义。
    return deleted.affected_rows > 0;
}

}  // namespace app::services
