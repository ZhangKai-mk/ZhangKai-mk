#include "annotation_service.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <system_error>

#include "image_probe.hpp"
#include "prelabel_client.hpp"
#include "../json_models.hpp"

namespace fs = std::filesystem;

namespace app::services {
namespace {

double clamp01(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

// 格式化小数，行为对齐 Python 的 f"{x:.4f}" / f"{x:.6f}"
std::string fixed(double value, int digits) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.*f", digits, value);
    return buffer;
}

// 对齐 Python 的 repr()（用于错误消息里的 label!r）。
//
// 为什么要在意这个：`dropped` 数组里的文案会直接返回给前端展示，
// 而且迁移验收是逐字符对比的。Python 的 repr 默认用单引号，
// 只有字符串里含单引号且不含双引号时才改用双引号。
std::string python_repr(const std::string& text) {
    const bool has_single = text.find('\'') != std::string::npos;
    const bool has_double = text.find('"') != std::string::npos;
    const char quote = (has_single && !has_double) ? '"' : '\'';
    std::string out;
    out.push_back(quote);
    for (char ch : text) {
        if (ch == quote || ch == '\\') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back(quote);
    return out;
}

std::string join(const std::vector<std::string>& items, const std::string& separator) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += separator;
        out += items[i];
    }
    return out;
}

}  // namespace

// ===========================================================================
// 规整单个框
// ===========================================================================
CleanBox AnnotationService::clean_one_box(const http::Json& box) const {
    if (!box.is_object()) {
        throw AnnotationError("框必须是一个对象");
    }

    // label：去掉首尾空白后必须在白名单内。
    // 这一步是**唯一**能拦住"拼错的类别名"的地方 —— 放过它，
    // data.yaml 里会静默多出一个类别，训练不报错但学不出来。
    std::string label;
    if (box.contains("label") && box["label"].is_string()) {
        label = box["label"].get<std::string>();
    }
    // Python 的 (label or "").strip()：只去首尾空白（含 \t \n \r \f \v）
    const auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    label.erase(label.begin(),
                std::find_if(label.begin(), label.end(), not_space));
    label.erase(std::find_if(label.rbegin(), label.rend(), not_space).base(), label.end());

    const auto& classes = this->classes();
    if (std::find(classes.begin(), classes.end(), label) == classes.end()) {
        throw AnnotationError("未知类别 " + python_repr(label) + "，允许的类别：" +
                              join(classes, ", "));
    }

    // 坐标：先 clamp 到 0~1，再排序成"左上/右下"。
    //
    // 为什么要排序：用户从右下往左上拖框是常见操作。前端虽然会排序，
    // 但接口不能依赖调用方的自觉 —— 一旦存进 x1>x2 的框，
    // 导出的标签文件就是错的，而且**没有报错**，只有训练时效果变差。
    auto number = [&box](const char* key) -> double {
        if (!box.contains(key) || !box[key].is_number()) return 0.0;
        return box[key].get<double>();
    };
    const double xa = clamp01(number("x1"));
    const double xb = clamp01(number("x2"));
    const double ya = clamp01(number("y1"));
    const double yb = clamp01(number("y2"));

    CleanBox cleaned;
    cleaned.label = label;
    cleaned.x1 = std::min(xa, xb);
    cleaned.x2 = std::max(xa, xb);
    cleaned.y1 = std::min(ya, yb);
    cleaned.y2 = std::max(ya, yb);

    const double width = cleaned.x2 - cleaned.x1;
    const double height = cleaned.y2 - cleaned.y1;
    if (width < kMinBoxSide || height < kMinBoxSide) {
        throw AnnotationError("框太小（" + fixed(width, 4) + "×" + fixed(height, 4) +
                              "），已忽略");
    }

    // keypoints：空列表合法（只标框不标姿态），非空则个数必须与方案一致。
    // 顺序即语义：第 3 个点就是"左耳"。个数对不上意味着整体错位，
    // 绝不能"能存就存"。
    if (box.contains("keypoints") && !box["keypoints"].is_null()) {
        if (!box["keypoints"].is_array()) {
            throw AnnotationError("keypoints 必须是数组");
        }
        const auto& raw_points = box["keypoints"];
        if (!raw_points.empty()) {
            if (static_cast<int>(raw_points.size()) != schema_.keypoint_count) {
                throw AnnotationError(
                    "关键点个数不对：本方案要求 " + std::to_string(schema_.keypoint_count) +
                    " 个，收到 " + std::to_string(raw_points.size()) +
                    " 个。关键点的顺序就是定义（第 3 个就是左耳），"
                    "个数不符会导致语义整体错位。");
            }
            int index = 0;
            for (const auto& point : raw_points) {
                if (!point.is_object()) {
                    throw AnnotationError("第 " + std::to_string(index + 1) +
                                          " 个关键点必须是对象");
                }
                int visible = kVisibleLabeled;
                if (point.contains("visible") && point["visible"].is_number_integer()) {
                    visible = point["visible"].get<int>();
                }
                if (visible != kVisibleNotLabeled && visible != kVisibleOccluded &&
                    visible != kVisibleLabeled) {
                    throw AnnotationError("第 " + std::to_string(index + 1) +
                                          " 个关键点的 visible 只能是 0/1/2，收到 " +
                                          std::to_string(visible));
                }
                double px = 0.0;
                double py = 0.0;
                if (point.contains("x") && point["x"].is_number()) {
                    px = point["x"].get<double>();
                }
                if (point.contains("y") && point["y"].is_number()) {
                    py = point["y"].get<double>();
                }
                CleanBox::Point out;
                out.kp_index = index;
                out.x = clamp01(px);
                out.y = clamp01(py);
                out.visible = visible;
                cleaned.keypoints.push_back(out);
                ++index;
            }
        }
    }

    return cleaned;
}

// ===========================================================================
// 写：创建帧
// ===========================================================================
FrameSaved AnnotationService::create_frame(const std::string& camera_id,
                                           const std::string& image_base64,
                                           const http::Json& raw_boxes,
                                           const std::string& note) {
    // 图片校验放在最前面：不合法就直接抛，不碰数据库。
    // 复用 image_probe（与 snapshots 同一份实现），避免两处校验出现分歧。
    ImageProbeResult probe;
    std::string error;
    if (!decode_and_validate_image(image_base64, probe, error)) {
        throw AnnotationError(error);
    }

    // 逐个框规整，**失败的只丢弃并记原因，不让整批失败**。
    // 为什么要回传 dropped：被丢弃的框如果只是静默忽略，
    // 使用者会以为标好的框都存进去了，直到训练效果不对才发现。
    std::vector<CleanBox> boxes;
    std::vector<std::string> dropped;
    if (raw_boxes.is_array()) {
        int index = 0;
        for (const auto& raw : raw_boxes) {
            try {
                boxes.push_back(clean_one_box(raw));
            } catch (const AnnotationError& box_error) {
                dropped.push_back("第 " + std::to_string(index + 1) + " 个框：" +
                                  box_error.what());
            }
            ++index;
        }
    }

    const std::string trimmed_note = note.substr(0, 255);
    const std::string trimmed_camera = camera_id.substr(0, 64);

    db::DbConn conn = pool_.acquire();
    const auto insert_frame = conn.execute(
        "INSERT INTO annotation_frames"
        " (camera_id, width, height, mime_type, image_size, note, box_count,"
        "  image, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, UTC_TIMESTAMP(), UTC_TIMESTAMP())",
        {db::Param::text(trimmed_camera),
         db::Param::of(static_cast<std::int64_t>(probe.width)),
         db::Param::of(static_cast<std::int64_t>(probe.height)),
         db::Param::text(probe.mime_type),
         db::Param::of(static_cast<std::int64_t>(probe.bytes.size())),
         db::Param::text(trimmed_note),
         db::Param::of(static_cast<std::int64_t>(boxes.size())),
         db::Param::blob(probe.bytes)});
    if (!insert_frame.ok) {
        throw AnnotationError("标注帧写入失败: " + insert_frame.error);
    }
    const auto frame_id = static_cast<std::int64_t>(conn.last_insert_id());

    insert_boxes(conn, frame_id, boxes);

    FrameSaved saved;
    const auto meta = get_frame(frame_id);
    if (meta.has_value()) saved.meta = *meta;
    saved.boxes = get_boxes_with_keypoints(frame_id);
    saved.dropped = std::move(dropped);
    return saved;
}

void AnnotationService::insert_boxes(db::DbConn& conn, std::int64_t frame_id,
                                     const std::vector<CleanBox>& boxes) {
    // 调用方负责先清掉旧行（replace_boxes 的覆盖语义）
    for (const auto& box : boxes) {
        const auto result = conn.execute(
            "INSERT INTO annotation_boxes (frame_id, label, x1, y1, x2, y2, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, UTC_TIMESTAMP())",
            {db::Param::of(frame_id), db::Param::text(box.label), db::Param::of(box.x1),
             db::Param::of(box.y1), db::Param::of(box.x2), db::Param::of(box.y2)});
        if (!result.ok) continue;
        const auto box_id = static_cast<std::int64_t>(conn.last_insert_id());

        for (const auto& point : box.keypoints) {
            conn.execute(
                "INSERT INTO annotation_keypoints"
                " (frame_id, box_id, kp_index, x, y, visible, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, UTC_TIMESTAMP())",
                {db::Param::of(frame_id), db::Param::of(box_id),
                 db::Param::of(static_cast<std::int64_t>(point.kp_index)),
                 db::Param::of(point.x), db::Param::of(point.y),
                 db::Param::of(static_cast<std::int64_t>(point.visible))});
        }
    }
}

// ===========================================================================
// 写：整帧重标注（覆盖语义）
// ===========================================================================
std::pair<std::optional<FrameMeta>, std::vector<std::string>>
AnnotationService::replace_boxes(std::int64_t frame_id, const http::Json& raw_boxes,
                                 const std::optional<std::string>& note) {
    if (!get_frame(frame_id).has_value()) {
        return {std::nullopt, {}};
    }

    std::vector<CleanBox> boxes;
    std::vector<std::string> dropped;
    if (raw_boxes.is_array()) {
        int index = 0;
        for (const auto& raw : raw_boxes) {
            try {
                boxes.push_back(clean_one_box(raw));
            } catch (const AnnotationError& box_error) {
                dropped.push_back("第 " + std::to_string(index + 1) + " 个框：" +
                                  box_error.what());
            }
            ++index;
        }
    }

    db::DbConn conn = pool_.acquire();
    // 先删旧（框 + 关键点）再插新的。
    //
    // 不逐个 diff 的原因：框没有稳定的业务主键，diff 的复杂度远高于收益。
    // **关键点必须显式删**：它绑在 box_id 上，旧 box 行删掉后就成孤儿行 ——
    // 而孤儿关键点会被 stats() 和列表的 kpt_count 统计进去，
    // 表现为"看不到框但显示标了关键点"。
    conn.execute("DELETE FROM annotation_keypoints WHERE frame_id = ?",
                 {db::Param::of(frame_id)});
    conn.execute("DELETE FROM annotation_boxes WHERE frame_id = ?",
                 {db::Param::of(frame_id)});

    insert_boxes(conn, frame_id, boxes);

    if (note.has_value()) {
        conn.execute(
            "UPDATE annotation_frames SET box_count = ?, note = ?,"
            " updated_at = UTC_TIMESTAMP() WHERE id = ?",
            {db::Param::of(static_cast<std::int64_t>(boxes.size())),
             db::Param::text(note->substr(0, 255)), db::Param::of(frame_id)});
    } else {
        // note 为 None 时**不动** note，但 box_count / updated_at 必须更新
        conn.execute(
            "UPDATE annotation_frames SET box_count = ?, updated_at = UTC_TIMESTAMP()"
            " WHERE id = ?",
            {db::Param::of(static_cast<std::int64_t>(boxes.size())),
             db::Param::of(frame_id)});
    }

    // 同 get_frame 的说明：PUT 的响应也走 FrameMeta.model_validate(frame)，
    // 所以 kpt_count 保持 0（真实值只在列表接口里回填）。
    return {get_frame(frame_id), std::move(dropped)};
}

bool AnnotationService::delete_frame(std::int64_t frame_id) {
    if (!get_frame(frame_id).has_value()) return false;

    db::DbConn conn = pool_.acquire();
    // 显式删子行，不依赖外键 CASCADE。
    // SQLite 默认不开外键约束（本项目的 db 目录下就有一个 SQLite 回退），
    // 只靠 CASCADE 会留下孤儿行 —— 而 MySQL 下会级联删除，
    // 于是这个 bug 只在 SQLite 环境暴露，更难查。
    conn.execute("DELETE FROM annotation_keypoints WHERE frame_id = ?",
                 {db::Param::of(frame_id)});
    conn.execute("DELETE FROM annotation_boxes WHERE frame_id = ?",
                 {db::Param::of(frame_id)});
    const auto result = conn.execute("DELETE FROM annotation_frames WHERE id = ?",
                                     {db::Param::of(frame_id)});
    return result.ok;
}

// ===========================================================================
// 读
// ===========================================================================
const char* kFrameMetaColumns =
    "id, camera_id, width, height, mime_type, image_size, box_count, note,"
    " created_at, updated_at";

AnnotationService::FrameList AnnotationService::list_frames(const std::string& camera_id,
                                                            bool only_empty, bool only_pose,
                                                            int limit, int offset) {
    db::DbConn conn = pool_.acquire();

    // 过滤条件拼装。注意三个条件之间是 AND，且 only_pose 用的是 EXISTS 子查询：
    // 用 JOIN + DISTINCT 也能实现，但一帧对应多行关键点，去重时很容易写错。
    std::string where = " WHERE 1 = 1";
    std::vector<db::Param> params;
    if (only_pose) {
        where += " AND EXISTS (SELECT 1 FROM annotation_keypoints k"
                 " WHERE k.frame_id = annotation_frames.id)";
    }
    // `if camera_id:` —— 空串等于不过滤（与 Python 一致）
    if (!camera_id.empty()) {
        where += " AND camera_id = ?";
        params.push_back(db::Param::text(camera_id));
    }
    if (only_empty) {
        where += " AND box_count = 0";
    }

    FrameList out;
    {
        const auto count_rows = conn.query(
            "SELECT COUNT(*) AS c FROM annotation_frames" + where, params);
        if (count_rows.ok && count_rows.size() > 0) {
            out.total = count_rows.get_int(0, "c").value_or(0);
        }
    }

    auto list_params = params;
    list_params.push_back(db::Param::of(static_cast<std::int64_t>(limit)));
    list_params.push_back(db::Param::of(static_cast<std::int64_t>(offset)));
    // 元数据列：**绝不包含 image**
    const auto rows = conn.query(
        "SELECT " + std::string(kFrameMetaColumns) + " FROM annotation_frames" + where +
            " ORDER BY id DESC LIMIT ? OFFSET ?",
        list_params);
    if (!rows.ok) return out;

    std::vector<std::int64_t> ids;
    ids.reserve(rows.size());
    out.items.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        FrameMeta meta;
        meta.id = rows.get_int(i, "id").value_or(0);
        ids.push_back(meta.id);
        meta.camera_id = db::value_or_empty(rows.get(i, "camera_id"));
        meta.width = rows.get_int(i, "width").value_or(0);
        meta.height = rows.get_int(i, "height").value_or(0);
        meta.mime_type = db::value_or_empty(rows.get(i, "mime_type"));
        if (meta.mime_type.empty()) meta.mime_type = "image/jpeg";
        meta.image_size = rows.get_int(i, "image_size").value_or(0);
        meta.box_count = rows.get_int(i, "box_count").value_or(0);
        meta.note = db::value_or_empty(rows.get(i, "note"));
        meta.created_at = models::iso_without_zone(rows.get(i, "created_at"));
        meta.updated_at = models::iso_without_zone(rows.get(i, "updated_at"));
        out.items.push_back(std::move(meta));
    }

    // 关键点行数：一次 IN 查询取回来，避免 N+1。
    // （kpt_count 不是数据库列，加列需要迁移，所以在这里聚合回填）
    if (!ids.empty()) {
        std::string placeholders;
        std::vector<db::Param> kpt_params;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            placeholders += (i == 0 ? "?" : ", ?");
            kpt_params.push_back(db::Param::of(ids[i]));
        }
        const auto kpt_rows = conn.query(
            "SELECT frame_id, COUNT(*) AS c FROM annotation_keypoints"
            " WHERE frame_id IN (" + placeholders + ") GROUP BY frame_id",
            kpt_params);
        if (kpt_rows.ok) {
            std::map<std::int64_t, std::int64_t> counts;
            for (std::size_t i = 0; i < kpt_rows.size(); ++i) {
                counts[kpt_rows.get_int(i, "frame_id").value_or(0)] =
                    kpt_rows.get_int(i, "c").value_or(0);
            }
            for (auto& meta : out.items) {
                const auto it = counts.find(meta.id);
                meta.kpt_count = it == counts.end() ? 0 : it->second;
            }
        }
    }

    return out;
}

std::optional<FrameMeta> AnnotationService::get_frame(std::int64_t frame_id) {
    db::DbConn conn = pool_.acquire();
    const auto rows = conn.query(
        "SELECT " + std::string(kFrameMetaColumns) +
            " FROM annotation_frames WHERE id = ?",
        {db::Param::of(frame_id)});
    if (!rows.ok || rows.size() == 0) return std::nullopt;

    FrameMeta meta;
    meta.id = rows.get_int(0, "id").value_or(0);
    meta.camera_id = db::value_or_empty(rows.get(0, "camera_id"));
    meta.width = rows.get_int(0, "width").value_or(0);
    meta.height = rows.get_int(0, "height").value_or(0);
    meta.mime_type = db::value_or_empty(rows.get(0, "mime_type"));
    if (meta.mime_type.empty()) meta.mime_type = "image/jpeg";
    meta.image_size = rows.get_int(0, "image_size").value_or(0);
    meta.box_count = rows.get_int(0, "box_count").value_or(0);
    meta.note = db::value_or_empty(rows.get(0, "note"));
    meta.created_at = models::iso_without_zone(rows.get(0, "created_at"));
    meta.updated_at = models::iso_without_zone(rows.get(0, "updated_at"));

    // ⚠️ 这里**故意不查** kpt_count，让它保持 0 —— 这是照抄 Python 版的既有行为。
    //
    // Python 的 POST /frames 与 GET /frames/{id} 都是
    // `FrameMeta.model_validate(frame)`（frame 是 SQLAlchemy 对象）。
    // kpt_count 不是数据库列，ORM 对象上没有这个属性，所以 pydantic 一律取默认值 0
    // —— 哪怕这一帧实际存了 7 个关键点。**只有列表接口**会显式回填真实值：
    //     meta.kpt_count = kpt_counts.get(record.id, 0)
    //
    // 已实测确认（Python 实测）：
    //     POST  响应 kpt_count = 0
    //     GET 详情  kpt_count = 0   （但 boxes[0].keypoints 有 7 个）
    //     列表里同一帧 kpt_count = 7
    //
    // 前端已经知道这件事并绕过了它，见 frontend/src/views/AnnotationView.vue：
    //     <!-- 详情接口不带 kpt_count（它是列表接口聚合出来的），这里直接由框求和 -->
    // 所以这里改"对"会让两端行为不一致，进而让共用这条接口的前端逻辑出错。
    return meta;
}

std::vector<http::Json> AnnotationService::get_boxes_with_keypoints(
    std::int64_t frame_id) {
    db::DbConn conn = pool_.acquire();

    // 按 id 升序 = 用户看到的"第 1 个框、第 2 个框"，顺序必须稳定
    const auto box_rows = conn.query(
        "SELECT id, label, x1, y1, x2, y2 FROM annotation_boxes"
        " WHERE frame_id = ? ORDER BY id",
        {db::Param::of(frame_id)});
    if (!box_rows.ok || box_rows.size() == 0) return {};

    std::vector<std::int64_t> box_ids;
    box_ids.reserve(box_rows.size());
    for (std::size_t i = 0; i < box_rows.size(); ++i) {
        box_ids.push_back(box_rows.get_int(i, "id").value_or(0));
    }

    std::string placeholders;
    std::vector<db::Param> params;
    for (std::size_t i = 0; i < box_ids.size(); ++i) {
        placeholders += (i == 0 ? "?" : ", ?");
        params.push_back(db::Param::of(box_ids[i]));
    }
    const auto point_rows = conn.query(
        "SELECT box_id, kp_index, x, y, visible FROM annotation_keypoints"
        " WHERE box_id IN (" + placeholders + ") ORDER BY kp_index",
        params);

    std::map<std::int64_t, std::vector<http::Json>> by_box;
    if (point_rows.ok) {
        for (std::size_t i = 0; i < point_rows.size(); ++i) {
            const auto box_id = point_rows.get_int(i, "box_id").value_or(0);
            // 字段顺序按 Python 的 KeypointOut：x, y, visible, kp_index
            // （KeypointOut 继承 KeypointIn 的 x/y/visible，再追加 kp_index）
            http::Json point = http::Json::object();
            point["x"] = point_rows.get_double(i, "x").value_or(0.0);
            point["y"] = point_rows.get_double(i, "y").value_or(0.0);
            point["visible"] = point_rows.get_int(i, "visible").value_or(kVisibleLabeled);
            point["kp_index"] = point_rows.get_int(i, "kp_index").value_or(0);
            by_box[box_id].push_back(std::move(point));
        }
    }

    std::vector<http::Json> boxes;
    boxes.reserve(box_rows.size());
    for (std::size_t i = 0; i < box_rows.size(); ++i) {
        const auto box_id = box_rows.get_int(i, "id").value_or(0);
        // 字段顺序按 Python 的 BoxOut：id, label, x1, y1, x2, y2, keypoints
        http::Json box = http::Json::object();
        box["id"] = box_id;
        box["label"] = db::value_or_empty(box_rows.get(i, "label"));
        box["x1"] = box_rows.get_double(i, "x1").value_or(0.0);
        box["y1"] = box_rows.get_double(i, "y1").value_or(0.0);
        box["x2"] = box_rows.get_double(i, "x2").value_or(0.0);
        box["y2"] = box_rows.get_double(i, "y2").value_or(0.0);
        const auto it = by_box.find(box_id);
        box["keypoints"] =
            it == by_box.end() ? http::Json::array() : http::Json(it->second);
        boxes.push_back(std::move(box));
    }
    return boxes;
}

std::optional<std::pair<std::string, std::string>> AnnotationService::get_image(
    std::int64_t frame_id) {
    db::DbConn conn = pool_.acquire();
    const auto rows = conn.query(
        "SELECT image, mime_type FROM annotation_frames WHERE id = ?",
        {db::Param::of(frame_id)});
    if (!rows.ok || rows.size() == 0) return std::nullopt;
    const auto image = rows.get(0, "image");
    if (!image.has_value()) return std::nullopt;
    std::string mime = db::value_or_empty(rows.get(0, "mime_type"));
    if (mime.empty()) mime = "image/jpeg";
    return std::make_pair(*image, mime);
}

http::Json AnnotationService::stats() {
    db::DbConn conn = pool_.acquire();
    http::Json out = http::Json::object();

    auto scalar = [&conn](const std::string& sql) -> std::int64_t {
        const auto rows = conn.query(sql);
        if (!rows.ok || rows.size() == 0) return 0;
        return rows.get_int(0, "c").value_or(0);
    };

    const auto frames = scalar("SELECT COUNT(*) AS c FROM annotation_frames");
    const auto boxes = scalar("SELECT COUNT(*) AS c FROM annotation_boxes");
    const auto keypoints = scalar("SELECT COUNT(*) AS c FROM annotation_keypoints");
    const auto labeled =
        scalar("SELECT COUNT(DISTINCT frame_id) AS c FROM annotation_boxes");
    const auto pose_frames =
        scalar("SELECT COUNT(DISTINCT frame_id) AS c FROM annotation_keypoints");

    out["frames"] = frames;
    out["boxes"] = boxes;
    out["labeled_frames"] = labeled;
    // 无框帧是"负样本"，不是脏数据，单独报出来让使用者在导出时能判断
    out["empty_frames"] = frames - labeled;
    // 姿态相关的两个数：多少帧标了关键点、总共多少行关键点。
    // 训姿态模型时这两个数比"帧数"更有意义。
    out["pose_frames"] = pose_frames;
    out["keypoints"] = keypoints;

    http::Json cameras = http::Json::array();
    const auto camera_rows = conn.query(
        "SELECT DISTINCT camera_id FROM annotation_frames");
    if (camera_rows.ok) {
        std::vector<std::string> names;
        for (std::size_t i = 0; i < camera_rows.size(); ++i) {
            const auto name = db::value_or_empty(camera_rows.get(i, "camera_id"));
            if (!name.empty()) names.push_back(name);
        }
        std::sort(names.begin(), names.end());
        for (const auto& name : names) cameras.push_back(name);
    }
    out["cameras"] = std::move(cameras);

    http::Json per_class = http::Json::array();
    // 按出现次数降序；次数相同时 MySQL 的顺序不保证，所以补一个 label 升序
    // 作为第二关键字 —— 否则两次请求可能给出不同的顺序，对比测试会随机失败。
    const auto class_rows = conn.query(
        "SELECT label, COUNT(*) AS c FROM annotation_boxes"
        " GROUP BY label ORDER BY COUNT(*) DESC, label ASC");
    if (class_rows.ok) {
        for (std::size_t i = 0; i < class_rows.size(); ++i) {
            http::Json item = http::Json::object();
            item["label"] = db::value_or_empty(class_rows.get(i, "label"));
            item["count"] = class_rows.get_int(i, "c").value_or(0);
            per_class.push_back(std::move(item));
        }
    }
    out["per_class"] = std::move(per_class);
    return out;
}

// ===========================================================================
// 难例导入
// ===========================================================================
ImportResult AnnotationService::import_from_snapshots(int limit,
                                                      const std::string& camera_id,
                                                      const std::string& alarm_type,
                                                      bool prelabel) {
    ImportResult result;

    db::DbConn conn = pool_.acquire();

    // 找出已经导入过的截图 id。
    //
    // 去重靠 note = "snapshot:<id>"。为什么不加一列 dedicated 的 source_snapshot_id：
    // 加列需要数据库迁移，而这个字段的用途很单一。代价是 note 被占用了 ——
    // 标注页不会展示它。
    std::set<std::int64_t> imported;
    const auto note_rows = conn.query(
        "SELECT note FROM annotation_frames WHERE note LIKE 'snapshot:%'");
    if (note_rows.ok) {
        for (std::size_t i = 0; i < note_rows.size(); ++i) {
            const auto note = db::value_or_empty(note_rows.get(i, "note"));
            const auto colon = note.find(':');
            if (colon == std::string::npos) continue;
            try {
                imported.insert(std::stoll(note.substr(colon + 1)));
            } catch (const std::exception&) {
                continue;
            }
        }
    }

    std::string where = " WHERE 1 = 1";
    std::vector<db::Param> params;
    if (!camera_id.empty()) {
        where += " AND camera_id = ?";
        params.push_back(db::Param::text(camera_id));
    }
    if (!alarm_type.empty()) {
        where += " AND alarm_type = ?";
        params.push_back(db::Param::text(alarm_type));
    }
    // 多取一些再过滤（limit * 5），避免"前 N 条都已导入"时导入数量不足。
    // 否则用户点了"导入 20 张"，实际只进来 2 张还不知道为什么。
    params.push_back(db::Param::of(static_cast<std::int64_t>(limit * 5)));
    const auto candidate_rows = conn.query(
        "SELECT id, camera_id FROM alarm_snapshots" + where +
            " ORDER BY id DESC LIMIT ?",
        params);

    struct Candidate {
        std::int64_t id;
        std::string camera_id;
    };
    std::vector<Candidate> candidates;
    if (candidate_rows.ok) {
        for (std::size_t i = 0; i < candidate_rows.size(); ++i) {
            candidates.push_back({candidate_rows.get_int(i, "id").value_or(0),
                                  db::value_or_empty(candidate_rows.get(i, "camera_id"))});
        }
    }

    // 预标注可用性只探一次，不在循环里逐帧探活
    std::optional<PrelabelClient> prelabel_client;
    bool prelabel_available = false;
    std::string prelabel_message;
    if (prelabel) {
        prelabel_client.emplace(config_.prelabel_url, schema_);
        const auto health = prelabel_client->health();
        prelabel_available = health.available;
        prelabel_message = health.message;
    }

    for (const auto& candidate : candidates) {
        if (static_cast<int>(result.frame_ids.size()) >= limit) break;
        if (imported.count(candidate.id) > 0) {
            ++result.skipped;
            continue;
        }

        // 只取这一条的 BLOB，取完就用掉（不持有全部图片，内存占用恒定）
        const auto image_rows = conn.query(
            "SELECT image, mime_type FROM alarm_snapshots WHERE id = ?",
            {db::Param::of(candidate.id)});
        if (!image_rows.ok || image_rows.size() == 0) {
            ++result.skipped;
            continue;
        }
        const auto blob = image_rows.get(0, "image");
        if (!blob.has_value()) {
            ++result.skipped;
            continue;
        }
        const std::string image_base64 = base64_encode(*blob);

        http::Json boxes = http::Json::array();
        if (prelabel_available && prelabel_client.has_value()) {
            const auto prediction = prelabel_client->prelabel(image_base64, 0.35);
            for (const auto& person : prediction.persons) {
                http::Json box = http::Json::object();
                box["label"] = person.label;
                box["x1"] = person.x1;
                box["y1"] = person.y1;
                box["x2"] = person.x2;
                box["y2"] = person.y2;
                box["keypoints"] = person.keypoints;
                boxes.push_back(std::move(box));
            }
        }

        try {
            const auto frame = create_frame(
                candidate.camera_id, image_base64, boxes,
                "snapshot:" + std::to_string(candidate.id));
            result.frame_ids.push_back(frame.meta.id);
            if (!boxes.empty()) ++result.prelabeled_frames;
        } catch (const AnnotationError&) {
            // 单帧失败不应该中断整批导入
            ++result.skipped;
            continue;
        }
    }

    result.imported = static_cast<int>(result.frame_ids.size());

    if (result.frame_ids.empty()) {
        result.message = "没有可导入的告警截图（可能都没有截图，或已全部导入过）。";
    } else if (prelabel && !prelabel_available) {
        // 必须明确警告：空框的帧在训练时会被当作"负样本"。
        // 如果使用者以为已经预标注好了，就会往训练集里注入一批**假负样本** ——
        // 这比不导入更糟，因为它会主动教模型"这些画面里没有人"。
        result.message =
            "已导入 " + std::to_string(result.frame_ids.size()) +
            " 帧，但 AI 预标注不可用（" + prelabel_message + "），这些帧目前是**空框**。"
            "请先启动 AI 服务再导入，或手工补标 —— 空框会被当成负样本参与训练。";
    } else if (result.prelabeled_frames < result.imported) {
        result.message =
            "已导入 " + std::to_string(result.imported) + " 帧，其中 " +
            std::to_string(result.prelabeled_frames) + " 帧预标注到了人，其余 " +
            std::to_string(result.imported - result.prelabeled_frames) +
            " 帧需要手工检查。";
    } else {
        result.message = "已导入 " + std::to_string(result.imported) +
                         " 帧，均已预标注，请到标注页逐个核对关键点。";
    }
    return result;
}

// ===========================================================================
// 数据集导出
// ===========================================================================
std::string AnnotationService::extension_for_mime(const std::string& mime) {
    if (mime == "image/jpeg") return ".jpg";
    if (mime == "image/png") return ".png";
    if (mime == "image/bmp") return ".bmp";
    if (mime == "image/webp") return ".webp";
    return ".jpg";
}

std::string AnnotationService::resolve_output_dir(
    const std::optional<std::string>& output_dir) const {
    std::string raw = output_dir.value_or(config_.annotation_export_dir);

    // 展开 `~`（Python 的 Path.expanduser()）
    if (!raw.empty() && raw[0] == '~' &&
        (raw.size() == 1 || raw[1] == '/')) {
        const char* home = std::getenv("HOME");
        if (home != nullptr) raw = std::string(home) + raw.substr(1);
    }

    fs::path candidate(raw);
    if (!candidate.is_absolute()) {
        // 相对路径按"项目根目录"解析，**不是**按后端进程的工作目录。
        //
        // 这一步很关键：后端可能从 backend/ 启动也可能从项目根启动，
        // 按 cwd 解析会让同一个输入落到两个不同位置
        // （Python 版实测踩过：写进了 backend/ai-service/...，
        //  使用者按项目相对路径去找永远找不到）。
        candidate = fs::path(config_.project_root) / candidate;
    }

    // weakly_canonical 与 Python 的 Path.resolve() 对应：
    // 都能处理"路径还不存在"的情况（canonical 要求必须存在，会抛异常）。
    std::error_code code;
    const fs::path resolved = fs::weakly_canonical(candidate, code);
    const std::string resolved_text = code ? candidate.lexically_normal().string()
                                           : resolved.string();

    // 目录穿越防护：接口允许传自定义目录，但绝不能写到项目外。
    //
    // 这里**先规范化再比较前缀**，而不是"字符串里含不含 .." ——
    // 后者能绕过的写法太多（a/../..、符号链接、..%2f 编码等）。
    // 规范化之后剩下的比较就是可靠的。
    for (const auto& root : config_.annotation_export_roots) {
        std::error_code root_code;
        const fs::path root_resolved = fs::weakly_canonical(fs::path(root), root_code);
        const std::string root_text = root_code ? root : root_resolved.string();
        if (resolved_text == root_text) return resolved_text;
        if (resolved_text.size() > root_text.size() + 1 &&
            resolved_text.compare(0, root_text.size(), root_text) == 0 &&
            resolved_text[root_text.size()] == '/') {
            return resolved_text;
        }
    }
    throw AnnotationError("导出目录必须位于项目目录 " + config_.project_root +
                          " 内，收到：" + resolved_text);
}

bool AnnotationService::is_val(std::int64_t frame_id, int val_percent) {
    // 按 frame id 做确定性划分。
    //
    // 为什么用哈希而不是"每隔 5 张抽 1 张"：
    // 同一个人/同一场景的相邻帧高度相似，按顺序切会让验证集和训练集
    // 来自同一段时间，验证指标虚高（看着很好，上线就拉胯）。
    // 用 id 的乘法哈希打散，同时保证反复导出时划分结果**稳定**（可复现）。
    //
    // 2654435761 是 Knuth 的乘法哈希常数。用 64 位运算避免 int 溢出
    // （两个 int32 相乘会溢出，结果随机 —— 而这种随机性在不同编译器下还不一样）。
    const std::int64_t mixed = static_cast<std::int64_t>(frame_id) * 2654435761LL;
    return (mixed % 100 + 100) % 100 < val_percent;
}

ExportResult AnnotationService::export_yolo(const std::optional<std::string>& output_dir,
                                            const std::string& task, int val_percent,
                                            bool include_empty, bool clean) {
    if (task != "detect" && task != "pose") {
        throw AnnotationError("未知的导出任务 " + python_repr(task) + "，只能是 detect 或 pose");
    }

    ExportResult result;
    result.task = task;
    result.classes = classes();
    result.empty_included = include_empty;

    const std::string target_text = resolve_output_dir(output_dir);
    result.output_dir = target_text;
    const fs::path target(target_text);
    const fs::path images_train = target / "images" / "train";
    const fs::path images_val = target / "images" / "val";
    const fs::path labels_train = target / "labels" / "train";
    const fs::path labels_val = target / "labels" / "val";

    if (clean) {
        // 只删自己管理的 images/ 和 labels/ 子目录。
        //
        // **绝不** rmtree(output_dir)：如果用户把导出目录填成了项目根目录，
        // 那就是把整个项目删了。这个接口接收用户输入，必须按最坏情况设计。
        std::error_code code;
        for (const auto& sub : {target / "images", target / "labels"}) {
            fs::remove_all(sub, code);
        }
    }
    {
        std::error_code code;
        for (const auto& directory : {images_train, images_val, labels_train, labels_val}) {
            fs::create_directories(directory, code);
        }
    }

    std::map<std::string, int> class_index;
    for (std::size_t i = 0; i < result.classes.size(); ++i) {
        class_index[result.classes[i]] = static_cast<int>(i);
    }

    db::DbConn conn = pool_.acquire();

    // 先取 id 列表，再逐帧单独取图片 BLOB。
    // 一次性 all() 把上千张 300KB 的图读进内存会有几百 MB 的峰值占用；
    // 逐帧取则内存占用恒定。
    std::vector<std::int64_t> all_ids;
    const auto id_rows = conn.query("SELECT id FROM annotation_frames ORDER BY id");
    if (id_rows.ok) {
        for (std::size_t i = 0; i < id_rows.size(); ++i) {
            all_ids.push_back(id_rows.get_int(i, "id").value_or(0));
        }
    }

    for (std::int64_t frame_id : all_ids) {
        const auto boxes = get_boxes_with_keypoints(frame_id);
        if (boxes.empty() && !include_empty) {
            ++result.skipped_empty;
            continue;
        }

        const bool to_val = is_val(frame_id, val_percent);
        const fs::path& image_dir = to_val ? images_val : images_train;
        const fs::path& label_dir = to_val ? labels_val : labels_train;

        const auto image_rows = conn.query(
            "SELECT image, mime_type FROM annotation_frames WHERE id = ?",
            {db::Param::of(frame_id)});
        if (!image_rows.ok || image_rows.size() == 0) continue;
        const auto blob = image_rows.get(0, "image");
        if (!blob.has_value()) continue;

        const std::string mime = db::value_or_empty(image_rows.get(0, "mime_type"));
        const std::string extension = extension_for_mime(mime);

        char stem_buffer[64];
        std::snprintf(stem_buffer, sizeof(stem_buffer), "frame_%07lld",
                      static_cast<long long>(frame_id));
        const std::string stem = stem_buffer;

        {
            std::error_code code;
            fs::path image_path = image_dir / (stem + extension);
            std::ofstream out(image_path, std::ios::binary);
            if (out) out.write(blob->data(), static_cast<std::streamsize>(blob->size()));
        }

        std::vector<std::string> lines;
        for (const auto& box : boxes) {
            const auto label = box.value("label", "");
            const auto index_it = class_index.find(label);
            if (index_it == class_index.end()) {
                // 理论上进不来：入库时已校验过白名单。
                // 除非有人在库里直接改了数据，或者后来把类别从配置里删掉了。
                ++result.skipped_bad_label;
                continue;
            }
            const double x1 = box.value("x1", 0.0);
            const double y1 = box.value("y1", 0.0);
            const double x2 = box.value("x2", 0.0);
            const double y2 = box.value("y2", 0.0);
            const double width = x2 - x1;
            const double height = y2 - y1;
            const double cx = x1 + width / 2;
            const double cy = y1 + height / 2;
            std::string line = std::to_string(index_it->second) + " " + fixed(cx, 6) +
                               " " + fixed(cy, 6) + " " + fixed(width, 6) + " " +
                               fixed(height, 6);

            if (task == "pose") {
                // 每个点 3 列：x y visible，顺序与 keypoint_schema.names 一致。
                // 没标的点写 v=0：YOLO 会忽略它，既不产生 loss，
                // 也不会把"没标"误当成"这个位置没有人体结构"。
                std::map<int, const http::Json*> points;
                if (box.contains("keypoints") && box["keypoints"].is_array()) {
                    for (const auto& point : box["keypoints"]) {
                        if (point.is_object()) {
                            points[point.value("kp_index", 0)] = &point;
                        }
                    }
                }
                if (points.empty()) ++result.boxes_without_keypoints;
                for (int kp_index = 0; kp_index < schema_.keypoint_count; ++kp_index) {
                    const auto it = points.find(kp_index);
                    if (it == points.end()) {
                        line += " 0.000000 0.000000 0";
                    } else {
                        const auto& point = *it->second;
                        const int visible = point.value("visible", kVisibleLabeled);
                        line += " " + fixed(point.value("x", 0.0), 6) + " " +
                                fixed(point.value("y", 0.0), 6) + " " +
                                std::to_string(visible);
                        if (visible > 0) ++result.total_keypoints;
                    }
                }
            }
            lines.push_back(std::move(line));
        }

        // 无框帧也要写出**空的** .txt：YOLO 把"图片存在但标签为空"当作负样本，
        // 这是有意为之，不是遗漏。不写文件的话这张图会被当成"没有标签"而忽略。
        {
            std::string content;
            for (std::size_t i = 0; i < lines.size(); ++i) {
                content += lines[i];
                content += "\n";
            }
            std::ofstream out(label_dir / (stem + ".txt"), std::ios::binary);
            if (out) out << content;
        }

        result.total_boxes += static_cast<std::int64_t>(lines.size());
        if (to_val) {
            ++result.val_images;
        } else {
            ++result.train_images;
        }
    }

    // 验证集为空时（样本太少或 val_percent=0），把 val 指到 train 上。
    // **不能留空目录**：ultralytics 会直接报 "No images found in val"，训练起不来。
    result.effective_val_percent = val_percent;
    std::string val_images_path = "images/val";
    if (result.val_images == 0) {
        val_images_path = "images/train";
        result.effective_val_percent = 0;
    }

    if (task == "pose") {
        result.kpt_shape = schema_.kpt_shape;
        result.flip_idx = schema_.flip_idx;
    }

    // ---- data.yaml ----
    // 用普通文档字符串拼；注意 path / train / val 三者相对关系要与 ultralytics 的约定一致。
    const fs::path data_yaml = target / "data.yaml";
    result.data_yaml = data_yaml.string();
    {
        std::string content;
        content += "# 由「数据标注」页面导出的 YOLO 数据集"
                   "（backend/app/services/annotation_service.py 生成）\n";
        content += "# 注意：这是一份快照。DB 里新增/修改标注后必须重新导出，"
                   "否则训练用的是旧数据。\n";
        content += "path: " + target_text + "\n";
        content += "train: images/train\n";
        content += "val: " + val_images_path + "\n";
        content += "# 任务 " + task + "；训练集 " + std::to_string(result.train_images) +
                   " 张 / 验证集 " + std::to_string(result.val_images) + " 张 / 共 " +
                   std::to_string(result.total_boxes) + " 个框 / " +
                   std::to_string(result.total_keypoints) + " 个已标关键点\n";
        if (task == "pose") {
            // kpt_shape 必须与权重结构一致，否则训练直接报错；
            // flip_idx 不写会默认成恒等映射，水平翻转增强时左右关键点标签会错位
            // —— 训练不报错，只是模型学出左右不一致的解剖结构。
            content += "kpt_shape: [" + std::to_string(schema_.kpt_shape[0]) + ", " +
                       std::to_string(schema_.kpt_shape[1]) + "]\n";
            content += "flip_idx: [";
            for (std::size_t i = 0; i < schema_.flip_idx.size(); ++i) {
                if (i > 0) content += ", ";
                content += std::to_string(schema_.flip_idx[i]);
            }
            content += "]\n";
        }
        content += "nc: " + std::to_string(result.classes.size()) + "\n";
        content += "names:\n";
        for (std::size_t i = 0; i < result.classes.size(); ++i) {
            content += "  " + std::to_string(i) + ": " + result.classes[i] + "\n";
        }
        std::ofstream out(data_yaml, std::ios::binary);
        if (out) out << content;
    }

    // classes.txt 是 labelImg 等工具的通用类别清单，顺手写一份便于交叉检查
    {
        std::ofstream out(target / "classes.txt", std::ios::binary);
        if (out) {
            for (const auto& name : result.classes) out << name << "\n";
        }
    }
    if (task == "pose") {
        std::ofstream out(target / "keypoints.txt", std::ios::binary);
        if (out) {
            for (int i = 0; i < schema_.keypoint_count; ++i) {
                out << i << ": " << schema_.names[static_cast<std::size_t>(i)] << "（"
                    << schema_.names_zh[static_cast<std::size_t>(i)] << "）\n";
            }
        }
    }

    return result;
}

// ===========================================================================
// FrameMeta → JSON
// ===========================================================================
http::Json frame_meta_to_json(const FrameMeta& meta, bool with_kpt_count) {
    using http::Json;
    Json out = Json::object();
    out["id"] = meta.id;
    out["camera_id"] = meta.camera_id;
    out["width"] = meta.width;
    out["height"] = meta.height;
    out["mime_type"] = meta.mime_type;
    out["image_size"] = meta.image_size;
    out["box_count"] = meta.box_count;
    if (with_kpt_count) {
        // kpt_count 不是数据库列，由列表接口聚合回填。
        // 但**单帧详情**也带着它（FrameMeta 是 FrameDetail 的基类），
        // 所以两处都要输出，顺序也一样。
        out["kpt_count"] = meta.kpt_count;
    }
    out["note"] = meta.note;
    out["created_at"] = meta.created_at.empty() ? Json(nullptr) : Json(meta.created_at);
    out["updated_at"] = meta.updated_at.empty() ? Json(nullptr) : Json(meta.updated_at);
    return out;
}

}  // namespace app::services
