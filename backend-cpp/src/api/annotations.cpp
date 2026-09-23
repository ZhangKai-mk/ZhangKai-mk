//   数据标注 API（对应 Python 版 app/api/v1/annotations.py）
//
//     GET    /api/v1/annotations/classes              允许的类别清单
//     GET    /api/v1/annotations/schema               姿态方案（关键点名/骨架/形状）
//     POST   /api/v1/annotations/prelabel             AI 预标注（转发给 AI 服务）
//     POST   /api/v1/annotations/import-snapshots     把告警截图批量导入标注队列
//     POST   /api/v1/annotations/frames               保存"一帧 + 若干框（+关键点）"
//     GET    /api/v1/annotations/frames               列表（仅元数据，不含图片）
//     GET    /api/v1/annotations/frames/{id}          单帧详情（含框与关键点）
//     GET    /api/v1/annotations/frames/{id}/image    单帧图片
//     PUT    /api/v1/annotations/frames/{id}/boxes    整帧重标注（覆盖）
//     DELETE /api/v1/annotations/frames/{id}          删除一帧
//     GET    /api/v1/annotations/stats                 统计
//     POST   /api/v1/annotations/export               导出 YOLO 数据集
//
// ============================================================================
// ⚠️ 这个模块里有两层校验，分界必须严格照抄，否则会静默改变行为
// ============================================================================
// Python 版的 BoxIn 是 pydantic 模型，而"类别白名单"和"框太小"是 service 层
// 才检查的。于是同一个"非法框"会走向完全不同的结果：
//
//   · **pydantic 层**（label 空/超长、坐标越界或缺失、visible 越界）→ 整个请求 422，
//     一个框都不落库。
//   · **service 层**（类别不在白名单、框太小、关键点个数不对）
//     → 该框被**丢弃**但请求仍是 201，丢弃原因放在响应体的 `dropped` 里。
//
// 实测确认（backend/app/api/v1/annotations.py）：
//   {"boxes":[{"label":""}]}            → 422 string_too_short
//   {"boxes":[{"label":"unknown_cls"}]} → 201，dropped=["第 1 个框：未知类别 ..."]
//
// 为什么要在意这个区别：如果把白名单检查也提到 API 层做 422，
// 那么"一次提交里有 1 个框写错类别"就会导致**另外 19 个正确的框全部丢失** ——
// 而 Python 的行为是保留 19 个、告诉你第 20 个为什么被丢。
// 这是使用体验上的实质差异，不是形式问题。

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../services/annotation_service.hpp"
#include "../services/prelabel_client.hpp"

namespace app::api {
namespace {

using http::Json;

// ---------------------------------------------------------------------------
// BoxIn / KeypointIn 的 pydantic 层校验
// ---------------------------------------------------------------------------
// 对应的 Python 定义（app/schemas/annotation.py）：
//   KeypointIn: x/y = float, ge=0, le=1（**必填**）; visible = int, ge=0, le=2, 默认 2
//   BoxIn:      label = str, min_length=1, max_length=64（必填）
//               x1/y1/x2/y2 = float, ge=0, le=1（**必填**）
//               keypoints = List[KeypointIn], 默认 []
//
// 注意 loc 的前缀是 ["body","boxes",i,...]（**不是** detections）。
constexpr double kCoordMin = 0.0;
constexpr double kCoordMax = 1.0;

// 必填、且范围在 0~1 的浮点字段（BoxIn 的坐标与 KeypointIn 的 x/y 共用）
void required_coord(const Json& parent, const char* key, const Json& prefix,
                    double& out, std::vector<http::ValidationItem>& errors) {
    const Json loc = http::field_loc(prefix, key);
    switch (http::field_state(parent, key)) {
        case http::FieldState::Missing:
            http::append_missing_error(errors, loc, parent);
            out = 0.0;
            return;
        case http::FieldState::Null:
            http::append_null_error(errors, loc, "float");
            out = 0.0;
            return;
        case http::FieldState::Present: {
            double value = 0.0;
            if (!http::coerce_double(parent[key], loc, value, errors)) {
                out = 0.0;
                return;
            }
            // 越界才报错；注意 pydantic 的文案里上界写成 "1"（不带小数点）
            if (value < kCoordMin) {
                http::ValidationItem item;
                item.type = "greater_than_equal";
                item.msg = "Input should be greater than or equal to 0";
                item.loc = loc;
                item.input = parent[key];
                item.has_input = true;
                item.ctx = Json{{"ge", kCoordMin}};
                errors.push_back(std::move(item));
            } else if (value > kCoordMax) {
                http::ValidationItem item;
                item.type = "less_than_equal";
                item.msg = "Input should be less than or equal to 1";
                item.loc = loc;
                item.input = parent[key];
                item.has_input = true;
                item.ctx = Json{{"le", kCoordMax}};
                errors.push_back(std::move(item));
            }
            out = value;
            return;
        }
    }
}

// 校验一个 KeypointIn
void validate_keypoint(const Json& point, const Json& prefix,
                       std::vector<http::ValidationItem>& errors) {
    if (!point.is_object()) {
        http::ValidationItem item;
        item.type = "model_type";
        item.loc = prefix;
        item.msg = "Input should be a valid dictionary or instance of KeypointIn";
        item.input = point;
        item.has_input = true;
        errors.push_back(std::move(item));
        return;
    }

    double ignored = 0.0;
    required_coord(point, "x", prefix, ignored, errors);
    required_coord(point, "y", prefix, ignored, errors);

    // visible: int, ge=0, le=2, 默认 2
    const Json loc = http::field_loc(prefix, "visible");
    switch (http::field_state(point, "visible")) {
        case http::FieldState::Missing:
            break;  // 默认 2，合法
        case http::FieldState::Null:
            http::append_null_error(errors, loc, "int");
            break;
        case http::FieldState::Present: {
            std::int64_t value = 0;
            if (!http::coerce_int(point["visible"], loc, value, errors)) break;
            if (value < 0) {
                http::ValidationItem item;
                item.type = "greater_than_equal";
                item.msg = "Input should be greater than or equal to 0";
                item.loc = loc;
                item.input = point["visible"];
                item.has_input = true;
                item.ctx = Json{{"ge", 0}};
                errors.push_back(std::move(item));
            } else if (value > 2) {
                http::ValidationItem item;
                item.type = "less_than_equal";
                item.msg = "Input should be less than or equal to 2";
                item.loc = loc;
                item.input = point["visible"];
                item.has_input = true;
                item.ctx = Json{{"le", 2}};
                errors.push_back(std::move(item));
            }
            break;
        }
    }
}

// 校验一组 BoxIn。返回 false 表示有 pydantic 层错误（调用方应直接 422）。
//
// 全部框都检查完再返回，而不是遇到第一个错就停 —— pydantic 一次返回所有错误，
// 前端才能一次性显示"第 1、3、7 个框有问题"，而不是让用户改一个提交一次。
bool validate_boxes(const Json& raw_boxes, std::vector<http::ValidationItem>& errors) {
    if (!raw_boxes.is_array()) {
        http::ValidationItem item;
        item.type = "list_type";
        item.loc = Json::array({"body", "boxes"});
        item.msg = "Input should be a valid list";
        item.input = raw_boxes;
        item.has_input = true;
        errors.push_back(std::move(item));
        return false;
    }

    const std::size_t before = errors.size();
    std::size_t index = 0;
    for (const auto& box : raw_boxes) {
        const Json prefix = Json::array({"body", "boxes", index});
        if (!box.is_object()) {
            http::ValidationItem item;
            item.type = "model_type";
            item.loc = prefix;
            item.msg = "Input should be a valid dictionary or instance of BoxIn";
            item.input = box;
            item.has_input = true;
            errors.push_back(std::move(item));
        } else {
            // label: str, min_length=1, max_length=64（必填）
            const Json label_loc = http::field_loc(prefix, "label");
            switch (http::field_state(box, "label")) {
                case http::FieldState::Missing:
                    http::append_missing_error(errors, label_loc, box);
                    break;
                case http::FieldState::Null:
                    http::append_null_error(errors, label_loc, "str");
                    break;
                case http::FieldState::Present: {
                    std::string label;
                    if (http::coerce_string(box["label"], label_loc, label, errors)) {
                        std::size_t chars = 0;
                        for (unsigned char ch : label) {
                            if ((ch & 0xC0) != 0x80) ++chars;
                        }
                        if (chars < 1) {
                            http::ValidationItem item;
                            item.type = "string_too_short";
                            item.msg = "String should have at least 1 character";
                            item.loc = label_loc;
                            item.input = label;
                            item.has_input = true;
                            item.ctx = Json{{"min_length", 1}};
                            errors.push_back(std::move(item));
                        } else if (chars > 64) {
                            http::ValidationItem item;
                            item.type = "string_too_long";
                            item.msg = "String should have at most 64 characters";
                            item.loc = label_loc;
                            item.input = label;
                            item.has_input = true;
                            item.ctx = Json{{"max_length", 64}};
                            errors.push_back(std::move(item));
                        }
                    }
                    break;
                }
            }

            double ignored = 0.0;
            for (const char* coord : {"x1", "y1", "x2", "y2"}) {
                required_coord(box, coord, prefix, ignored, errors);
            }

            // keypoints: List[KeypointIn] = []
            if (box.contains("keypoints") && !box["keypoints"].is_null()) {
                if (!box["keypoints"].is_array()) {
                    http::ValidationItem item;
                    item.type = "list_type";
                    item.loc = http::field_loc(prefix, "keypoints");
                    item.msg = "Input should be a valid list";
                    item.input = box["keypoints"];
                    item.has_input = true;
                    errors.push_back(std::move(item));
                } else {
                    std::size_t point_index = 0;
                    for (const auto& point : box["keypoints"]) {
                        validate_keypoint(
                            point,
                            Json::array({"body", "boxes", index, "keypoints", point_index}),
                            errors);
                        ++point_index;
                    }
                }
            } else if (box.contains("keypoints") && box["keypoints"].is_null()) {
                http::append_null_error(errors,
                                        http::field_loc(prefix, "keypoints"), "list");
            }
        }
        ++index;
    }
    return errors.size() == before;
}

// 把 http_util 的 coerce_* 系列（它们只往 errors 里追加，不碰 HTTP）
// 桥接到"直接写响应"的用法。
//
// 为什么要这层：coerce_* 特意设计成不知道 HTTP 的存在（这样它们能被
// 4 个请求模型的归一化共用，也能被单元测试直接调用）。
// 而查询参数与路径参数的解析只有一两行上下文，单独开一个 errors 向量
// 再手动转成响应太啰嗦，所以在这里收一次口。
bool fail_with(httplib::Response& res, const std::vector<http::ValidationItem>& errors) {
    if (errors.empty()) return false;
    http::validation_error(res, errors);
    return true;
}

// 查询参数的布尔解析。FastAPI 对 "true"/"false"/"1"/"0"/"yes"/"no"/"on"/"off"
// 都接受，非法值返回 422（loc 是 ["query", name]）。
bool parse_query_bool(const httplib::Request& req, const std::string& name,
                      bool fallback, httplib::Response& res) {
    const auto it = req.params.find(name);
    if (it == req.params.end()) return fallback;
    bool value = false;
    std::vector<http::ValidationItem> errors;
    if (!http::coerce_bool(Json(it->second), Json::array({"query", name}), value, errors)) {
        fail_with(res, errors);
        return fallback;
    }
    return value;
}

// 查询参数的整数解析（带 ge/le 约束）
std::optional<long long> parse_query_int(const httplib::Request& req,
                                         const std::string& name, long long fallback,
                                         long long minimum, long long maximum,
                                         httplib::Response& res) {
    const auto it = req.params.find(name);
    if (it == req.params.end()) return fallback;

    const std::string raw = it->second;
    const Json loc = Json::array({"query", name});
    std::int64_t value = 0;
    std::vector<http::ValidationItem> errors;
    if (!http::coerce_int(Json(raw), loc, value, errors)) {
        fail_with(res, errors);
        return std::nullopt;
    }
    if (value < minimum) {
        http::ValidationItem item;
        item.type = "greater_than_equal";
        item.msg = "Input should be greater than or equal to " + std::to_string(minimum);
        item.loc = loc;
        item.input = raw;
        item.has_input = true;
        item.ctx = Json{{"ge", minimum}};
        http::validation_error(res, std::vector<http::ValidationItem>{item});
        return std::nullopt;
    }
    if (value > maximum) {
        http::ValidationItem item;
        item.type = "less_than_equal";
        item.msg = "Input should be less than or equal to " + std::to_string(maximum);
        item.loc = loc;
        item.input = raw;
        item.has_input = true;
        item.ctx = Json{{"le", maximum}};
        http::validation_error(res, std::vector<http::ValidationItem>{item});
        return std::nullopt;
    }
    return value;
}

std::string query_string(const httplib::Request& req, const std::string& name) {
    const auto it = req.params.find(name);
    return it == req.params.end() ? std::string() : it->second;
}

// FrameSaved / FrameDetail 的响应体。
// 字段顺序 = FrameMeta 声明顺序 + boxes + dropped
Json frame_saved_to_json(const services::FrameSaved& saved, bool with_dropped) {
    Json out = services::frame_meta_to_json(saved.meta, true);
    out["boxes"] = saved.boxes;
    if (with_dropped) out["dropped"] = saved.dropped;
    return out;
}

std::string path_string(const httplib::Request& req, std::size_t index) {
    if (index >= req.matches.size()) return {};
    return req.matches[index].str();
}

}  // namespace

void register_annotation_routes(httplib::Server& server, ApiContext& ctx) {
    // -----------------------------------------------------------------------
    // GET /annotations/classes
    // -----------------------------------------------------------------------
    server.Get("/api/v1/annotations/classes", [&ctx](const httplib::Request&,
                                                     httplib::Response& res) {
        services::AnnotationService service(*ctx.db, ctx.config);
        Json response = Json::object();
        response["classes"] = service.classes();
        http::json(res, 200, response);
    });

    // -----------------------------------------------------------------------
    // GET /annotations/schema —— 前后端与导出共用的关键点定义
    // -----------------------------------------------------------------------
    server.Get("/api/v1/annotations/schema", [&ctx](const httplib::Request&,
                                                    httplib::Response& res) {
        services::AnnotationService service(*ctx.db, ctx.config);
        Json response = Json::object();
        response["classes"] = service.classes();
        response["pose"] = services::kpt_schema_to_json(service.schema());
        http::json(res, 200, response);
    });

    // -----------------------------------------------------------------------
    // POST /annotations/prelabel —— 转发给 AI 服务
    //
    // 这个接口**不校验图片**：图片会原样转发给 AI 服务，由它用 cv2 解码并
    // 拒绝非法内容。在这里再解码一遍（1080p JPEG 要几毫秒）纯属浪费。
    // -----------------------------------------------------------------------
    server.Post("/api/v1/annotations/prelabel",
                [&ctx](const httplib::Request& req, httplib::Response& res) {
                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    std::vector<http::ValidationItem> errors;
                    std::string image_base64;
                    {
                        const Json loc = Json::array({"body", "image_base64"});
                        switch (http::field_state(*body, "image_base64")) {
                            case http::FieldState::Missing:
                                http::append_missing_error(errors, loc, *body);
                                break;
                            case http::FieldState::Null:
                                http::append_null_error(errors, loc, "str");
                                break;
                            case http::FieldState::Present: {
                                std::string value;
                                if (http::coerce_string((*body)["image_base64"], loc, value,
                                                        errors)) {
                                    if (value.empty()) {
                                        http::ValidationItem item;
                                        item.type = "string_too_short";
                                        item.msg = "String should have at least 1 character";
                                        item.loc = loc;
                                        item.input = value;
                                        item.has_input = true;
                                        item.ctx = Json{{"min_length", 1}};
                                        errors.push_back(std::move(item));
                                    }
                                    image_base64 = std::move(value);
                                }
                                break;
                            }
                        }
                    }
                    // conf: float = 0.35, ge=0.05, le=0.95
                    const double conf = http::double_field_between(
                        *body, "conf", 0.35, 0.05, 0.95, errors);

                    if (!errors.empty()) {
                        http::validation_error(res, errors);
                        return;
                    }

                    services::AnnotationService service(*ctx.db, ctx.config);
                    services::PrelabelClient client(ctx.config.prelabel_url, service.schema());
                    const auto result = client.prelabel(image_base64, conf);

                    // PrelabelResponse 的字段顺序：
                    // available, message, model_kpt_count, persons
                    Json response = Json::object();
                    response["available"] = result.available;
                    response["message"] = result.message;
                    response["model_kpt_count"] = result.model_kpt_count;
                    Json persons = Json::array();
                    for (const auto& person : result.persons) {
                        Json item = Json::object();
                        item["label"] = person.label;
                        item["score"] = person.score;
                        item["x1"] = person.x1;
                        item["y1"] = person.y1;
                        item["x2"] = person.x2;
                        item["y2"] = person.y2;
                        item["keypoints"] = person.keypoints;
                        persons.push_back(std::move(item));
                    }
                    response["persons"] = std::move(persons);
                    http::json(res, 200, response);
                });

    // -----------------------------------------------------------------------
    // POST /annotations/import-snapshots
    // -----------------------------------------------------------------------
    server.Post("/api/v1/annotations/import-snapshots",
                [&ctx](const httplib::Request& req, httplib::Response& res) {
                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    std::vector<http::ValidationItem> errors;
                    // limit: int = 20, ge=1, le=200
                    const auto raw_limit = http::int_field_between(*body, "limit", 20, 1, 200, errors);
                    // 其余三个都是 Optional / 有默认值
                    Json camera_id = nullptr;
                    Json alarm_type = nullptr;
                    http::optional_string_field(*body, "camera_id", camera_id, errors);
                    http::optional_string_field(*body, "alarm_type", alarm_type, errors);
                    const bool prelabel = http::bool_field(*body, "prelabel", true, errors);

                    if (!errors.empty()) {
                        http::validation_error(res, errors);
                        return;
                    }

                    services::AnnotationService service(*ctx.db, ctx.config);
                    const auto result = service.import_from_snapshots(
                        static_cast<int>(raw_limit),
                        camera_id.is_string() ? camera_id.get<std::string>() : std::string(),
                        alarm_type.is_string() ? alarm_type.get<std::string>() : std::string(),
                        prelabel);

                    // ImportFromSnapshotsResponse 字段顺序：
                    // imported, frame_ids, prelabeled_frames, skipped, message
                    Json response = Json::object();
                    response["imported"] = result.imported;
                    response["frame_ids"] = result.frame_ids;
                    response["prelabeled_frames"] = result.prelabeled_frames;
                    response["skipped"] = result.skipped;
                    response["message"] = result.message;
                    http::json(res, 200, response);
                });

    // -----------------------------------------------------------------------
    // POST /annotations/frames —— 保存一帧（成功 201）
    // -----------------------------------------------------------------------
    server.Post("/api/v1/annotations/frames",
                [&ctx](const httplib::Request& req, httplib::Response& res) {
                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    std::vector<http::ValidationItem> errors;

                    // camera_id: str = "", max_length=64
                    std::string camera_id;
                    {
                        const Json loc = Json::array({"body", "camera_id"});
                        if (http::field_state(*body, "camera_id") == http::FieldState::Present) {
                            std::string value;
                            if (http::coerce_string((*body)["camera_id"], loc, value, errors)) {
                                std::size_t chars = 0;
                                for (unsigned char ch : value) {
                                    if ((ch & 0xC0) != 0x80) ++chars;
                                }
                                if (chars > 64) {
                                    http::ValidationItem item;
                                    item.type = "string_too_long";
                                    item.msg = "String should have at most 64 characters";
                                    item.loc = loc;
                                    item.input = value;
                                    item.has_input = true;
                                    item.ctx = Json{{"max_length", 64}};
                                    errors.push_back(std::move(item));
                                }
                                camera_id = std::move(value);
                            }
                        } else if (http::field_state(*body, "camera_id") == http::FieldState::Null) {
                            http::append_null_error(errors, loc, "str");
                        }
                    }

                    // image_base64: str, min_length=1（必填）
                    std::string image_base64;
                    {
                        const Json loc = Json::array({"body", "image_base64"});
                        switch (http::field_state(*body, "image_base64")) {
                            case http::FieldState::Missing:
                                http::append_missing_error(errors, loc, *body);
                                break;
                            case http::FieldState::Null:
                                http::append_null_error(errors, loc, "str");
                                break;
                            case http::FieldState::Present: {
                                std::string value;
                                if (http::coerce_string((*body)["image_base64"], loc, value,
                                                        errors)) {
                                    if (value.empty()) {
                                        http::ValidationItem item;
                                        item.type = "string_too_short";
                                        item.msg = "String should have at least 1 character";
                                        item.loc = loc;
                                        item.input = value;
                                        item.has_input = true;
                                        item.ctx = Json{{"min_length", 1}};
                                        errors.push_back(std::move(item));
                                    }
                                    image_base64 = std::move(value);
                                }
                                break;
                            }
                        }
                    }

                    // note: str = "", max_length=255
                    std::string note;
                    {
                        const Json loc = Json::array({"body", "note"});
                        if (http::field_state(*body, "note") == http::FieldState::Present) {
                            std::string value;
                            if (http::coerce_string((*body)["note"], loc, value, errors)) {
                                std::size_t chars = 0;
                                for (unsigned char ch : value) {
                                    if ((ch & 0xC0) != 0x80) ++chars;
                                }
                                if (chars > 255) {
                                    http::ValidationItem item;
                                    item.type = "string_too_long";
                                    item.msg = "String should have at most 255 characters";
                                    item.loc = loc;
                                    item.input = value;
                                    item.has_input = true;
                                    item.ctx = Json{{"max_length", 255}};
                                    errors.push_back(std::move(item));
                                }
                                note = std::move(value);
                            }
                        } else if (http::field_state(*body, "note") == http::FieldState::Null) {
                            http::append_null_error(errors, loc, "str");
                        }
                    }

                    // boxes: List[BoxIn] = []
                    Json boxes = Json::array();
                    if (body->contains("boxes")) {
                        if ((*body)["boxes"].is_null()) {
                            http::append_null_error(errors,
                                                    Json::array({"body", "boxes"}), "list");
                        } else {
                            validate_boxes((*body)["boxes"], errors);
                            if ((*body)["boxes"].is_array()) boxes = (*body)["boxes"];
                        }
                    }

                    if (!errors.empty()) {
                        http::validation_error(res, errors);
                        return;
                    }

                    services::AnnotationService service(*ctx.db, ctx.config);
                    try {
                        const auto saved =
                            service.create_frame(camera_id, image_base64, boxes, note);
                        http::json(res, 201, frame_saved_to_json(saved, true));
                    } catch (const services::AnnotationError& error) {
                        // 图片不合法等业务错误 → 422，detail 是**字符串**
                        http::unprocessable(res, error.what());
                    }
                });

    // -----------------------------------------------------------------------
    // GET /annotations/frames —— 列表（仅元数据）
    // -----------------------------------------------------------------------
    server.Get("/api/v1/annotations/frames",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   const bool only_empty = parse_query_bool(req, "only_empty", false, res);
                   const bool only_pose = parse_query_bool(req, "only_pose", false, res);
                   const auto limit = parse_query_int(req, "limit", 60, 1, 200, res);
                   if (!limit.has_value()) return;
                   const auto offset = parse_query_int(req, "offset", 0, 0, LLONG_MAX, res);
                   if (!offset.has_value()) return;
                   // 如果上面的解析已经写了响应，就不要再往下走
                   if (res.status == 422) return;

                   services::AnnotationService service(*ctx.db, ctx.config);
                   const auto page = service.list_frames(query_string(req, "camera_id"),
                                                         only_empty, only_pose,
                                                         static_cast<int>(*limit),
                                                         static_cast<int>(*offset));

                   Json items = Json::array();
                   for (const auto& meta : page.items) {
                       items.push_back(services::frame_meta_to_json(meta, true));
                   }
                   Json response = Json::object();
                   response["total"] = page.total;
                   response["items"] = std::move(items);
                   http::json(res, 200, response);
               });

    // -----------------------------------------------------------------------
    // GET /annotations/frames/{id}/image —— 必须与 /{id} 用不同的正则，
    // 否则 "123/image" 会被 /([^/]+) 吞掉（这里是 /([^/]+)/image，不冲突）
    // -----------------------------------------------------------------------
    server.Get(R"(/api/v1/annotations/frames/([^/]+)/image)",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   const std::string raw = path_string(req, 1);
                   std::int64_t frame_id = 0;
                   {
                       std::vector<http::ValidationItem> errors;
                       if (!http::coerce_int(Json(raw), Json::array({"path", "frame_id"}),
                                             frame_id, errors)) {
                           fail_with(res, errors);
                           return;
                       }
                   }

                   services::AnnotationService service(*ctx.db, ctx.config);
                   const auto image = service.get_image(frame_id);
                   if (!image.has_value()) {
                       http::not_found(res, "Frame not found");
                       return;
                   }
                   // 帧内容一旦写入就不会变（重标注只改框），可以放心长缓存
                   http::set_header_replacing(res, "Cache-Control",
                                              "public, max-age=86400");
                   res.set_content(image->first, image->second);
               });

    // -----------------------------------------------------------------------
    // PUT /annotations/frames/{id}/boxes —— 整帧重标注
    // -----------------------------------------------------------------------
    server.Put(R"(/api/v1/annotations/frames/([^/]+)/boxes)",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   std::int64_t frame_id = 0;
                   {
                       std::vector<http::ValidationItem> errors;
                       if (!http::coerce_int(Json(path_string(req, 1)),
                                             Json::array({"path", "frame_id"}), frame_id,
                                             errors)) {
                           fail_with(res, errors);
                           return;
                       }
                   }
                   const auto body = http::parse_json_body(req, res);
                   if (!body.has_value()) return;

                   std::vector<http::ValidationItem> errors;
                   Json boxes = Json::array();
                   if (body->contains("boxes")) {
                       if ((*body)["boxes"].is_null()) {
                           http::append_null_error(errors,
                                                   Json::array({"body", "boxes"}), "list");
                       } else {
                           validate_boxes((*body)["boxes"], errors);
                           if ((*body)["boxes"].is_array()) boxes = (*body)["boxes"];
                       }
                   }
                   // note: Optional[str] = None，max_length=255
                   std::optional<std::string> note;
                   if (http::field_state(*body, "note") == http::FieldState::Present) {
                       const Json loc = Json::array({"body", "note"});
                       std::string value;
                       if (http::coerce_string((*body)["note"], loc, value, errors)) {
                           std::size_t chars = 0;
                           for (unsigned char ch : value) {
                               if ((ch & 0xC0) != 0x80) ++chars;
                           }
                           if (chars > 255) {
                               http::ValidationItem item;
                               item.type = "string_too_long";
                               item.msg = "String should have at most 255 characters";
                               item.loc = loc;
                               item.input = value;
                               item.has_input = true;
                               item.ctx = Json{{"max_length", 255}};
                               errors.push_back(std::move(item));
                           } else {
                               note = std::move(value);
                           }
                       }
                   } else if (http::field_state(*body, "note") == http::FieldState::Null) {
                       // Optional：显式 null 合法，等价于"不改 note"
                       note.reset();
                   }

                   if (!errors.empty()) {
                       http::validation_error(res, errors);
                       return;
                   }

                   services::AnnotationService service(*ctx.db, ctx.config);
                   try {
                       auto [meta, dropped] = service.replace_boxes(frame_id, boxes, note);
                       if (!meta.has_value()) {
                           http::not_found(res, "Frame not found");
                           return;
                       }
                       services::FrameSaved saved;
                       saved.meta = *meta;
                       saved.boxes = service.get_boxes_with_keypoints(frame_id);
                       saved.dropped = std::move(dropped);
                       http::json(res, 200, frame_saved_to_json(saved, true));
                   } catch (const services::AnnotationError& error) {
                       http::unprocessable(res, error.what());
                   }
               });

    // -----------------------------------------------------------------------
    // DELETE /annotations/frames/{id}
    // -----------------------------------------------------------------------
    server.Delete(R"(/api/v1/annotations/frames/([^/]+))",
                  [&ctx](const httplib::Request& req, httplib::Response& res) {
                      std::int64_t frame_id = 0;
                      {
                          std::vector<http::ValidationItem> errors;
                          if (!http::coerce_int(Json(path_string(req, 1)),
                                                Json::array({"path", "frame_id"}), frame_id,
                                                errors)) {
                              fail_with(res, errors);
                              return;
                          }
                      }
                      services::AnnotationService service(*ctx.db, ctx.config);
                      if (!service.delete_frame(frame_id)) {
                          http::not_found(res, "Frame not found");
                          return;
                      }
                      Json response = Json::object();
                      response["ok"] = true;
                      response["id"] = frame_id;
                      http::json(res, 200, response);
                  });

    // -----------------------------------------------------------------------
    // GET /annotations/stats
    // -----------------------------------------------------------------------
    server.Get("/api/v1/annotations/stats", [&ctx](const httplib::Request&,
                                                   httplib::Response& res) {
        services::AnnotationService service(*ctx.db, ctx.config);
        http::json(res, 200, service.stats());
    });

    // -----------------------------------------------------------------------
    // POST /annotations/export
    // -----------------------------------------------------------------------
    server.Post("/api/v1/annotations/export",
                [&ctx](const httplib::Request& req, httplib::Response& res) {
                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    std::vector<http::ValidationItem> errors;

                    // output_dir: Optional[str] = None
                    Json output_dir = nullptr;
                    http::optional_string_field(*body, "output_dir", output_dir, errors);

                    // task: str = "pose", pattern="^(detect|pose)$"
                    std::string task = "pose";
                    {
                        const Json loc = Json::array({"body", "task"});
                        if (http::field_state(*body, "task") == http::FieldState::Present) {
                            std::string value;
                            if (http::coerce_string((*body)["task"], loc, value, errors)) {
                                if (value != "detect" && value != "pose") {
                                    http::ValidationItem item;
                                    item.type = "string_pattern_mismatch";
                                    item.msg =
                                        "String should match pattern '^(detect|pose)$'";
                                    item.loc = loc;
                                    item.input = value;
                                    item.has_input = true;
                                    item.ctx = Json{{"pattern", "^(detect|pose)$"}};
                                    errors.push_back(std::move(item));
                                } else {
                                    task = std::move(value);
                                }
                            }
                        } else if (http::field_state(*body, "task") == http::FieldState::Null) {
                            http::append_null_error(errors, loc, "str");
                        }
                    }

                    // val_percent: int = 20, ge=0, le=50
                    const auto val_percent =
                        http::int_field_between(*body, "val_percent", 20, 0, 50, errors);
                    // include_empty / clean: bool = True
                    const bool include_empty =
                        http::bool_field(*body, "include_empty", true, errors);
                    const bool clean = http::bool_field(*body, "clean", true, errors);

                    if (!errors.empty()) {
                        http::validation_error(res, errors);
                        return;
                    }

                    services::AnnotationService service(*ctx.db, ctx.config);
                    try {
                        const auto result = service.export_yolo(
                            output_dir.is_string()
                                ? std::optional<std::string>(output_dir.get<std::string>())
                                : std::nullopt,
                            task, static_cast<int>(val_percent), include_empty, clean);

                        // ExportResponse 字段顺序（= pydantic 声明顺序）
                        Json response = Json::object();
                        response["output_dir"] = result.output_dir;
                        response["data_yaml"] = result.data_yaml;
                        response["task"] = result.task;
                        response["classes"] = result.classes;
                        response["kpt_shape"] = result.kpt_shape.has_value()
                                                    ? Json(*result.kpt_shape)
                                                    : Json(nullptr);
                        response["flip_idx"] = result.flip_idx.has_value()
                                                   ? Json(*result.flip_idx)
                                                   : Json(nullptr);
                        response["train_images"] = result.train_images;
                        response["val_images"] = result.val_images;
                        response["total_boxes"] = result.total_boxes;
                        response["total_keypoints"] = result.total_keypoints;
                        response["boxes_without_keypoints"] = result.boxes_without_keypoints;
                        response["skipped_empty"] = result.skipped_empty;
                        response["empty_included"] = result.empty_included;
                        response["effective_val_percent"] = result.effective_val_percent;
                        response["skipped_bad_label"] = result.skipped_bad_label;
                        http::json(res, 200, response);
                    } catch (const services::AnnotationError& error) {
                        // 目录穿越防护触发时走这里 → 422，detail 是字符串
                        http::unprocessable(res, error.what());
                    }
                });

    // -----------------------------------------------------------------------
    // GET /annotations/frames/{id} —— 放在最后注册，避免它先匹配掉 /{id}/image
    // （两条正则不冲突，但把更具体的写在前面对读代码的人更友好）
    // -----------------------------------------------------------------------
    server.Get(R"(/api/v1/annotations/frames/([^/]+))",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   std::int64_t frame_id = 0;
                   {
                       std::vector<http::ValidationItem> errors;
                       if (!http::coerce_int(Json(path_string(req, 1)),
                                             Json::array({"path", "frame_id"}), frame_id,
                                             errors)) {
                           fail_with(res, errors);
                           return;
                       }
                   }
                   services::AnnotationService service(*ctx.db, ctx.config);
                   const auto meta = service.get_frame(frame_id);
                   if (!meta.has_value()) {
                       http::not_found(res, "Frame not found");
                       return;
                   }
                   services::FrameSaved saved;
                   saved.meta = *meta;
                   saved.boxes = service.get_boxes_with_keypoints(frame_id);
                   // FrameDetail 没有 dropped
                   http::json(res, 200, frame_saved_to_json(saved, false));
               });
}

}  // namespace app::api
