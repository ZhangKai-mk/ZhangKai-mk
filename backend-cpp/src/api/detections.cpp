//   实时检测结果 API（对应 Python 版 app/api/v1/detections.py）
//
//     POST /api/v1/detections/{camera_id}    AI 服务写入最新推理结果（约 5Hz）
//     GET  /api/v1/detections/{camera_id}    前端轮询获取单路
//     GET  /api/v1/detections                获取全部摄像头的最新结果
//
// ============================================================================
// 为什么这里要花力气做"请求体归一化"
// ============================================================================
// Python 版把校验交给 pydantic：`payload: DetectionFrame` 一进来，
// 缺失字段自动填默认值、多余字段自动丢掉、数值自动转成声明类型。
// C++ 版没有这层框架，如果不显式做，会有两个后果：
//   1. AI 服务稍微少传一个字段（比如某次改动漏了 posture），
//      存进去的就是"缺字段的帧"，前端画框时读到 undefined 就静默不画；
//   2. 前端拿到的 `confidence` 可能是 int（`1`）而不是 float（`1.0`），
//      JS 里虽然不报错，但迁移验收时逐字段 diff 会一片红，干扰排查。
// 所以这里按 schema 声明**逐字段补齐 + 定序**，把它当成契约的一部分。
//
// 字段默认值来自 backend/app/schemas/detection.py：
//   DetectionFrame:   frame_width=0, frame_height=0, alarm=False,
//                     alarm_type=None, detections=[], sleeping_progress=None
//   Detection:        label="person", confidence=0.0, bbox=必填,
//                     posture="unknown", keypoints=None
//   SleepingProgress: 五个字段全为 0.0

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../services/detection_store.hpp"

namespace app::api {
namespace {

using http::Json;

// 把任意 JSON 值转成 double；不是数字就返回 nullopt

// 校验并归一化一个 Detection。
//
// 这里**不**提前 return：pydantic 会一次性返回同一个请求体里的**所有**错误，
// 不是遇到第一个就停。前端靠这个一次性看到"哪几个框有问题"；
// 逐个报错会让用户改一个、提交、再发现下一个。
void normalize_detection(const Json& raw, std::size_t index, Json& out,
                         std::vector<http::ValidationItem>& errors) {
    const Json prefix = Json::array({"body", "detections", index});

    if (!raw.is_object()) {
        http::ValidationItem item;
        item.type = "model_type";
        item.loc = prefix;
        item.msg = "Input should be a valid dictionary or instance of Detection";
        item.input = raw;
        item.has_input = true;
        errors.push_back(std::move(item));
        out = Json::object();
        return;
    }

    Json detection = Json::object();

    // label: str = "person"
    detection["label"] = http::string_field(raw, "label", "person", errors, prefix);

    // confidence: float = 0.0, ge=0.0, le=1.0
    detection["confidence"] =
        http::double_field_between(raw, "confidence", 0.0, 0.0, 1.0, errors, prefix);

    // bbox: List[float]，必填，min_length=4 / max_length=4
    {
        const Json loc = Json::array({"body", "detections", index, "bbox"});
        Json numbers = Json::array();
        switch (http::field_state(raw, "bbox")) {
            case http::FieldState::Missing:
                // Detection 里唯一一个真正必填（无默认值）的字段
                http::append_missing_error(errors, loc, raw);
                break;
            case http::FieldState::Null:
                http::append_null_error(errors, loc, "list");
                break;
            case http::FieldState::Present: {
                const auto& bbox = raw["bbox"];
                if (!bbox.is_array()) {
                    http::ValidationItem item;
                    item.type = "list_type";
                    item.loc = loc;
                    item.msg = "Input should be a valid list";
                    item.input = bbox;
                    item.has_input = true;
                    errors.push_back(std::move(item));
                    break;
                }
                if (bbox.size() != 4) {
                    const bool too_short = bbox.size() < 4;
                    http::ValidationItem item;
                    item.type = too_short ? "too_short" : "too_long";
                    item.loc = loc;
                    item.msg = too_short
                                   ? ("List should have at least 4 items after validation, not " +
                                      std::to_string(bbox.size()))
                                   : ("List should have at most 4 items after validation, not " +
                                      std::to_string(bbox.size()));
                    item.input = bbox;
                    item.has_input = true;
                    // ctx 里的 actual_length 是 pydantic 实际会输出的字段（实测确认），
                    // 少写它虽然不影响状态码，但逐字节对比时就是一处差异。
                    item.ctx = Json{{"field_type", "List"},
                                    {too_short ? "min_length" : "max_length", 4},
                                    {"actual_length", bbox.size()}};
                    errors.push_back(std::move(item));
                }
                // 逐个元素转成 double。
                // **必须**是 double：Python 的 model_dump() 会把 int 统一成 float，
                // 所以 bbox 永远是 [0.1,0.2,0.3,0.4] 而不会是 [0,0,1,1] 这种整数形式。
                std::size_t element = 0;
                for (const auto& entry : bbox) {
                    const Json element_loc =
                        Json::array({"body", "detections", index, "bbox", element});
                    double value = 0.0;
                    if (http::coerce_double(entry, element_loc, value, errors)) {
                        numbers.push_back(value);
                    } else {
                        numbers.push_back(0.0);  // 占位，保持下标与输入一致
                    }
                    ++element;
                }
                break;
            }
        }
        detection["bbox"] = std::move(numbers);
    }

    // posture: str = "unknown"
    detection["posture"] = http::string_field(raw, "posture", "unknown", errors, prefix);

    // keypoints: Optional[List[List[float]]] = None
    // 这一项**原样透传**：关键点是纯可视化数据，后端不参与任何计算，
    // 逐个校验反而会在 AI 服务换关键点集时变成不必要的耦合。
    if (raw.contains("keypoints")) {
        detection["keypoints"] = raw["keypoints"];
    } else {
        detection["keypoints"] = nullptr;
    }

    out = std::move(detection);
}

// 校验并归一化 DetectionFrame（字段顺序 = pydantic 模型声明顺序）
bool normalize_frame(const Json& raw, Json& out, httplib::Response& res) {
    std::vector<http::ValidationItem> errors;

    if (!raw.is_object()) {
        http::validation_error(res, "model_attributes_type", "",
                               "Input should be a valid dictionary or object to extract fields from",
                               raw);
        return false;
    }

    Json frame = Json::object();

    // frame_width / frame_height: int = 0, ge=0
    // 上界用 INT_MAX：Python 侧的 int 没有上限，这里只需要一个足够大的哨兵。
    frame["frame_width"] =
        http::int_field_between(raw, "frame_width", 0, 0, INT_MAX, errors);
    frame["frame_height"] =
        http::int_field_between(raw, "frame_height", 0, 0, INT_MAX, errors);

    // alarm: bool = False
    frame["alarm"] = http::bool_field(raw, "alarm", false, errors);

    // alarm_type: Optional[str] = None
    http::optional_string_field(raw, "alarm_type", frame["alarm_type"], errors);

    // detections: List[Detection] = []
    {
        Json raw_detections;
        http::array_field(raw, "detections", raw_detections, errors);
        Json detections = Json::array();
        std::size_t index = 0;
        for (const auto& entry : raw_detections) {
            Json detection;
            normalize_detection(entry, index, detection, errors);
            detections.push_back(std::move(detection));
            ++index;
        }
        frame["detections"] = std::move(detections);
    }

    // sleeping_progress: Optional[SleepingProgress] = None
    {
        Json raw_progress;
        http::optional_object_field(raw, "sleeping_progress", raw_progress, errors);
        if (raw_progress.is_object()) {
            const Json prefix = Json::array({"body", "sleeping_progress"});
            Json progress = Json::object();
            for (const char* name :
                 {"posture_seconds", "still_seconds", "motion",
                  "required_posture_seconds", "required_still_seconds"}) {
                progress[name] = http::double_field(raw_progress, name, 0.0, errors, prefix);
            }
            frame["sleeping_progress"] = std::move(progress);
        } else {
            frame["sleeping_progress"] = nullptr;
        }
    }

    if (!errors.empty()) {
        http::validation_error(res, errors);
        return false;
    }
    out = std::move(frame);
    return true;
}

// 校验并归一化 DetectionFrame（字段顺序 = pydantic 模型声明顺序）
// 把 store 里的记录整理成 DetectionFrameView 的形状。
//
// 为什么必须显式重建顺序：Python 版 GET 的 response_model=DetectionFrameView，
// FastAPI 会用 `DetectionFrameView(**record)` 重建，重建后字段顺序变成
// **模型声明顺序**，即 camera_id 被提到最前面（而 store 里它其实在末尾）。
// 实测确认：
//   camera_id, frame_width, frame_height, alarm, alarm_type,
//   detections, sleeping_progress, age_seconds, stale
Json to_view(const Json& record) {
    Json view = Json::object();
    view["camera_id"] = record.value("camera_id", "");
    view["frame_width"] = record.value("frame_width", 0);
    view["frame_height"] = record.value("frame_height", 0);
    view["alarm"] = record.value("alarm", false);
    view["alarm_type"] = record.contains("alarm_type") ? record["alarm_type"] : Json(nullptr);
    view["detections"] =
        record.contains("detections") ? record["detections"] : Json::array();
    view["sleeping_progress"] = record.contains("sleeping_progress")
                                    ? record["sleeping_progress"]
                                    : Json(nullptr);
    view["age_seconds"] = record.value("age_seconds", 0.0);
    view["stale"] = record.value("stale", false);
    return view;
}

}  // namespace

void register_detection_routes(httplib::Server& server, ApiContext& ctx) {
    (void)ctx;  // 检测结果全在内存，不碰数据库与 MQTT

    server.Post(R"(/api/v1/detections/([^/]+))",
                [](const httplib::Request& req, httplib::Response& res) {
                    // 路径参数用 ([^/]+) 而不是 (\d+)：camera_id 是字符串（如 "cam_1"），
                    // 用 \d+ 会让 /detections/cam_1 匹配不上 → 落到 404 兜底，
                    // 而不是往前走给出正确的 200/422。第 2 阶段的 alarms 路由踩过这个坑。
                    const std::string camera_id = req.matches[1];

                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    Json frame;
                    if (!normalize_frame(*body, frame, res)) return;

                    const auto count =
                        frame.contains("detections") && frame["detections"].is_array()
                            ? frame["detections"].size()
                            : 0u;
                    services::detection_store().update(camera_id, std::move(frame));

                    Json response = Json::object();
                    response["ok"] = true;
                    response["camera_id"] = camera_id;
                    response["count"] = count;
                    http::json(res, 200, response);
                });

    server.Get(R"(/api/v1/detections/([^/]+))",
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string camera_id = req.matches[1];
                   const auto record = services::detection_store().get(camera_id);
                   if (!record.has_value()) {
                       http::not_found(res, "No detection data for this camera yet");
                       return;
                   }
                   http::json(res, 200, to_view(*record));
               });

    // 注意注册顺序无关紧要：httplib 用正则全量匹配，
    // `/api/v1/detections` 不会命中上面带捕获组的模式。
    server.Get("/api/v1/detections", [](const httplib::Request&, httplib::Response& res) {
        Json items = Json::array();
        for (const auto& record : services::detection_store().get_all()) {
            items.push_back(to_view(record));
        }
        http::json(res, 200, items);
    });
}

}  // namespace app::api
