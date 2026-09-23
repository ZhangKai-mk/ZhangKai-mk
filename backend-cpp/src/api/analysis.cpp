//   多模型分析结果 API（对应 Python 版 app/api/v1/analysis.py）
//
//     POST /api/v1/analysis/{camera_id}   AI 服务写入最新一批多模型结果（约 5 秒一次）
//     GET  /api/v1/analysis/tasks         任务清单（含可用性与不可用原因）
//     GET  /api/v1/analysis/{camera_id}   前端轮询单路结果
//     GET  /api/v1/analysis               前端轮询全部摄像头
//
// ============================================================================
// ⚠️ 路由注册顺序在这里是**语义问题**，不是风格问题
// ============================================================================
// Python 版在文件头专门写了一段警告：`/analysis/tasks` **必须**声明在
// `/analysis/{camera_id}` 之前，否则 "tasks" 会被当成一个 camera_id 去匹配，
// 任务清单接口永远返回 404。
//
// C++ 侧 cpp-httplib 的行为一致：路由按注册顺序线性匹配，第一个命中的生效。
// 而 `GET /api/v1/analysis/([^/]+)` 这条正则**完全能够**匹配
// `/api/v1/analysis/tasks`，所以顺序错了就是静默 404（不是 405，也不是报错）。
// → 注册顺序与注释都保留在代码里，见下面的 /tasks。
//
// 另一个容易搞混的点：`GET /api/v1/analysis`（无尾段）与
// `GET /api/v1/analysis/{camera_id}` 是两条不同的路由，前者不会被后者吞掉，
// 因为正则要求必须有一个非空路径段。

#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../services/analysis_store.hpp"

namespace app::api {
namespace {

using http::Json;

// 校验并归一化 AnalysisFrame（写契约，extra="allow"）。
//
// 与 MetricsSnapshot 同一套思路：只声明**共同的骨架**，各任务的具体字段透传。
// 理由（照抄 schema 的说明）：五个任务各自结构不同，而且以后还会加任务；
// 若在这里把每个字段都声明一遍，AI 侧每加一个任务就要改一次后端，
// 某个任务多带一个调试字段还会被 422 拒掉，现场只看到"上报失败"。
bool normalize_analysis(const Json& raw, Json& out, httplib::Response& res) {
    std::vector<http::ValidationItem> errors;

    if (!raw.is_object()) {
        http::validation_error(res, "model_attributes_type", "",
                               "Input should be a valid dictionary or object to extract fields from",
                               raw);
        return false;
    }

    // frame_ts: Optional[float] = None —— null 合法
    const auto frame_ts =
        http::optional_double_field(raw, "frame_ts", Json::array({"body", "frame_ts"}), errors);

    // tasks: Dict[str, Any] = {} —— 缺失用 {}，显式 null 报 dict_type
    Json tasks;
    http::object_field(raw, "tasks", tasks, errors);

    // task_ts: Dict[str, float] = {}
    // 值必须真的是数字：这是声明了具体类型的 Dict，不像 tasks 那样是 Any。
    // 前端靠 task_ts 算"每个任务落后多少秒"，值变成字符串就会静默失效。
    Json task_ts;
    http::object_field(raw, "task_ts", task_ts, errors);
    if (task_ts.is_object()) {
        Json checked = Json::object();
        for (auto it = task_ts.begin(); it != task_ts.end(); ++it) {
            const Json loc = Json::array({"body", "task_ts", it.key()});
            double value = 0.0;
            if (http::coerce_double(it.value(), loc, value, errors)) {
                checked[it.key()] = value;
            }
        }
        task_ts = std::move(checked);
    }

    // task_meta: List[Dict[str, Any]] = []
    Json task_meta;
    http::array_field(raw, "task_meta", task_meta, errors);

    if (!errors.empty()) {
        http::validation_error(res, errors);
        return false;
    }

    Json frame = Json::object();
    frame["frame_ts"] = std::move(frame_ts);
    frame["tasks"] = std::move(tasks);
    frame["task_ts"] = std::move(task_ts);
    frame["task_meta"] = std::move(task_meta);

    // extra="allow"：AI 侧多带的字段原样搬运（顺序即输入顺序）
    for (auto it = raw.begin(); it != raw.end(); ++it) {
        const std::string& key = it.key();
        if (key == "frame_ts" || key == "tasks" || key == "task_ts" ||
            key == "task_meta") {
            continue;
        }
        frame[key] = it.value();
    }

    out = std::move(frame);
    return true;
}

}  // namespace

void register_analysis_routes(httplib::Server& server, ApiContext& ctx) {
    (void)ctx;  // 分析结果在内存，不碰数据库

    server.Post(R"(/api/v1/analysis/([^/]+))",
                [](const httplib::Request& req, httplib::Response& res) {
                    const std::string camera_id = req.matches[1];

                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    Json frame;
                    if (!normalize_analysis(*body, frame, res)) return;

                    // Python：len(payload.tasks or {}) —— tasks 为 None 时按 0 计
                    const auto task_count =
                        (frame.contains("tasks") && frame["tasks"].is_object())
                            ? frame["tasks"].size()
                            : 0u;
                    services::analysis_store().update(camera_id, std::move(frame));

                    Json response = Json::object();
                    response["ok"] = true;
                    response["camera_id"] = camera_id;
                    response["tasks"] = task_count;
                    http::json(res, 200, response);
                });

    // -----------------------------------------------------------------------
    // ⚠️ 这一条**必须**在 /api/v1/analysis/{camera_id} 之前注册。
    //    见文件头说明：顺序错了会静默 404，而且看起来像是"任务清单功能没实现"。
    // -----------------------------------------------------------------------
    server.Get("/api/v1/analysis/tasks", [](const httplib::Request&,
                                            httplib::Response& res) {
        const auto catalog = services::analysis_store().task_catalog();

        // 下面两个数组是给前端做"快速判断"用的：
        //   enabled   = 已上报且未被显式关掉的任务（AI 侧真的在跑）
        //   available = 模型/依赖齐备、能出结果的任务
        // 两者的差别是有意保留的：一个任务可以"启用了但不可用"
        // （例如配好了 face 但模型文件缺失），这时前端要显示"已启用但不可用"。
        Json enabled = Json::array();
        Json available = Json::array();
        for (const auto& item : catalog) {
            const bool is_reported = item.value("reported", false);
            // Python: item.get("enabled", True) —— 缺省视为 True
            const bool is_enabled = item.contains("enabled") && item["enabled"].is_boolean()
                                        ? item["enabled"].get<bool>()
                                        : true;
            if (is_enabled && is_reported) enabled.push_back(item.value("name", ""));
            // Python: item.get("available") —— 缺省是 None，为假
            if (item.contains("available") && item["available"].is_boolean() &&
                item["available"].get<bool>()) {
                available.push_back(item.value("name", ""));
            }
        }

        Json response = Json::object();
        response["items"] = catalog;
        response["enabled"] = std::move(enabled);
        response["available"] = std::move(available);
        http::json(res, 200, response);
    });

    server.Get(R"(/api/v1/analysis/([^/]+))",
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string camera_id = req.matches[1];
                   const auto record = services::analysis_store().get(camera_id);
                   if (!record.has_value()) {
                       http::not_found(res, "No analysis data for this camera yet");
                       return;
                   }
                   http::json(res, 200, *record);
               });

    server.Get("/api/v1/analysis", [](const httplib::Request&, httplib::Response& res) {
        Json items = Json::array();
        for (const auto& record : services::analysis_store().get_all()) {
            items.push_back(record);
        }
        http::json(res, 200, items);
    });
}

}  // namespace app::api
