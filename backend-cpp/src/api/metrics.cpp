//   运行指标 API（对应 Python 版 app/api/v1/metrics.py）
//
//     POST /api/v1/metrics   AI 服务定期写入快照（约每 5 秒一次）
//     GET  /api/v1/metrics   前端 / 运维查询最新快照
//
// ============================================================================
// 这个接口的设计基调是"透传"，不是"建模"
// ============================================================================
// 指标结构又深又会变（每路摄像头下面的推理分段耗时、推流耗时……），
// Python 版的处理方式是 `model_config = {"extra": "allow"}`：
// 只显式声明 4 个稳定字段，其余全盘接收。
// 这样 AI 服务加新指标不需要动后端。
//
// C++ 版必须完全照搬这个基调。**不能**因为"C++ 类型更强"就顺手加白名单 ——
// 那等于把 AI 服务的演进能力锁死了，而且是静默锁死（字段凭空消失）。
//
// ⚠️ 字段顺序（实测 + 读 pydantic 源码确认）：
//     model_dump() 先输出 4 个声明字段（按声明顺序），再输出扩展字段（按输入顺序）。
//     正因如此，AI 服务即使按自己的顺序传 JSON，后端存下来的也是
//     uptime_seconds, cameras, weights, device, <扩展字段...>
//     GET 时再在末尾追加 age_seconds。
//     —— 顺序只为迁移验收时逐字段 diff 好读；消费方（run_experiment.py、
//     MultiModelView.vue）都是按 key 取值，不依赖顺序。

#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../services/metrics_store.hpp"

namespace app::api {
namespace {

using http::Json;

// 显式声明的字段（pydantic 里 uptime_seconds / cameras / weights / device）
const char* const kDeclared[] = {"uptime_seconds", "cameras", "weights", "device"};

bool is_declared(const std::string& key) {
    for (const char* name : kDeclared) {
        if (key == name) return true;
    }
    return false;
}

// 归一化 MetricsSnapshot：声明字段按声明顺序在前，扩展字段按输入顺序在后
bool normalize_metrics(const Json& raw, Json& out, httplib::Response& res) {
    std::vector<http::ValidationItem> errors;

    if (!raw.is_object()) {
        http::validation_error(res, "model_attributes_type", "",
                               "Input should be a valid dictionary or object to extract fields from",
                               raw);
        return false;
    }

    // uptime_seconds: float = 0.0
    // 虽然"缺失"和"显式 null"都看着像"没上报"，但 pydantic 只把缺失当默认值，
    // `null` 会被判 422（实测确认）。这层区分由 http::double_field 统一处理。
    const double uptime = http::double_field(raw, "uptime_seconds", 0.0, errors);

    // cameras: Dict[str, Any] = {}
    Json cameras;
    http::object_field(raw, "cameras", cameras, errors);

    // weights / device: Optional[str] = None
    Json weights;
    Json device;
    http::optional_string_field(raw, "weights", weights, errors);
    http::optional_string_field(raw, "device", device, errors);

    if (!errors.empty()) {
        http::validation_error(res, errors);
        return false;
    }

    Json snapshot = Json::object();
    snapshot["uptime_seconds"] = uptime;
    snapshot["cameras"] = std::move(cameras);
    snapshot["weights"] = std::move(weights);
    snapshot["device"] = std::move(device);

    // 扩展字段：原样搬运，顺序就是输入里的出现顺序（ordered_json 保证）
    for (auto it = raw.begin(); it != raw.end(); ++it) {
        if (is_declared(it.key())) continue;
        snapshot[it.key()] = it.value();
    }

    out = std::move(snapshot);
    return true;
}

}  // namespace

void register_metrics_routes(httplib::Server& server, ApiContext& ctx) {
    (void)ctx;  // 指标在内存，不碰数据库

    server.Post("/api/v1/metrics", [](const httplib::Request& req,
                                      httplib::Response& res) {
        const auto body = http::parse_json_body(req, res);
        if (!body.has_value()) return;

        Json snapshot;
        if (!normalize_metrics(*body, snapshot, res)) return;

        const auto camera_count =
            (snapshot.contains("cameras") && snapshot["cameras"].is_object())
                ? snapshot["cameras"].size()
                : 0u;
        services::metrics_store().update(std::move(snapshot));

        Json response = Json::object();
        response["ok"] = true;
        response["cameras"] = camera_count;
        http::json(res, 200, response);
    });

    server.Get("/api/v1/metrics", [](const httplib::Request&, httplib::Response& res) {
        const auto record = services::metrics_store().get();
        if (!record.has_value()) {
            http::not_found(res, "No metrics reported yet");
            return;
        }
        // 直接返回（没有 response_model 包装），所以顺序就是 store 里的顺序：
        // 4 个声明字段 → 扩展字段 → age_seconds
        http::json(res, 200, *record);
    });
}

}  // namespace app::api
