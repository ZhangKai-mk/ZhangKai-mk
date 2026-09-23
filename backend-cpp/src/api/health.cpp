#include "../app.hpp"
#include "../http_util.hpp"
#include "../log.hpp"

namespace app::api {

void register_health_routes(httplib::Server& server, ApiContext& ctx) {
    // -----------------------------------------------------------------------
    // GET /health
    // -----------------------------------------------------------------------
    // `app` 字段是给 run.sh 的就绪检查用的**可识别标识**。
    // 这不是多余的：本机同时跑着另一个项目，它也有 /health 且返回 200，
    // 会把只判断 HTTP 200 的就绪检查骗过去（历史坑，见 docs/端口配置说明.md）。
    // 所以标识必须能被 grep 到，且要和 Python 版一样含有 "industrial"。
    //
    // 额外加了 `impl` 字段标明是 C++ 实现 —— 迁移期间两个后端并存于
    // 18000/18001，排查时能立刻区分连的是哪一个。
    server.Get("/health", [&ctx](const httplib::Request&, httplib::Response& res) {
        http::json(res, 200,
                   nlohmann::json{
                       {"status", "ok"},
                       {"service", "backend"},
                       {"app", "industrial-monitoring"},
                       {"impl", "cpp"},
                       {"version", ctx.config.app_version},
                   });
    });

    // -----------------------------------------------------------------------
    // GET /api/v1/realtime/status
    // -----------------------------------------------------------------------
    // Python 版这个接口暴露 MQTT 与 Redis 消费者的真实状态，用于部署验收：
    // 这两个外部依赖都是"不可用则静默降级"的设计，光看日志很难区分
    // "没告警" 和 "告警发了但通道坏了"。
    //
    // ⚠️ 这里**绝不能返回假数据**。阶段 2 时 MQTT 尚未接入，
    // 所以 mqtt.implemented=false、connected=false 都是真话；
    // 返回一个"看着正常"的状态会让这个自检接口失去全部意义 ——
    // 一个会撒谎的自检接口比没有自检接口更糟。
    server.Get("/api/v1/realtime/status",
               [&ctx](const httplib::Request&, httplib::Response& res) {
                   const mqtt::Status mqtt_status = ctx.mqtt->status();

                   http::Json mqtt_json;
                   mqtt_json["enabled"] = mqtt_status.enabled;
                   mqtt_json["ready"] = mqtt_status.ready;
                   mqtt_json["connected"] = mqtt_status.connected;
                   mqtt_json["auth_failed"] = mqtt_status.auth_failed;
                   mqtt_json["host"] = mqtt_status.host;
                   mqtt_json["topic"] = mqtt_status.topic;
                   mqtt_json["qos"] = mqtt_status.qos;
                   mqtt_json["retain"] = mqtt_status.retain;
                   mqtt_json["published"] = mqtt_status.published;
                   mqtt_json["failed"] = mqtt_status.failed;
                   mqtt_json["error"] = mqtt_status.error;

                   const services::QueueStatus queue_status = ctx.consumer->status();
                   http::Json queue_json;
                   queue_json["enabled"] = queue_status.enabled;
                   queue_json["connected"] = queue_status.connected;
                   queue_json["queue"] = queue_status.queue;
                   queue_json["processing"] = queue_status.processing;
                   queue_json["poll_seconds"] = queue_status.poll_seconds;
                   queue_json["requeued_on_start"] = queue_status.requeued_on_start;
                   queue_json["restored"] = queue_status.restored;
                   queue_json["deduplicated"] = queue_status.deduplicated;
                   queue_json["discarded"] = queue_status.discarded;
                   queue_json["last_error"] = queue_status.last_error;

                   http::Json out;
                   out["mqtt"] = mqtt_json;
                   out["alarm_queue"] = queue_json;
                   // healthy 的判据与 Python 版一致：只看 MQTT 是否连上。
                   // 补录队列不在判据里 —— 它是兜底能力，未启用不算不健康。
                   out["healthy"] = mqtt_status.connected;
                   http::json(res, 200, out);
               });

    log::debug("已注册 health 路由: GET /health, GET /api/v1/realtime/status");
}

}  // namespace app::api
