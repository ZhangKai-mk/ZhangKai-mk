//   /api/v1/alarms —— 告警读写
//
// 对应 Python 版 backend/app/api/v1/alarms.py（含 main.py 里的 legacy 回声接口）。

#include <string>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../log.hpp"
#include "../services/alarm_service.hpp"

namespace app::api {

void register_alarm_routes(httplib::Server& server, ApiContext& ctx) {
    // -----------------------------------------------------------------------
    // GET /api/v1/alarms             ← list_alarms()
    // -----------------------------------------------------------------------
    server.Get("/api/v1/alarms", [&ctx](const httplib::Request&, httplib::Response& res) {
        db::DbConn conn = ctx.db->acquire();
        if (!conn.valid()) {
            http::server_error(res, "数据库连接不可用");
            return;
        }
        services::AlarmService service(conn);
        std::string error;
        // limit 固定 100，与 Python 的 list_alarms() 默认值一致
        const auto rows = service.list(100, error);
        if (!error.empty()) {
            log::error("查询告警列表失败: " + error);
            http::server_error(res, error);
            return;
        }
        http::Json out = http::Json::array();
        for (const auto& row : rows) out.push_back(models::alarm_to_json(row));
        http::json(res, 200, out);
    });

    // -----------------------------------------------------------------------
    // POST /api/v1/alarms            ← create_alarm()
    // -----------------------------------------------------------------------
    server.Post("/api/v1/alarms", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const auto body = http::parse_json_body(req, res);
        if (!body.has_value()) return;

        std::string reason;
        const auto camera_id = http::require_string(*body, "camera_id", reason);
        if (!camera_id.has_value()) {
            http::unprocessable(res, reason);
            return;
        }
        // 注意字段名是 "type" 而不是 "alarm_type"：
        // AI 服务的 _normalize_alarm 会保证有这个键，写错会静默变成 unknown。
        const auto type = http::require_string(*body, "type", reason);
        if (!type.has_value()) {
            http::unprocessable(res, reason);
            return;
        }
        const std::string message = http::optional_string(*body, "message", "");

        // AlarmCreate.confidence 有 ge=0.0, le=1.0 约束 → 越界是 422
        std::optional<double> confidence;
        {
            std::string range_reason;
            confidence = http::optional_double_in_range(*body, "confidence", 0.0, 1.0,
                                                        range_reason);
            if (!range_reason.empty()) {
                http::unprocessable(res, range_reason);
                return;
            }
        }

        // timestamp 是可选的 ISO 字符串。这里只取原样字符串，
        // 真正的时区换算放在 service 层 —— 因为 Redis 补录路径也要走同一套换算，
        // 放在 handler 里会导致两条路径各写一份。
        std::optional<std::string> timestamp;
        {
            const auto it = body->find("timestamp");
            if (it != body->end() && it->is_string()) {
                timestamp = it->get<std::string>();
            }
        }

        db::DbConn conn = ctx.db->acquire();
        if (!conn.valid()) {
            http::server_error(res, "数据库连接不可用");
            return;
        }
        services::AlarmService service(conn);
        std::string error;
        const auto created =
            service.create(*camera_id, *type, message, confidence, timestamp, error);
        if (!created.has_value()) {
            log::error("写入告警失败: " + error);
            http::server_error(res, error);
            return;
        }

        // -------------------------------------------------------------------
        // ⚠️ 必须在 INSERT 成功**之后**才发布 MQTT。
        // 顺序反了就会出现"前端已经弹出告警、点进详情页却 404"的时间窗。
        //
        // 而且这里**故意不写 try/catch**：publish_alarm 的契约就是永不抛异常。
        // 一旦这里能抛异常，就会变成
        //   MQTT 挂了 → 告警接口 500 → AI 服务改用 Redis 补录 → 同一条告警记两次。
        // 那个耦合必须在接口层切断，给它留一个 catch 就是留了藏身处。
        //
        // 返回码也不受发布结果影响：MQTT 是"实时提醒"，MySQL 才是"记录"。
        // -------------------------------------------------------------------
        mqtt::AlarmSnapshot snapshot;
        snapshot.id = created->id;
        snapshot.camera_id = created->camera_id;
        snapshot.type = created->type;
        snapshot.message = created->message;
        snapshot.confidence = created->confidence.value_or(0.0);
        snapshot.timestamp = created->timestamp.value_or("");
        ctx.mqtt->publish_alarm(snapshot);

        http::json(res, 201, models::alarm_to_json(*created));
    });

    // -----------------------------------------------------------------------
    // GET /api/v1/alarms/{alarm_id}  ← get_alarm()
    // -----------------------------------------------------------------------
    // ⚠️ 路由正则是 ([^/]+) 而不是 (\d+)。
    // 用 \d+ 时，/api/v1/alarms/abc 会**匹配不到任何路由** → 落到兵底 404；
    // 而 FastAPI 是先匹配路由、再做 int 转换，失败返回 **422**。
    // 两者状态码不同，客户端的错误处理会走错分支。
    // 所以这里先匹配任意段，再在 handler 里用 path_int 显式转换并返回 422。
    server.Get(R"(/api/v1/alarms/([^/]+))",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   const auto alarm_id = http::path_int(req, 1, "alarm_id", res);
                   if (!alarm_id.has_value()) return;

                   db::DbConn conn = ctx.db->acquire();
                   if (!conn.valid()) {
                       http::server_error(res, "数据库连接不可用");
                       return;
                   }
                   services::AlarmService service(conn);
                   std::string error;
                   const auto row = service.get(*alarm_id, error);
                   if (!error.empty()) {
                       log::error("查询告警失败: " + error);
                       http::server_error(res, error);
                       return;
                   }
                   if (!row.has_value()) {
                       http::not_found(res, "Alarm not found");
                       return;
                   }
                   http::json(res, 200, models::alarm_to_json(*row));
               });

    // -----------------------------------------------------------------------
    // POST /api/v1/alarms/legacy     ← main.py 的 create_alarm_legacy()
    // -----------------------------------------------------------------------
    // 这是个**回声接口**：校验后把请求体原样返回，不写库。
    // 存在意义是兼容早期调用方。这里如实复刻 Python 的行为，
    // 包括 `exclude_none=True` 造成的"null 字段被丢掉"。
    server.Post("/api/v1/alarms/legacy",
                [](const httplib::Request& req, httplib::Response& res) {
                    const auto body = http::parse_json_body(req, res);
                    if (!body.has_value()) return;

                    std::string reason;
                    const auto camera_id = http::require_string(*body, "camera_id", reason);
                    if (!camera_id.has_value()) {
                        http::unprocessable(res, reason);
                        return;
                    }
                    const auto type = http::require_string(*body, "type", reason);
                    if (!type.has_value()) {
                        http::unprocessable(res, reason);
                        return;
                    }

                    // 只回显 AlarmPayload 里声明过的 5 个字段，
                    // 且**丢掉值为 null 的**（对应 model_dump(exclude_none=True)）。
                    // 多回显一个未声明字段就会让调用方开始依赖它。
                    http::Json data;
                    data["camera_id"] = *camera_id;
                    data["type"] = *type;
                    data["message"] = http::optional_string(*body, "message", "");
                    {
                        const auto it = body->find("confidence");
                        if (it != body->end() && it->is_number()) {
                            data["confidence"] = it->get<double>();
                        }
                    }
                    {
                        const auto it = body->find("timestamp");
                        if (it != body->end() && it->is_string()) {
                            data["timestamp"] = it->get<std::string>();
                        }
                    }

                    http::Json out;
                    out["ok"] = true;
                    out["data"] = data;
                    http::json(res, 200, out);
                });

    log::debug("已注册 alarms 路由（4 个）");
}

}  // namespace app::api
