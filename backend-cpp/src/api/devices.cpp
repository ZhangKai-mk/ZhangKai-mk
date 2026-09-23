//   /api/v1/devices —— 摄像头设备 CRUD
//
// 逐行对应 Python 版 backend/app/api/v1/devices.py。
// 每条路由上方都标了 Python 的对应函数名，便于逐项核对验收。

#include <algorithm>
#include <cctype>
#include <string>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../log.hpp"
#include "../services/camera_service.hpp"

namespace app::api {
namespace {

// GET /devices?online_only=true 的解析。
//
// 为什么要写得这么宽容：FastAPI 的 bool 解析接受 true/True/1/yes/on 等多种写法，
// 而前端的查询字符串是字符串拼接出来的，写错大小写很常见。
// 这里对齐 FastAPI 的接受范围，无法识别时才报 422。
bool parse_query_bool(const std::string& raw, bool& out) {
    if (raw.empty()) {
        out = false;
        return true;
    }
    std::string value = raw;
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (value == "true" || value == "1" || value == "yes" || value == "on" ||
        value == "t" || value == "y") {
        out = true;
        return true;
    }
    if (value == "false" || value == "0" || value == "no" || value == "off" ||
        value == "f" || value == "n") {
        out = false;
        return true;
    }
    return false;
}

}  // namespace

void register_device_routes(httplib::Server& server, ApiContext& ctx) {
    // -----------------------------------------------------------------------
    // GET /api/v1/devices            ← list_devices()
    // -----------------------------------------------------------------------
    server.Get("/api/v1/devices", [&ctx](const httplib::Request& req, httplib::Response& res) {
        bool online_only = false;
        if (!parse_query_bool(req.get_param_value("online_only"), online_only)) {
            http::unprocessable(res, "查询参数 online_only 不是合法布尔值: " +
                                         req.get_param_value("online_only"));
            return;
        }

        db::DbConn conn = ctx.db->acquire();
        if (!conn.valid()) {
            http::server_error(res, "数据库连接不可用");
            return;
        }
        services::CameraService service(conn);
        std::string error;
        const auto rows = service.list(online_only, error);
        if (!error.empty()) {
            log::error("查询设备列表失败: " + error);
            http::server_error(res, error);
            return;
        }
        // 响应是**数组**（List[Camera]），不是 {"items": [...]}
        http::Json out = http::Json::array();
        for (const auto& row : rows) out.push_back(models::camera_to_json(row));
        http::json(res, 200, out);
    });

    // -----------------------------------------------------------------------
    // POST /api/v1/devices           ← create_device()
    // -----------------------------------------------------------------------
    server.Post("/api/v1/devices", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const auto body = http::parse_json_body(req, res);
        if (!body.has_value()) return;

        // CameraCreate 的 camera_id / name 是必填且 min_length=1。
        // Pydantic 的 min_length 违反在 FastAPI 里返回 **422**（不是 400），
        // 这里保持同一个状态码，避免前端的错误分支走错。
        std::string reason;
        const auto camera_id = http::require_string(*body, "camera_id", reason);
        if (!camera_id.has_value()) {
            http::unprocessable(res, reason);
            return;
        }
        if (camera_id->empty()) {
            http::unprocessable(res, "字段 camera_id 不能为空");
            return;
        }
        const auto name = http::require_string(*body, "name", reason);
        if (!name.has_value()) {
            http::unprocessable(res, reason);
            return;
        }
        if (name->empty()) {
            http::unprocessable(res, "字段 name 不能为空");
            return;
        }
        // 其余字段有默认值：location="" ip="" status="online"
        const std::string location = http::optional_string(*body, "location", "");
        const std::string ip = http::optional_string(*body, "ip", "");
        const std::string status = http::optional_string(*body, "status", "online");

        db::DbConn conn = ctx.db->acquire();
        if (!conn.valid()) {
            http::server_error(res, "数据库连接不可用");
            return;
        }
        services::CameraService service(conn);
        std::string error;

        // 先查重再插入。**不能**依赖 UNIQUE 约束报错来兜底：
        // 那样返回的是 500（数据库异常），而 Python 版明确返回 **400**，
        // 前端据此显示"设备已存在"。状态码不一样，用户体验就完全不一样。
        if (service.get(*camera_id, error).has_value()) {
            http::error(res, 400, "Camera already exists");
            return;
        }
        if (!error.empty()) {
            log::error("查重时数据库出错: " + error);
            http::server_error(res, error);
            return;
        }

        const auto created =
            service.create(*camera_id, *name, location, ip, status, error);
        if (!created.has_value()) {
            log::error("创建设备失败: " + error);
            http::server_error(res, error);
            return;
        }
        http::json(res, 201, models::camera_to_json(*created));
    });

    // -----------------------------------------------------------------------
    // GET /api/v1/devices/{camera_id}   ← get_device()
    // -----------------------------------------------------------------------
    server.Get(R"(/api/v1/devices/([^/]+))",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   if (req.matches.size() < 2) {
                       http::not_found(res, "Device not found");
                       return;
                   }
                   const std::string camera_id = req.matches[1].str();

                   db::DbConn conn = ctx.db->acquire();
                   if (!conn.valid()) {
                       http::server_error(res, "数据库连接不可用");
                       return;
                   }
                   services::CameraService service(conn);
                   std::string error;
                   const auto row = service.get(camera_id, error);
                   if (!error.empty()) {
                       log::error("查询设备失败: " + error);
                       http::server_error(res, error);
                       return;
                   }
                   if (!row.has_value()) {
                       http::not_found(res, "Device not found");
                       return;
                   }
                   http::json(res, 200, models::camera_to_json(*row));
               });

    // -----------------------------------------------------------------------
    // PATCH /api/v1/devices/{camera_id} ← update_device()
    // -----------------------------------------------------------------------
    server.Patch(R"(/api/v1/devices/([^/]+))",
                 [&ctx](const httplib::Request& req, httplib::Response& res) {
                     if (req.matches.size() < 2) {
                         http::not_found(res, "Device not found");
                         return;
                     }
                     const std::string camera_id = req.matches[1].str();

                     const auto body = http::parse_json_body(req, res);
                     if (!body.has_value()) return;

                     // 关键：用 find() 判断字段"是否出现在请求体里"，
                     // 而不是用 optional_string 的默认值。
                     // Python 的 model_dump(exclude_unset=True) 正是这个语义：
                     // 不传的字段不参与更新，传了 null 的字段也不更新
                     // （因为 service 里 `if value is not None`）。
                     services::CameraPatch patch;
                     auto take = [&](const char* key, std::optional<std::string>& slot) {
                         const auto it = body->find(key);
                         if (it == body->end() || it->is_null() || !it->is_string()) return;
                         slot = it->get<std::string>();
                     };
                     take("name", patch.name);
                     take("location", patch.location);
                     take("ip", patch.ip);
                     take("status", patch.status);

                     db::DbConn conn = ctx.db->acquire();
                     if (!conn.valid()) {
                         http::server_error(res, "数据库连接不可用");
                         return;
                     }
                     services::CameraService service(conn);
                     std::string error;
                     const auto updated = service.update(camera_id, patch, error);
                     if (!error.empty()) {
                         log::error("更新设备失败: " + error);
                         http::server_error(res, error);
                         return;
                     }
                     if (!updated.has_value()) {
                         http::not_found(res, "Device not found");
                         return;
                     }
                     http::json(res, 200, models::camera_to_json(*updated));
                 });

    // -----------------------------------------------------------------------
    // DELETE /api/v1/devices/{camera_id} ← delete_device()
    // -----------------------------------------------------------------------
    server.Delete(R"(/api/v1/devices/([^/]+))",
                  [&ctx](const httplib::Request& req, httplib::Response& res) {
                      if (req.matches.size() < 2) {
                          http::not_found(res, "Device not found");
                          return;
                      }
                      const std::string camera_id = req.matches[1].str();

                      db::DbConn conn = ctx.db->acquire();
                      if (!conn.valid()) {
                          http::server_error(res, "数据库连接不可用");
                          return;
                      }
                      services::CameraService service(conn);
                      std::string error;
                      if (!service.remove(camera_id, error)) {
                          if (!error.empty()) {
                              log::error("删除设备失败: " + error);
                              http::server_error(res, error);
                              return;
                          }
                          http::not_found(res, "Device not found");
                          return;
                      }
                      // 注意返回体：{"ok": true, "camera_id": "..."}，没有 data 包装
                      http::Json out;
                      out["ok"] = true;
                      out["camera_id"] = camera_id;
                      http::json(res, 200, out);
                  });

    log::debug("已注册 devices 路由（5 个）");
}

}  // namespace app::api
