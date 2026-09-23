//   /api/v1/dashboard/summary —— 首页汇总
//
// 对应 Python 版 backend/app/api/v1/dashboard.py。

#include <algorithm>
#include <cctype>
#include <string>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../log.hpp"
#include "../services/alarm_service.hpp"
#include "../services/camera_service.hpp"

namespace app::api {
namespace {

// 对应 Python 的 `str(camera.status).lower() == "online"`。
//
// 为什么不用 SQL 的 COUNT(*) WHERE status='online'：
//   1. 那段 Python 是在**已加载的记录集**上算的，用 SQL 会在
//      "加载上限"改变时出现语义漂移（现在没有上限，但这是个隐患）；
//   2. status 为 NULL 时 Python 的 str(None) 是 "None"（不等于 "online"），
//      我们在 C++ 侧读成空串 —— 空串也不等于 "online"，行为一致。
//   逐条比对是最保险的写法。
bool is_online(const std::string& status) {
    std::string lowered = status;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return lowered == "online";
}

}  // namespace

void register_dashboard_routes(httplib::Server& server, ApiContext& ctx) {
    server.Get("/api/v1/dashboard/summary",
               [&ctx](const httplib::Request&, httplib::Response& res) {
                   db::DbConn conn = ctx.db->acquire();
                   if (!conn.valid()) {
                       http::server_error(res, "数据库连接不可用");
                       return;
                   }

                   services::CameraService camera_service(conn);
                   services::AlarmService alarm_service(conn);
                   std::string error;

                   const auto cameras = camera_service.list(false, error);
                   if (!error.empty()) {
                       log::error("dashboard 读设备失败: " + error);
                       http::server_error(res, error);
                       return;
                   }
                   // limit=20 与 Python 一致
                   const auto alarms = alarm_service.list(20, error);
                   if (!error.empty()) {
                       log::error("dashboard 读告警失败: " + error);
                       http::server_error(res, error);
                       return;
                   }

                   std::size_t online_count = 0;
                   for (const auto& camera : cameras) {
                       if (is_online(camera.status)) ++online_count;
                   }

                   // alarm_types 只统计最近 20 条里各类型出现的次数，
                   // 不是全表统计。Python 就是这样写的。
                   // 用 ordered_json 直接累加，保证 key 的**首次出现顺序**
                   // 与 Python 的 dict 一致（std::map 会按字典序重排）。
                   http::Json alarm_types = http::Json::object();
                   for (const auto& alarm : alarms) {
                       const auto it = alarm_types.find(alarm.type);
                       if (it == alarm_types.end()) {
                           alarm_types[alarm.type] = 1;
                       } else {
                           *it = it->get<int>() + 1;
                       }
                   }

                   // recent_alarms 的字段顺序与 Python 里那个 dict 字面量一致：
                   // **id 在最前**，与 schemas.Alarm 的顺序（id 在最后）不同。
                   // 这是 Python 里两处手写 dict 的结果，迁移时如实复刻。
                   http::Json recent = http::Json::array();
                   for (const auto& alarm : alarms) {
                       http::Json item;
                       item["id"] = alarm.id;
                       item["camera_id"] = alarm.camera_id;
                       item["type"] = alarm.type;
                       item["message"] = alarm.message;
                       if (alarm.confidence.has_value()) {
                           item["confidence"] = *alarm.confidence;
                       } else {
                           item["confidence"] = nullptr;
                       }
                       if (alarm.timestamp.has_value()) {
                           item["timestamp"] = models::iso_without_zone(alarm.timestamp);
                       } else {
                           item["timestamp"] = nullptr;
                       }
                       recent.push_back(item);
                   }

                   http::Json out;
                   out["total_cameras"] = cameras.size();
                   out["online_cameras"] = online_count;
                   // ------------------------------------------------------------------
                   // ⚠️ 这里刻意复刻了 Python 版的一个**潜伏 bug**。
                   //
                   // dashboard.py 第 37 行写的是：
                   //     "total_alarms": <某个 ORM count 表达式> if False else len(alarms),
                   // 那个 `if False` 让条件表达式恒取 `len(alarms)` ——
                   // 也就是"最近 20 条的数量"，最多只能是 20，**不是全表告警总数**。
                   //
                   // 迁移原则是"原封不动"，所以这里照做；顺手"修好"会让
                   // 首页的"报警总数"在切换瞬间从 20 跳到 93，看起来像 C++ 版引入了回归。
                   // 已记录在 docs/backend-cpp-migration.md，需要修的话是独立的一次改动。
                   // ------------------------------------------------------------------
                   out["total_alarms"] = alarms.size();
                   out["recent_alarms"] = recent;
                   out["alarm_types"] = alarm_types;
                   http::json(res, 200, out);
               });

    log::debug("已注册 dashboard 路由（1 个）");
}

}  // namespace app::api
