//   /api/v1/cameras
//
// ============================================================================
// ⚠️ 这个接口在 Python 版里**返回硬编码列表，完全不读数据库**
// ============================================================================
// backend/app/api/v1/cameras.py 里就是一个模块级的 CAMERA_LIST 常量，
// 只有 3 条，而且字段名是 "id" 而不是数据库的 "camera_id"。
//
// 迁移时很容易"顺手改成读数据库" —— 那是个错误的改动：
//   - 库里现在有 5 台（cam_01~cam_05），硬编码只有 3 台 → 返回条数会变；
//   - 字段名从 "id" 变 "camera_id" → 依赖这个接口的前端会拿到 undefined。
// 所以这里**逐字复刻**，包括这个看起来不对劲的地方。
// 是否要改成读库、以及那个字段名要不要统一，属于独立的产品决策，
// 不在"原封不动迁移"的范围内。
//
// 需要留意的是：/api/v1/devices 返回的才是真实数据库内容，
// 两个接口的数据源不一致是 Python 版既有的事实。

#include "../app.hpp"
#include "../http_util.hpp"
#include "../log.hpp"

namespace app::api {

void register_camera_routes(httplib::Server& server, ApiContext&) {
    server.Get("/api/v1/cameras", [](const httplib::Request&, httplib::Response& res) {
        http::Json out = http::Json::array();
        // 条数与顺序与 Python 的 CAMERA_LIST 完全一致
        for (const auto& item :
             {std::pair<const char*, const char*>("cam_01", "监控点1"),
              std::pair<const char*, const char*>("cam_02", "监控点2"),
              std::pair<const char*, const char*>("cam_03", "监控点3")}) {
            http::Json entry;
            entry["id"] = item.first;
            entry["name"] = item.second;
            // location 与 Python 一致地写死。注意这三条与数据库里的
            // cameras.location 并不相同 —— 这是既有事实，不是笔误。
            entry["location"] = (std::string(item.first) == "cam_01")
                                    ? "车间北门"
                                    : (std::string(item.first) == "cam_02" ? "装配线A"
                                                                           : "仓储区");
            out.push_back(entry);
        }
        http::json(res, 200, out);
    });

    log::debug("已注册 cameras 路由（1 个，硬编码列表）");
}

}  // namespace app::api
