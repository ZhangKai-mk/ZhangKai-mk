#pragma once
//   应用上下文与路由注册入口
//
// 对应 Python 版的 app/main.py（FastAPI app + include_router）。
// 这里不用"自动扫描注册"那套框架魔法：手写注册顺序一目了然，
// 而且路由冲突在编译期就能发现（同一个路径重复注册会被 cpp-httplib 覆盖，
// 所以下面每个 register_* 都注释了它负责的路径前缀）。

#include <httplib.h>

#include <string>

#include "config.hpp"
#include "db.hpp"
#include "services/alarm_queue_consumer.hpp"
#include "services/mqtt_publisher.hpp"

namespace app {

// 全应用共享的依赖。用裸指针而不是 shared_ptr：生命周期由 main 保证，
// 且必须在 server 启动前构造、server 停止后析构（否则请求线程可能用到已析构对象）。
struct ApiContext {
    Config config;
    db::DbPool* db = nullptr;
    mqtt::Publisher* mqtt = nullptr;
    services::AlarmQueueConsumer* consumer = nullptr;
};

namespace api {

// GET /health
// GET /api/v1/realtime/status
void register_health_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/devices  （列表 / 新增 / 查询 / 部分更新 / 删除）
void register_device_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/alarms、/api/v1/alarms/{id}、/api/v1/alarms/legacy
void register_alarm_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/cameras  （注意：Python 版这里是**硬编码列表**，不读数据库）
void register_camera_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/dashboard/summary
void register_dashboard_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/detections、/api/v1/detections/{camera_id}
// （数据在内存里，不落库；进程重启后为空是预期行为）
void register_detection_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/metrics  （同样只存最新一份快照）
void register_metrics_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/snapshots 及其 /{id}、/{id}/image
void register_snapshot_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/analysis、/api/v1/analysis/tasks、/api/v1/analysis/{camera_id}
// （内存缓存；任务清单那条路由**必须**先于 /{camera_id} 注册，见 .cpp 文件头）
void register_analysis_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/streams  （转发到 ZLMediaKit 的管理接口，密钥不出服务端）
void register_stream_routes(httplib::Server& server, ApiContext& ctx);

// /api/v1/annotations/*  （12 条：类别/方案/预标注/导入/帧 CRUD/图片/统计/导出）
void register_annotation_routes(httplib::Server& server, ApiContext& ctx);

}  // namespace api
}  // namespace app
