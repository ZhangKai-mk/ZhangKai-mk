#pragma once
//   Redis 告警补录队列消费者
//
// 对应 Python 版 backend/app/services/alarm_queue_consumer.py。
//
// ============================================================================
// 为什么需要这个模块（不写它的话 Redis 就是个只进不出的桶）
// ============================================================================
// ai-service/alarm_reporter.py 的上报顺序是：
//
//       POST /api/v1/alarms  ──成功──▶ 结束
//                │失败
//                ▼
//       RPUSH <queue>          ──成功──▶ 结束
//                │失败
//                ▼
//            打 stdout
//
// 也就是说 Redis 是"后端不可用时的兜底队列"。本模块就是那个消费者：
// 后端恢复后把队列里的告警补录进 MySQL，并补发一次 MQTT
// （否则值班员只会看到"一条实时提醒都没弹过"）。
//
// ============================================================================
// 可靠性设计：为什么用两个 list 而不是 BLPOP
// ============================================================================
// BLPOP 是**取出即删除**。如果取出后进程崩溃 / 数据库写入失败，
// 这条告警就凭空消失了 —— 而补录队列存在的唯一意义就是"不丢告警"。
//
// 所以这里用"搬运 + 确认"两阶段：
//
//   1. LMOVE  queue  processing  LEFT RIGHT   ← 原子地把消息挪到"处理中"列表
//   2. 写 MySQL + 发 MQTT
//   3. LREM  processing  1  <原始报文>        ← 成功后才真正删除
//
// 任一步失败，消息都还留在 processing 里，下轮重试。
// 启动时先把 processing 里的残留搬回 queue（见 requeue_orphans），
// 所以"进程被 kill -9"也不会丢。
//
// 代价是**至少一次**投递：同一条可能被处理两次 → 用
// AlarmService::find_recent_duplicate() 去重。
//
// ============================================================================
// 与 Python 版的实现差异：线程模型
// ============================================================================
// Python 版是 asyncio 后台任务（跑在事件循环里），所以它必须把同步的
// SQLAlchemy 调用用 asyncio.to_thread 丢到线程池，否则会阻塞所有 HTTP 接口。
//
// C++ 这边没有事件循环：消费者是一个**独立线程**（std::thread），
// 阻塞读写 Redis/MySQL 都不影响 HTTP 线程池。所以代码反而更直白 ——
// 但要注意共享状态（计数器、连接指针）必须加锁。

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "config.hpp"
#include "db.hpp"
#include "http_util.hpp"
#include "services/mqtt_publisher.hpp"

// hiredis 的上下文类型。前置声明即可，不必把 hiredis.h 扩散到所有包含方
struct redisContext;

namespace app::services {

struct QueueStatus {
    bool enabled = false;
    bool connected = false;
    std::string queue;
    std::string processing;
    double poll_seconds = 2.0;
    std::uint64_t requeued_on_start = 0;
    std::uint64_t restored = 0;
    std::uint64_t deduplicated = 0;
    std::uint64_t discarded = 0;
    std::string last_error;
};

class AlarmQueueConsumer {
public:
    AlarmQueueConsumer(const Config& cfg, db::DbPool& pool, mqtt::Publisher& mqtt);
    ~AlarmQueueConsumer();
    AlarmQueueConsumer(const AlarmQueueConsumer&) = delete;
    AlarmQueueConsumer& operator=(const AlarmQueueConsumer&) = delete;

    // 启动后台线程。未配置 REDIS_URL 时直接返回（不启线程）。
    // Redis 当时不可用**不会**阻止启动 —— 补录是兜底能力，
    // 不该反过来成为服务启动的前置条件。
    void start();
    void stop();

    QueueStatus status() const;

    // 供测试调用：处理一条原始报文（不做 Redis 交互）。
    // 返回 true 表示"处理完成，可以从 processing 里删除"。
    bool handle_raw_for_test(const std::string& raw);

private:
    void run();
    bool ensure_connected();
    void drop_connection();
    int requeue_orphans();
    int drain_once(bool& connection_ok);
    bool handle_raw(const std::string& raw);
    bool persist(const http::Json& payload);

    void note_error(const std::string& message, bool force_log = false);
    bool warn_allowed(const std::string& key);

    // ---- 配置（只存需要的字段，不整个 Config 拷一份）----
    bool enabled_ = false;
    std::string host_;
    unsigned int port_ = 6379;
    int db_index_ = 0;
    std::string password_;
    std::string queue_;
    std::string processing_;
    double poll_seconds_ = 2.0;
    int batch_ = 50;

    db::DbPool& pool_;
    mqtt::Publisher& mqtt_;

    // ---- 线程与共享状态 ----
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable wakeup_;
    bool stop_requested_ = false;
    redisContext* context_ = nullptr;

    std::uint64_t requeued_on_start_ = 0;
    std::uint64_t restored_ = 0;
    std::uint64_t deduplicated_ = 0;
    std::uint64_t discarded_ = 0;
    std::string last_error_;

    // 日志节流：Redis 长时间不可用时会每个轮询周期报一次错，必须压住。
    // 本项目已有先例（摄像头永久故障导致日志刷屏）。
    log::Throttle warn_throttle_{30.0};
};

}  // namespace app::services
