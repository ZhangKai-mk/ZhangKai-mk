#include "alarm_queue_consumer.hpp"

#include <hiredis/hiredis.h>

#include <chrono>
#include <utility>

#include "json_models.hpp"
#include "log.hpp"
#include "services/alarm_service.hpp"

namespace app::services {
namespace {

// RAII 包装：hiredis 的每个 reply 都必须 freeReplyObject，
// 中间任何一条 return 都会漏掉它。用个守卫最省事。
class ReplyGuard {
public:
    explicit ReplyGuard(redisReply* reply) : reply_(reply) {}
    ~ReplyGuard() {
        if (reply_ != nullptr) freeReplyObject(reply_);
    }
    ReplyGuard(const ReplyGuard&) = delete;
    ReplyGuard& operator=(const ReplyGuard&) = delete;

    redisReply* get() const { return reply_; }
    bool valid() const { return reply_ != nullptr; }
    bool is_nil() const { return reply_ != nullptr && reply_->type == REDIS_REPLY_NIL; }
    bool is_error() const {
        return reply_ == nullptr || reply_->type == REDIS_REPLY_ERROR;
    }
    bool is_string() const {
        return reply_ != nullptr && reply_->type == REDIS_REPLY_STRING;
    }

    std::string as_string() const {
        if (!is_string()) return {};
        return std::string(reply_->str, static_cast<size_t>(reply_->len));
    }

    std::string error_text() const {
        if (reply_ == nullptr) return "reply 为空（连接可能已断开）";
        if (reply_->type == REDIS_REPLY_ERROR) {
            return std::string(reply_->str, static_cast<size_t>(reply_->len));
        }
        return {};
    }

    long long as_integer() const {
        if (reply_ == nullptr || reply_->type != REDIS_REPLY_INTEGER) return 0;
        return reply_->integer;
    }

private:
    redisReply* reply_ = nullptr;
};

}  // namespace

AlarmQueueConsumer::AlarmQueueConsumer(const Config& cfg, db::DbPool& pool,
                                       mqtt::Publisher& mqtt)
    : pool_(pool), mqtt_(mqtt) {
    enabled_ = !cfg.redis_url.empty();
    host_ = cfg.redis.host;
    port_ = cfg.redis.port;
    db_index_ = cfg.redis.db;
    password_ = cfg.redis.password;
    queue_ = cfg.alarm_queue_key;
    processing_ = cfg.alarm_queue_processing_key;
    poll_seconds_ = cfg.alarm_queue_poll_sec;
    batch_ = cfg.alarm_queue_batch > 0 ? cfg.alarm_queue_batch : 1;
}

AlarmQueueConsumer::~AlarmQueueConsumer() { stop(); }

// ===========================================================================
// 生命周期
// ===========================================================================
void AlarmQueueConsumer::start() {
    if (!enabled_) {
        log::info("补录队列未启用（未配置 REDIS_URL）");
        return;
    }
    {
        std::lock_guard<std::mutex> guard(mutex_);
        stop_requested_ = false;
    }
    thread_ = std::thread([this]() { run(); });
    log::info("补录队列消费者已启动，监听 " + queue_ + "（每 " +
              std::to_string(poll_seconds_) + "s 轮询，单轮上限 " +
              std::to_string(batch_) + " 条）");
}

void AlarmQueueConsumer::stop() {
    // ⚠️ 这里**不能**在持锁的时候调 drop_connection()。
    // drop_connection() 内部也要锁 mutex_，而 std::mutex 不是递归锁 ——
    // 那会变成自死锁：进程卡在 futex_do_wait 上永远不退出。
    // 实测踩到：测试跑完全部断言、打印"全部通过"之后进程不退出，
    // /proc/<pid>/task 显示只剩 1 个线程、wchan=futex_do_wait。
    // 这类 bug 只在"进程要退出"时暴露，线上表现是"服务停不掉"。
    //
    // 正确写法：在锁内只判断状态，把会再次加锁的动作放到锁外。
    bool joinable = false;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        joinable = thread_.joinable();
        if (joinable) stop_requested_ = true;
    }

    if (joinable) {
        wakeup_.notify_all();
        thread_.join();
    }
    drop_connection();
}

// ===========================================================================
// Redis 连接管理
// ===========================================================================
bool AlarmQueueConsumer::ensure_connected() {
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (context_ != nullptr) return true;
    }

    // 连接超时 2s：不设的话 Redis 主机不可达时 connect 会挂很久，
    // 而我们的轮询间隔只有 2s。
    timeval connect_timeout{2, 0};
    redisContext* context = redisConnectWithTimeout(host_.c_str(), port_, connect_timeout);
    if (context == nullptr) {
        note_error("redisConnectWithTimeout 失败（内存不足）");
        return false;
    }
    if (context->err != 0) {
        const std::string reason = context->errstr;
        redisFree(context);
        note_error("连接 Redis 失败: " + reason);
        return false;
    }

    // 命令级超时。没有它的话，一条卡住的命令会让消费者线程永久阻塞，
    // 而那个线程还要负责响应 stop()。
    timeval command_timeout{5, 0};
    redisSetTimeout(context, command_timeout);

    if (!password_.empty()) {
        const ReplyGuard auth(static_cast<redisReply*>(
            redisCommand(context, "AUTH %s", password_.c_str())));
        if (auth.is_error()) {
            const std::string reason = auth.error_text();
            redisFree(context);
            note_error("Redis AUTH 失败: " + reason, true);
            return false;
        }
    }
    if (db_index_ != 0) {
        const ReplyGuard select(static_cast<redisReply*>(
            redisCommand(context, "SELECT %d", db_index_)));
        if (select.is_error()) {
            const std::string reason = select.error_text();
            redisFree(context);
            note_error("Redis SELECT 失败: " + reason, true);
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> guard(mutex_);
        context_ = context;
    }
    log::info("已连接 Redis " + host_ + ":" + std::to_string(port_) + "/" +
              std::to_string(db_index_));
    return true;
}

void AlarmQueueConsumer::drop_connection() {
    redisContext* context = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        context = context_;
        context_ = nullptr;
    }
    if (context != nullptr) redisFree(context);
}

// ===========================================================================
// 启动恢复：把上次异常退出时残留在 processing 里的消息搬回 queue
// ===========================================================================
int AlarmQueueConsumer::requeue_orphans() {
    redisContext* context = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        context = context_;
    }
    if (context == nullptr) return 0;

    int moved = 0;
    while (true) {
        // 方向说明：processing 里最早搬进去的在左端，而我们要把它们放回
        // queue 的**头部**以还原顺序。所以从 processing 的**右端**取，
        // 压到 queue 的**左端**。
        const ReplyGuard reply(static_cast<redisReply*>(redisCommand(
            context, "LMOVE %s %s RIGHT LEFT", processing_.c_str(), queue_.c_str())));
        if (reply.is_error()) break;
        if (reply.is_nil()) break;
        ++moved;
    }
    return moved;
}

// ===========================================================================
// 主循环
// ===========================================================================
void AlarmQueueConsumer::run() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (stop_requested_) break;
        }

        if (ensure_connected()) {
            // 连接刚建立时做一次启动恢复 + 记录状态
            static std::atomic<bool> recovered{false};
            bool expected = false;
            if (recovered.compare_exchange_strong(expected, true)) {
                const int moved = requeue_orphans();
                if (moved > 0) {
                    std::lock_guard<std::mutex> guard(mutex_);
                    requeued_on_start_ += static_cast<std::uint64_t>(moved);
                    log::warn("启动恢复：把 " + std::to_string(moved) +
                              " 条残留消息从 " + processing_ + " 搬回队列");
                }
            }

            bool connection_ok = true;
            while (connection_ok && !stop_requested_) {
                const int handled = drain_once(connection_ok);
                if (!connection_ok) break;
                // 一轮没取到东西就退出内层循环，回到带 sleep 的外层，
                // 避免空队列时打满 CPU
                if (handled < batch_) break;
            }
            if (!connection_ok) {
                drop_connection();
            }
        }

        std::unique_lock<std::mutex> lock(mutex_);
        if (stop_requested_) break;
        // 用带谓词的 wait_for 而不是 sleep：
        // stop() 时能被立刻唤醒，不必等满一个轮询周期
        wakeup_.wait_for(lock, std::chrono::duration<double>(poll_seconds_),
                         [this]() { return stop_requested_; });
    }
}

int AlarmQueueConsumer::drain_once(bool& connection_ok) {
    redisContext* context = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        context = context_;
    }
    if (context == nullptr) {
        connection_ok = false;
        return 0;
    }

    int handled = 0;
    for (int i = 0; i < batch_; ++i) {
        const ReplyGuard moved(static_cast<redisReply*>(redisCommand(
            context, "LMOVE %s %s LEFT RIGHT", queue_.c_str(), processing_.c_str())));
        if (moved.is_error()) {
            note_error("LMOVE 失败: " + moved.error_text());
            connection_ok = false;
            return handled;
        }
        if (moved.is_nil()) break;  // 队列空

        const std::string message = moved.as_string();
        if (!handle_raw(message)) {
            // 处理失败：消息**留在 processing 里**等下一轮重试。
            // 这里立刻 break 而不是继续消费 —— 数据库出问题时继续拉
            // 只会把 processing 越堆越多，而且会让日志刷屏。
            break;
        }

        // 成功才真正删除。用 %b（二进制安全）而不是 %s：
        // 报文里理论上不会含 0x00，但用 %b 就不需要依赖这个假设。
        const ReplyGuard removed(static_cast<redisReply*>(
            redisCommand(context, "LREM %s 1 %b", processing_.c_str(),
                         message.data(), static_cast<size_t>(message.size()))));
        if (removed.is_error()) {
            // 删除失败本身不致命：最坏是下轮重复处理一次，去重会兜住
            note_error("LREM 确认失败（下轮可能重复处理，已由去重保护）: " +
                       removed.error_text());
        }
        ++handled;
    }
    return handled;
}

// ===========================================================================
// 单条消息处理
// ===========================================================================
bool AlarmQueueConsumer::handle_raw_for_test(const std::string& raw) {
    return handle_raw(raw);
}

bool AlarmQueueConsumer::handle_raw(const std::string& raw) {
    http::Json payload = http::Json::parse(raw, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) {
        // 畸形数据：留在队列里会**永久阻塞**（每轮都取到它、每轮都失败），
        // 所以按"丢弃"处理并留下告警日志。返回 true 让调用方 LREM 掉它。
        {
            std::lock_guard<std::mutex> guard(mutex_);
            ++discarded_;
        }
        log::warn("补录队列中存在无法解析的报文，已丢弃以避免阻塞队列: " +
                  raw.substr(0, 200));
        return true;
    }
    return persist(payload);
}

bool AlarmQueueConsumer::persist(const http::Json& payload) {
    const std::string camera_id =
        http::optional_string(payload, "camera_id", "unknown");
    const std::string type = http::optional_string(payload, "type", "unknown");
    const std::string message = http::optional_string(payload, "message", "");

    std::optional<double> confidence;
    {
        const auto it = payload.find("confidence");
        if (it != payload.end() && it->is_number()) confidence = it->get<double>();
    }

    // 时区换算与 HTTP 路径**共用** models::parse_iso_to_naive_utc，
    // 否则会出现"补录进来的告警时间比正常入库的早 8 小时"这种极难解释的现象。
    const std::string raw_timestamp = http::optional_string(payload, "timestamp", "");
    std::string when = models::utc_now_string();
    if (!raw_timestamp.empty()) {
        const auto parsed = models::parse_iso_to_naive_utc(raw_timestamp);
        if (parsed.has_value()) {
            when = *parsed;
        } else {
            log::warn("补录报文的 timestamp 无法解析（" + raw_timestamp +
                      "），已回退为当前 UTC 时间");
        }
    }

    db::DbConn conn = pool_.acquire();
    if (!conn.valid()) {
        note_error("取数据库连接失败，补录将重试");
        return false;
    }

    services::AlarmService service(conn);
    std::string error;

    // 去重：AI 服务在"POST 成功但响应丢失"时会把同一条告警也写进队列，
    // 于是既进了 MySQL 又进了 Redis。窗口 3 秒（见 alarm_service 的论证）。
    const auto duplicate =
        service.find_recent_duplicate(camera_id, type, when, 3.0, error);
    if (!error.empty()) {
        note_error("补录去重查询失败，将重试: " + error);
        return false;
    }
    if (duplicate.has_value()) {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            ++deduplicated_;
        }
        log::warn("补录去重：" + camera_id + "/" + type + " 在 " + when +
                  " 附近已有记录 id=" + std::to_string(duplicate->id) + "，跳过");
        // 返回 true：这条消息可以删掉了（它已经在库里）
        // 而且**不再发 MQTT** —— 入库那一刻已经发过一次，再发就是重复弹窗
        return true;
    }

    // 用上报方给出的时间，而不是"补录这一刻"：
    // 后端宕机 10 分钟后再补录，如果统一盖成补录时刻，
    // 值班员看到的时间就变成"告警发生在后端恢复的时刻"，
    // 而真实告警时间（人是什么时候趴下的）就永久丢失了。
    const auto created =
        service.create(camera_id, type, message, confidence, when, error);
    if (!created.has_value()) {
        note_error("补录写入失败，将重试: " + error);
        return false;
    }

    // 复制成普通 struct 之后再发布：MQTT 发布是异步的，
    // 而数据库连接马上会被归还（甚至被别的线程复用）
    mqtt::AlarmSnapshot snapshot;
    snapshot.id = created->id;
    snapshot.camera_id = created->camera_id;
    snapshot.type = created->type;
    snapshot.message = created->message;
    snapshot.confidence = created->confidence.value_or(0.0);
    snapshot.timestamp = created->timestamp.value_or("");

    {
        std::lock_guard<std::mutex> guard(mutex_);
        ++restored_;
    }
    log::warn("补录成功 id=" + std::to_string(snapshot.id) + " " + camera_id + "/" +
              type + " @ " + when + "Z");

    // 连接在这里析构归还，之后再发布 —— 顺序无所谓，但先归还连接更干净
    conn = db::DbConn();
    mqtt_.publish_alarm(snapshot);
    return true;
}

// ===========================================================================
// 日志
// ===========================================================================
bool AlarmQueueConsumer::warn_allowed(const std::string& key) {
    return warn_throttle_.allow(key);
}

void AlarmQueueConsumer::note_error(const std::string& message, bool force_log) {
    {
        std::lock_guard<std::mutex> guard(mutex_);
        last_error_ = message;
    }
    if (force_log || warn_allowed("queue:error")) {
        log::warn("[alarm-queue] " + message);
    }
}

QueueStatus AlarmQueueConsumer::status() const {
    std::lock_guard<std::mutex> guard(mutex_);
    QueueStatus out;
    out.enabled = enabled_;
    out.connected = context_ != nullptr;
    out.queue = queue_;
    out.processing = processing_;
    out.poll_seconds = poll_seconds_;
    out.requeued_on_start = requeued_on_start_;
    out.restored = restored_;
    out.deduplicated = deduplicated_;
    out.discarded = discarded_;
    out.last_error = last_error_;
    return out;
}

}  // namespace app::services
