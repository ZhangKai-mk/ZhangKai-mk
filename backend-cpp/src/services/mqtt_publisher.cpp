#include "mqtt_publisher.hpp"

#include <mosquitto.h>

#include <atomic>
#include <cstring>
#include <mutex>

#include "db.hpp"
#include "http_util.hpp"

namespace app::mqtt {
namespace {

// ---------------------------------------------------------------------------
// mosquitto_lib_init 是**进程级**的一次性初始化，用 call_once 保证只跑一次。
//
// ⚠️ 这里**故意不调用 mosquitto_lib_cleanup()**。
// 踩过的坑：最初写成了"最后一个 Publisher 销毁时 cleanup"（用计数器判断），
// 测试里立刻卡死 —— 因为 init 被 call_once 保护着不会重跑，
// 而 libmosquitto 的全局状态已经被抽掉，之后再创建 client 就会挂。
//
// 生产环境确实只有一个 Publisher（生命周期与进程相同），
// 但把"只能创建一次"这个隐含约束压在调用方身上是错的 ——
// 它让任何重复创建（测试、将来的热重载）都会变成难查的挂死。
//
// 不调 cleanup 的代价只是进程退出时泄漏一小块全局状态，
// 而操作系统会在进程结束时回收。两害相权，这个选择明显更安全。
// ---------------------------------------------------------------------------
std::once_flag g_lib_init_once;
int g_lib_init_result = MOSQ_ERR_SUCCESS;

bool ensure_lib_initialised(std::string& error) {
    std::call_once(g_lib_init_once, []() {
        g_lib_init_result = mosquitto_lib_init();
    });
    if (g_lib_init_result != MOSQ_ERR_SUCCESS) {
        error = std::string("mosquitto_lib_init 失败: ") +
                mosquitto_strerror(g_lib_init_result);
        return false;
    }
    return true;
}

// CONNACK 里的"未授权"。MQTT 3.1.1 用 5，MQTT 5 用 135，
// libmosquitto 会把 broker 返回的原因码原样传进 connect 回调。
bool is_auth_failure(int rc) { return rc == 5 || rc == 135; }

}  // namespace

// ===========================================================================
// payload 构造
// ===========================================================================
std::string Publisher::build_payload(const AlarmSnapshot& alarm) {
    // 字段顺序与 Python 版 build_alarm_payload 保持一致，
    // 方便在 mosquitto_sub 输出里直接对比两版的报文。
    http::Json payload;
    payload["event"] = "alarm.created";
    payload["id"] = alarm.id;
    payload["camera_id"] = alarm.camera_id;
    payload["type"] = alarm.type;
    payload["message"] = alarm.message;
    payload["confidence"] = alarm.confidence;
    // ⚠️ 必须补 Z。后端存的是 naive UTC，而 JS 的 new Date("2026-09-20T06:30:00")
    // 会按**本地时区**解析 —— 东八区就差 8 小时。
    // 本项目在 SnapshotView.vue 上已经踩过一次这个坑。
    if (alarm.timestamp.empty()) {
        payload["timestamp"] = nullptr;
    } else {
        payload["timestamp"] = db::to_iso_utc_z(alarm.timestamp);
    }
    return payload.dump();
}

// ===========================================================================
// 生命周期
// ===========================================================================
Publisher::Publisher(MqttConfig cfg) : cfg_(std::move(cfg)) {
    if (!cfg_.enabled) {
        error_ = "MQTT_ENABLED=0，已关闭";
    } else if (!cfg_.ready()) {
        error_ = "缺少 MQTT_USERNAME / MQTT_PASSWORD（broker 的 allow_anonymous=false）";
    }
}

Publisher::~Publisher() { stop(); }

bool Publisher::start() {
    if (!cfg_.enabled) {
        log::info("MQTT 未启用：" + error_);
        return false;
    }
    if (!cfg_.ready()) {
        log::info("MQTT 未启用：" + error_);
        return false;
    }

    std::string error;
    if (!ensure_lib_initialised(error)) {
        error_ = error;
        log::error(error);
        return false;
    }

    // clean_session = true：这是**发布端**，不需要 broker 为它保留会话。
    // 保留会话的意义在于"订阅端离线期间的 QoS1 消息不丢"，而发布端不订阅。
    struct mosquitto* client = mosquitto_new(nullptr, true, this);
    if (client == nullptr) {
        error_ = "mosquitto_new 失败（内存不足）";
        log::error(error_);
        return false;
    }

    mosquitto_username_pw_set(client, cfg_.username.c_str(), cfg_.password.c_str());

    // ⚠️ 这里**绝对不能**调 mosquitto_threaded_set()，这是一个实测踩到的坑。
    //
    // libmosquitto 的文档写得很明白：
    //   "Used to tell the library that your application is using threads,
    //    **but not using mosquitto_loop_start**.
    //    ... When using mosquitto_loop_start, this is set automatically."
    // 也就是说 threaded_set 是给"自己管网络线程"那种用法的，
    // 而 loop_start 模式会自动设好。
    //
    // 两者同时用会被库当成非法组合：mosquitto_loop_start() 直接返回
    // MOSQ_ERR_INVAL（实测确认：threaded_set 后 loop_start=3，不调那么 0）。
    // 更坑的是这个失败**没有很明显的症状** —— 连接看着建立了，
    // 但没有任何线程在处理网络流量，于是 publish 全部石沉大海。

    // 断线自动重连：1s 起步、封顶 30s、指数退避。
    // 有退避才不会在 broker 没起来时打成死循环。
    // 认证失败时会把这个间隔改成 60~300s（见 handle_connect）。
    mosquitto_reconnect_delay_set(client, 1, 30, true);

    mosquitto_connect_callback_set(client, &Publisher::on_connect_trampoline);
    mosquitto_disconnect_callback_set(client, &Publisher::on_disconnect_trampoline);
    mosquitto_log_callback_set(client, &Publisher::on_log_trampoline);

    const int connect_rc =
        mosquitto_connect_async(client, cfg_.host.c_str(), cfg_.port, 60);
    if (connect_rc != MOSQ_ERR_SUCCESS) {
        error_ = std::string("mosquitto_connect_async 失败: ") +
                 mosquitto_strerror(connect_rc);
        log::error(error_);
        mosquitto_destroy(client);
        return false;
    }

    {
        std::lock_guard<std::mutex> guard(mutex_);
        mosq_ = client;
    }

    // loop_start 起一个后台线程跑 mosquitto_loop_forever()，
    // 它会自动处理重连、keepalive 与 QoS1 重传 —— 这也是选 libmosquitto
    // 而不是自己写协议的主要理由。
    // 它同时会把"应用使用线程"这个事实告诉库，所以本文件不需要
    // （也不能）再调 mosquitto_threaded_set()。
    const int loop_rc = mosquitto_loop_start(client);
    if (loop_rc != MOSQ_ERR_SUCCESS) {
        error_ = std::string("mosquitto_loop_start 失败: ") +
                 mosquitto_strerror(loop_rc);
        log::error(error_);
        // ⚠️ 这里**不能**调 stop()：loop 从未启动，而 mosquitto_loop_stop()
        // 会去 join 一个不存在的网络线程，实测直接挂死。
        // 只把客户端销毁就行。
        {
            std::lock_guard<std::mutex> guard(mutex_);
            mosq_ = nullptr;
        }
        mosquitto_destroy(client);
        return false;
    }

    {
        std::lock_guard<std::mutex> guard(mutex_);
        loop_started_ = true;
    }

    log::info("MQTT 发布器已启动 → " + cfg_.host + ":" + std::to_string(cfg_.port) +
              "  主题=" + cfg_.topic + "  QoS=" + std::to_string(cfg_.qos));
    return true;
}

void Publisher::stop() {
    struct mosquitto* client = nullptr;
    bool loop_started = false;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        client = mosq_;
        loop_started = loop_started_;
        mosq_ = nullptr;
        loop_started_ = false;
        connected_ = false;
    }
    if (client == nullptr) return;

    // 顺序很重要：先 disconnect 让 broker 知道我们主动离开，
    // 再 loop_stop 停线程，最后才能 destroy —— 提前 destroy 会让
    // 网络线程访问已释放的内存。
    //
    // 而 loop_stop(force=false) 的文档明确要求"之前必须已调 disconnect"，
    // 否则它会一直等线程自己结束。
    mosquitto_disconnect(client);
    if (loop_started) {
        // 只有网络线程真的起来了才能 join，否则会挂死（见 loop_started_ 的说明）
        mosquitto_loop_stop(client, false);
    }
    mosquitto_destroy(client);
    // 注意这里**没有** mosquitto_lib_cleanup()，原因见文件开头的说明。
}

// ===========================================================================
// libmosquitto 回调（运行在它自己的网络线程里）
// ===========================================================================
void Publisher::on_connect_trampoline(struct mosquitto* mosq, void* obj, int rc) {
    (void)mosq;
    if (obj != nullptr) static_cast<Publisher*>(obj)->handle_connect(rc);
}

void Publisher::on_disconnect_trampoline(struct mosquitto*, void* obj, int rc) {
    if (obj != nullptr) static_cast<Publisher*>(obj)->handle_disconnect(rc);
}

void Publisher::on_log_trampoline(struct mosquitto*, void* obj, int level,
                                  const char* message) {
    // 默认 INFO 级别会把每次心跳/收发都打出来，噪音极大。
    // 只把 ERR 提到我们这边的 warn，其余降到 debug。
    const bool is_error = (level & MOSQ_LOG_ERR) != 0;
    if (is_error) {
        std::string text = message != nullptr ? message : "";
        // 认证失败会由 connect 回调给出可执行的修复指引，
        // 这里不再重复刷同一条信息
        if (text.find("not authorised") != std::string::npos ||
            text.find("not authorized") != std::string::npos) {
            log::debug("[mqtt] " + text);
        } else {
            log::warn("[mqtt] " + text);
        }
    } else {
        log::debug(std::string("[mqtt] ") + (message != nullptr ? message : ""));
    }
    (void)obj;
}

void Publisher::handle_connect(int rc) {
    if (rc == MOSQ_ERR_SUCCESS) {
        bool was_auth_failed = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            connected_ = true;
            was_auth_failed = auth_failed_;
            auth_failed_ = false;
            error_.clear();
        }
        if (was_auth_failed) {
            // 之前认证失败过，说明凭据/ACL 已经被修好了，
            // 把重连节奏恢复正常
            std::lock_guard<std::mutex> guard(mutex_);
            if (mosq_ != nullptr) mosquitto_reconnect_delay_set(mosq_, 1, 30, true);
        }
        log::info("已连接 broker " + cfg_.host + ":" + std::to_string(cfg_.port) +
                  "，发布主题 " + cfg_.topic);
        return;
    }

    const bool auth = is_auth_failure(rc);
    {
        std::lock_guard<std::mutex> guard(mutex_);
        connected_ = false;
        auth_failed_ = auth;
        // ⚠️ 认证失败**不能**用 mosquitto_strerror(rc) 生成错误文本。
        // MQTT 协议里 CONNACK 的 rc=5 表示 "not authorised"，
        // 而 libmosquitto 自己的错误码 MOSQ_ERR_CONN_REFUSED 也恰好是 5 ——
        // 于是 strerror(5) 会给出 "The connection was refused"，
        // 把"密码/ACL 不对"说成"连接被拒"，排查方向直接跑偏（实测踩到，
        // /api/v1/realtime/status 上就显示着这句误导性的话）。
        error_ = auth ? std::string("connect rejected: 认证失败（用户名/密码/ACL 不正确）")
                      : (std::string("connect rejected: ") + mosquitto_strerror(rc));
        // 认证失败是**永久性**故障：密码错了不会自己变对。
        // 按秒重试毫无意义，只会把日志刷满（Python 版实测：不处理时 40 秒刷 10 行）。
        // 所以把重连间隔从 1~30s 拉到 60~300s。
        if (auth && mosq_ != nullptr) {
            mosquitto_reconnect_delay_set(mosq_, 60, 300, true);
        }
    }

    if (warn_throttle_.allow("mqtt:connect")) {
        std::string hint =
            auth ? ("这是认证失败：Mosquitto 里可能还没有这个用户，或密码与 "
                    "ai-service/.env 不一致。执行 sudo deploy/mqtt/setup-mqtt-auth.sh "
                    "创建账号与 ACL，然后**重启后端** —— 认证失败会把重连间隔拉到 "
                    "60~300 秒，不重启的话最长要等 5 分钟才会自己重连上。")
                 : "检查 broker 是否在监听 " + std::to_string(cfg_.port) + "。";
        log::warn("MQTT 连接被拒绝（rc=" + std::to_string(rc) + "）。" + hint);
    }
}

void Publisher::handle_disconnect(int rc) {
    {
        std::lock_guard<std::mutex> guard(mutex_);
        connected_ = false;
    }
    // rc == 0 是我们主动 disconnect（stop() 时），不需要报
    if (rc == 0) return;
    if (warn_throttle_.allow("mqtt:disconnect")) {
        log::warn("[mqtt] 与 broker 的连接断开（rc=" + std::to_string(rc) +
                  "），libmosquitto 会自动重连");
    }
}

// ===========================================================================
// 发布
// ===========================================================================
bool Publisher::publish_alarm(const AlarmSnapshot& alarm) {
    const std::string payload = build_payload(alarm);
    bool ok = false;
    std::string failure;

    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (mosq_ == nullptr) {
            failure = "发布器未启动（" + error_ + "）";
        } else if (!connected_) {
            failure = "当前未连接 broker";
        } else {
            const int rc = mosquitto_publish(
                mosq_, nullptr, cfg_.topic.c_str(), static_cast<int>(payload.size()),
                payload.data(), cfg_.qos, cfg_.retain);
            if (rc != MOSQ_ERR_SUCCESS) {
                failure = std::string("publish 失败: ") + mosquitto_strerror(rc);
            } else {
                ++published_;
                ok = true;
            }
        }
        if (!ok) ++failed_;
    }

    // 日志放在锁外：持锁打日志会把「等日志锁」的时间也算进发布器的临界区
    if (!ok && warn_throttle_.allow("mqtt:publish")) {
        log::warn("本条告警未实时推送（已入库，可在列表页查看）：" + failure);
    }
    return ok;
}

Status Publisher::status() const {
    std::lock_guard<std::mutex> guard(mutex_);
    Status out;
    out.enabled = cfg_.enabled;
    out.ready = cfg_.ready();
    out.connected = connected_;
    out.auth_failed = auth_failed_;
    out.host = cfg_.host + ":" + std::to_string(cfg_.port);
    out.topic = cfg_.topic;
    out.qos = cfg_.qos;
    out.retain = cfg_.retain;
    out.published = published_;
    out.failed = failed_;
    out.error = error_;
    return out;
}

}  // namespace app::mqtt
