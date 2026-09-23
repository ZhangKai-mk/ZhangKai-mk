#pragma once
//   告警 MQTT 发布器（后端 → Mosquitto → 前端实时弹窗）
//
// ============================================================================
// 职责边界（这条想清楚再改）
// ============================================================================
//   MySQL   = 持久化，**不能丢**
//   MQTT    = 实时通知，**可以丢**
//
// 所以 publish_alarm() **永远不抛异常、只返回 bool**，
// 调用方不需要（也不应该）用 try/catch 包住它。
//
// 反过来说，如果这里能抛异常，会造成一个荒唐的后果：
//   因为 MQTT 挂了 → 告警入库接口返回 500 → AI 服务以为上报失败
//   → 转而把告警扔进 Redis 补录队列 → 同一条告警被记两次。
// 这个耦合必须在接口层就切断。
//
// ============================================================================
// 为什么用 libmosquitto 而不是自己实现 MQTT 协议
// ============================================================================
// 自己写 MQTT 3.1.1 的 CONNECT/PUBLISH/PUBACK 大约 300 行，理论上可行，
// 但要做对重连、keepalive、QoS 1 的报文 ID 管理与重传，风险远大于收益。
// libmosquitto 的 loop_start() 会起一个后台网络线程并**自动处理重连**，
// 正是这里需要的形态。

#include <cstdint>
#include <mutex>
#include <string>

#include "config.hpp"
#include "log.hpp"

// 前置声明，避免把头文件依赖扩散到所有 include 本文件的地方
struct mosquitto;

namespace app::mqtt {

// 发布用的告警快照。
// 用普通 struct 而不是引用数据库行对象：MQTT 发布是异步的，
// 而数据库连接会被归还/关闭，之后访问行数据就是悬空读取。
struct AlarmSnapshot {
    std::int64_t id = 0;
    std::string camera_id;
    std::string type;
    std::string message;
    double confidence = 0.0;
    // 报警时刻，naive UTC，格式 "YYYY-MM-DD HH:MM:SS"。
    // 发布时会自动补 Z —— 见 to_json 的说明。
    std::string timestamp;
};

struct Status {
    bool enabled = false;
    bool ready = false;       // 配置齐全（有用户名密码）
    bool connected = false;   // 当前与 broker 的连接状态
    bool auth_failed = false; // 认证被拒（**永久性**故障，重连间隔会被拉长）
    std::string host;
    std::string topic;
    int qos = 1;
    bool retain = false;
    std::uint64_t published = 0;
    std::uint64_t failed = 0;
    std::string error;
};

class Publisher {
public:
    explicit Publisher(MqttConfig cfg);
    ~Publisher();
    Publisher(const Publisher&) = delete;
    Publisher& operator=(const Publisher&) = delete;

    // 启动（连接 broker + 启动后台网络线程）。失败不抛异常，只返回 false。
    bool start();
    void stop();

    // 发布一条告警。**永不抛异常**；失败只记数并（节流地）打日志。
    // 返回是否成功交给 broker —— 调用方可以据此展示"未实时推送"，
    // 但不该因此改变 HTTP 响应码。
    bool publish_alarm(const AlarmSnapshot& alarm);

    // 构造 payload。public 是为了让测试能直接校验字段与时间格式，
    // 不用真的连 broker。
    static std::string build_payload(const AlarmSnapshot& alarm);

    Status status() const;

private:
    // libmosquitto 的回调是 C 函数指针，没有闭包；
    // 用注册时传进去的 obj 指针找回 this。
    static void on_connect_trampoline(struct mosquitto* mosq, void* obj, int rc);
    static void on_disconnect_trampoline(struct mosquitto* mosq, void* obj, int rc);
    static void on_log_trampoline(struct mosquitto* mosq, void* obj, int level,
                                  const char* message);

    void handle_connect(int rc);
    void handle_disconnect(int rc);

    MqttConfig cfg_;
    struct mosquitto* mosq_ = nullptr;
    // 网络线程是否真的起来了。
    // ⚠️ 必须有这个标志：mosquitto_loop_stop() 会去 join 网络线程，
    // 而如果 loop_start 当初失败了（线程根本不存在），再去 loop_stop
    // 就会 join 一个未初始化的线程句柄 —— 实测直接挂死。
    bool loop_started_ = false;
    mutable std::mutex mutex_;
    bool connected_ = false;
    bool auth_failed_ = false;
    std::uint64_t published_ = 0;
    std::uint64_t failed_ = 0;
    std::string error_;
    // 节流：broker 挂掉时每条告警都打一行日志会把日志刷满。
    // 本项目已有先例（摄像头永久故障导致 40 秒 741 行）。
    log::Throttle warn_throttle_{30.0};
};

}  // namespace app::mqtt
