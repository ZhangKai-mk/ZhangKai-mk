//   工业安防监控后端 —— C++ 实现（入口）
//
// 对应 Python 版 backend/app/main.py。
//
// ============================================================================
// 迁移背景（为什么会有这个 C++ 版）
// ============================================================================
// Python 版跑在 18000，C++ 版**并存**在 18001，两边同时可访问。
// 逐接口对比通过后，才由 run.sh 切换过去（见 docs/backend-cpp-migration.md）。
// 这样做的好处是任何时候都能立刻回退，不用改代码、不用重新编译。
//
// ============================================================================
// 启动顺序为什么是这个顺序
// ============================================================================
//   1. 初始化日志（后面所有步骤都要打日志）
//   2. 装载配置（DB/MQTT/Redis 参数都来自它）
//   3. 自检数据库 —— **连不上就直接退出**，不带病启动
//   4. 注册信号处理（保证 Ctrl+C / SIGTERM 能干净退出）
//   5. 注册路由并开始监听
//
// 第 3 步的取舍值得说明：Python 版在 import 时就执行 init_db()（create_all），
// 数据库不可用会让 uvicorn 启动失败。这里保持一致 —— 一个"启动了但所有接口
// 都 500"的后端，比一个干脆起不来的后端更难排查。

#include <httplib.h>
#include <netdb.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "app.hpp"
#include "config.hpp"
#include "db.hpp"
#include "http_util.hpp"
#include "log.hpp"
#include "schema.hpp"
#include "services/alarm_queue_consumer.hpp"
#include "services/mqtt_publisher.hpp"

namespace {

// 信号处理需要能触达 server 实例，所以放全局。
// 用 atomic<Server*> 而不是普通指针：信号可能在任何线程投递，
// 而我们在主线程里赋值。
std::atomic<httplib::Server*> g_server{nullptr};
std::atomic<bool> g_shutting_down{false};

void handle_signal(int signum) {
    // ⚠️ 信号处理函数里只能调用**异步信号安全**的函数。
    // printf/malloc/log 都不是，所以这里只做两件最安全的事：置标志 + 调 stop()。
    // stop() 内部会唤醒监听 socket 并等待线程池退出，这是 cpp-httplib 的约定用法。
    g_shutting_down.store(true);
    httplib::Server* server = g_server.load();
    if (server != nullptr) {
        server->stop();
    }
    (void)signum;
}

int env_int(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
        return fallback;
    }
}

// ---------------------------------------------------------------------------
// 端口占用预检
// ---------------------------------------------------------------------------
// ⚠️ 这个检查不是多余的，它堵的是一个实测踩到的坑：
//
//   cpp-httplib 在 listen() 里会设置 **SO_REUSEPORT**
//   （见 /usr/include/httplib.h 第 2095 行附近）。这意味着
//   **两个进程可以同时绑定同一个端口**，内核会把连接轮流分给它们。
//
// 后果非常恶劣：新启动的后端并不会报错，而是和旧后端"共享"端口。
// 于是外部看到的是一台行为诡异的后端 —— 同一个请求这次走新代码、
// 下次走旧代码，表现为"接口偶尔正确偶尔不正确"。
// 我在迁移验证时就撞上了：两个 C++ 实例同时在 18001 上，
// 一半请求由旧二进制应答，导致改好的代码看起来没生效。
//
// 而 run.sh 的整套安全网（端口预检 + pid 存活校验）正是建立在
// “第二个实例会因为 EADDRINUSE 启动失败”这个前提上的。
// 所以这里必须自己把检查补回来。
bool is_port_in_use(const std::string& address, int port) {
    // 把通配地址换成回环地址：连 0.0.0.0 / :: 的行为在不同内核上不一致
    std::string target = address;
    if (target.empty() || target == "0.0.0.0" || target == "*" || target == "all") {
        target = "127.0.0.1";
    } else if (target == "::" || target == "[::]") {
        target = "::1";
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* info = nullptr;
    const std::string port_text = std::to_string(port);
    if (::getaddrinfo(target.c_str(), port_text.c_str(), &hints, &info) != 0) {
        // 解析不了就当作"没占用"，不要把启动堵死
        return false;
    }

    bool in_use = false;
    for (addrinfo* node = info; node != nullptr && !in_use; node = node->ai_next) {
        const int fd = ::socket(node->ai_family, node->ai_socktype, node->ai_protocol);
        if (fd < 0) continue;
        // 本机连接的语义很明确：要么立即成功（有人在听），
        // 要么立即 ECONNREFUSED（没人听）。不需要非阻塞/超时处理。
        if (::connect(fd, node->ai_addr, node->ai_addrlen) == 0) {
            in_use = true;
        }
        ::close(fd);
    }
    ::freeaddrinfo(info);
    return in_use;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    app::log::init_from_env();

    // -----------------------------------------------------------------------
    // 1. 装载配置
    // -----------------------------------------------------------------------
    app::Config config = app::load_config();

    app::log::info("================================================");
    app::log::info("  工业安防监控后端（C++ 版）  v" + config.app_version);
    app::log::info("================================================");
    app::log_config_summary(config);

    // -----------------------------------------------------------------------
    // 2. 数据库连接自检 + 建表
    // -----------------------------------------------------------------------
    // 顺序是"先能连上，再把表建好"，两步分开而不是合成一步：
    //   连不上（容器没起、端口错、密码错）与建表失败（DDL 有误、权限不足）
    //   是完全不同的问题，合成一步后错误信息会搅在一起。
    std::unique_ptr<app::db::DbPool> pool;
    {
        const int pool_size = env_int("DB_POOL_SIZE", 8);
        pool = std::make_unique<app::db::DbPool>(config.mysql,
                                                 static_cast<size_t>(pool_size));
        std::string error;
        if (!pool->verify(error)) {
            app::log::error("数据库自检失败，拒绝启动：" + error);
            app::log::error("请确认 industrial-mysql 容器在运行："
                            "docker compose -f deploy/docker-compose.yml up -d mysql");
            return 1;
        }
        app::log::info("数据库连接自检通过（连接池上限 " + std::to_string(pool_size) + "）");

        // 建表，等价于 Python 版启动时执行的 Base.metadata.create_all。
        // 全部是 CREATE TABLE IF NOT EXISTS，所以重复启动不会报错，
        // 也**不会**改动已存在的表结构（本项目约定：加列要走迁移）。
        if (!app::schema::ensure_schema(*pool, error)) {
            app::log::error("表结构自检失败，拒绝启动：" + error);
            return 1;
        }
    }

    // -----------------------------------------------------------------------
    // 3. 信号处理
    // -----------------------------------------------------------------------
    // 不用 sigaction 而用 signal() 是可以的：这里只做置标志和 stop()，
    // 且不需要 SA_RESTART 之类的精细控制。
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);
    // 往已断开的连接写数据会产生 SIGPIPE，默认动作是**杀掉进程**。
    // cpp-httplib 内部用 MSG_NOSIGNAL，但第三方代码路径仍可能触发，
    // 所以显式忽略它。
    ::signal(SIGPIPE, SIG_IGN);

    // -----------------------------------------------------------------------
    // 4. 构建服务
    // -----------------------------------------------------------------------
    httplib::Server server;

    // 请求线程数。cpp-httplib 默认 8（CPPHTTPLIB_THREAD_POOL_COUNT）。
    // 本后端的请求处理是**阻塞式**的（同步读 MySQL），所以线程数决定并发上限。
    // 与之配套的 DB 连接池上限默认也是 8：让两者相等，
    // 就不会出现"线程全在等数据库连接"的排队放大。
    const int http_threads = env_int("HTTP_THREADS", 8);
    server.new_task_queue = [http_threads] {
        return new httplib::ThreadPool(static_cast<size_t>(http_threads));
    };

    // 全局中间件（CORS / 异常兜底 / 请求体上限 / 兜底 404）
    app::http::install_global_handlers(server, config.allowed_origins);

    // -----------------------------------------------------------------------
    // 5. 注册路由
    // -----------------------------------------------------------------------
    app::ApiContext ctx;
    ctx.config = config;
    ctx.db = pool.get();

    // MQTT 发布器。阶段 3 起是 libmosquitto 的真实实现。
    // 注意它**不启用也不影响启动** —— broker 挂了只影响实时弹窗，
    // 告警照样入库（见 mqtt_publisher 的"职责边界"）。
    app::mqtt::Publisher publisher(config.mqtt);
    publisher.start();
    ctx.mqtt = &publisher;

    // Redis 补录队列消费者（独立线程）。
    // 它读数据库也读 Redis，所以必须在数据库自检通过之后再启动。
    // Redis 当时不可用不会阻止启动：消费者会自己重试连接。
    app::services::AlarmQueueConsumer consumer(config, *pool, publisher);
    consumer.start();
    ctx.consumer = &consumer;

    // 阶段 1：健康检查
    app::api::register_health_routes(server, ctx);
    // 阶段 2：设备 / 告警 / 摄像头列表 / 首页汇总
    app::api::register_device_routes(server, ctx);
    app::api::register_alarm_routes(server, ctx);
    app::api::register_camera_routes(server, ctx);
    app::api::register_dashboard_routes(server, ctx);
    // 阶段 3：Redis 补录消费者
    // 阶段 4：检测框 / 截图 / 指标
    app::api::register_detection_routes(server, ctx);
    app::api::register_metrics_routes(server, ctx);
    app::api::register_snapshot_routes(server, ctx);
    app::api::register_analysis_routes(server, ctx);
    app::api::register_stream_routes(server, ctx);
    app::api::register_annotation_routes(server, ctx);
    // 阶段 5：标注 / 导出 / 预标注代理 / ZLMediaKit

    // -----------------------------------------------------------------------
    // 6. 监听
    // -----------------------------------------------------------------------
    // 先自己检查端口，再交给 httplib。理由见 is_port_in_use 的注释：
    // httplib 开了 SO_REUSEPORT，直接 listen 的话端口被占也不会失败，
    // 而是变成两个实例共享端口 —— 那是比"起不来"严重得多的状态。
    if (is_port_in_use(config.bind_address, config.port)) {
        app::log::error("端口 " + std::to_string(config.port) +
                        " 已被占用，拒绝启动（避免两个实例共享同一端口）。");
        app::log::error("查看占用者：ss -lntp | grep :" + std::to_string(config.port));
        return 1;
    }

    g_server.store(&server);

    app::log::info("开始监听 " + config.bind_address + ":" + std::to_string(config.port) +
                   "（HTTP 线程 " + std::to_string(http_threads) + "）");
    app::log::info("健康检查: http://127.0.0.1:" + std::to_string(config.port) + "/health");

    // listen() 阻塞直到 stop()。返回值 false 表示绑定失败（端口被占用等），
    // 这种"假启动"必须显式报错退出 —— run.sh 的端口预检也依赖非 0 退出码。
    const bool ok = server.listen(config.bind_address.c_str(), config.port);
    g_server.store(nullptr);

    // 关闭外部连接。顺序是**消费者先、发布器后**：
    // 消费者在补录成功后会调 publish_alarm，反过来先关发布器的话，
    // 最后几条补录告警就发不出去了。
    consumer.stop();
    publisher.stop();

    if (!ok) {
        app::log::error("监听失败：无法绑定 " + config.bind_address + ":" +
                        std::to_string(config.port) +
                        "（端口可能已被占用）。可用 ss -lntp 查看占用者。");
        return 1;
    }

    if (g_shutting_down.load()) {
        app::log::info("收到停止信号，已优雅退出");
    } else {
        app::log::info("服务已停止");
    }
    return 0;
}
