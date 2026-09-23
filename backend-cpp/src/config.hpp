#pragma once
//   配置（对应 Python 版 backend/app/config.py）
//
// 设计原则与 Python 版保持一致：**环境变量是唯一入口**。
// run.sh 用 `set -a; . ai-service/.env; set +a` 加载，本程序从 getenv 读。
//
// 与 Python 版的一个实质差异：Python 用一个 DATABASE_URL 字符串
// （mysql+pymysql://user:pass@host:port/db?charset=utf8mb4），
// 而 MySQL 的 C API 要的是分开的 host/user/pass/db/port。
// 为了不破坏"配置文件是唯一入口"这条约定，这里**解析同一个 URL**
// 而不是新引入 5 个环境变量 —— 否则两端配置会漂移。

#include <string>
#include <vector>

namespace app {

struct MySqlConfig {
    std::string user = "industrial";
    std::string password = "industrial123";
    std::string host = "127.0.0.1";
    unsigned int port = 3307;
    std::string database = "industrial";
    std::string charset = "utf8mb4";
};

struct RedisConfig {
    std::string host = "127.0.0.1";
    unsigned int port = 6380;
    int db = 0;
    std::string password;
    std::string url;  // 原始 URL，供日志打印（打码后）
};

struct MqttConfig {
    bool enabled = true;
    std::string host = "127.0.0.1";
    int port = 1883;
    std::string username;
    std::string password;
    std::string topic = "industrial/alarms";
    int qos = 1;
    bool retain = false;

    // 缺用户名密码时直接判为不可用。broker 的 allow_anonymous=false，
    // 没有凭据只会刷一屏连接失败日志，不如干脆不连。
    bool ready() const { return enabled && !username.empty() && !password.empty(); }
};

struct Config {
    // ---------------- 基础 ----------------
    std::string app_name = "Industrial Monitoring Backend";
    std::string app_version = "0.5.0";
    // 项目根目录（.../project1-1）。由 main 在启动时用绝对路径探测填入，
    // 对应 Python 版的 PROJECT_ROOT = Path(__file__).resolve().parents[2]。
    // C++ 没有 __file__，改用 argv[0] + 向上找标记文件，见 detect_project_root()。
    std::string project_root;
    // 监听端口。Python 版是 18000；C++ 版**并存**在 18001，
    // 逐接口对比通过后才由 run.sh 切换（见 docs/backend-cpp-migration.md）。
    int port = 18001;
    std::string bind_address = "0.0.0.0";

    // ---------------- 数据库 ----------------
    std::string database_url;
    MySqlConfig mysql;

    // ---------------- Redis 补录队列 ----------------
    std::string redis_url;
    RedisConfig redis;
    std::string alarm_queue_key = "industrial:alarm_queue";
    std::string alarm_queue_processing_key = "industrial:alarm_queue_processing";
    double alarm_queue_poll_sec = 2.0;
    int alarm_queue_batch = 50;

    // ---------------- MQTT ----------------
    MqttConfig mqtt;

    // ---------------- ZLMediaKit ----------------
    std::string zlmediakit_url = "http://127.0.0.1:8080";
    std::string zlmediakit_secret = "industrial-zlm-secret-2026";

    // ---------------- CORS ----------------
    std::vector<std::string> allowed_origins{"*"};

    // ---------------- 标注 / 数据集导出 ----------------
    std::vector<std::string> annotation_classes{"person"};
    std::string annotation_export_dir;
    std::vector<std::string> annotation_export_roots;  // 必须是项目内，防目录穿越
    std::string annotation_kpt_mode = "pose7";

    // ---------------- 预标注服务（由 ai-service 提供）----------------
    std::string prelabel_url = "http://127.0.0.1:8010";
};

// 从环境变量装载配置（对应 Settings() 的类属性求值）
Config load_config();

// 解析 scheme://user:pass@host:port/db?query 形式的 URL。
// 解析失败返回 false，并把原因写入 error。
bool parse_url(const std::string& url, std::string& scheme, std::string& user,
               std::string& password, std::string& host, unsigned int& port,
               std::string& path_and_query, std::string& error);

// 打印配置摘要。**关键项要显式打印出来**，而不是只打"启动成功" ——
// 本项目在 ONNX 后端上吃过"请求 GPU 却静默跑 CPU"的亏，
// 配置类问题必须能一眼看出实际生效值。
void log_config_summary(const Config& cfg);

}  // namespace app
