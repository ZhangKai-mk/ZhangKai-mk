#include "config.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

#include "log.hpp"

namespace app {
namespace {

// ---------------------------------------------------------------------------
// 环境变量读取。语义与 Python 版严格对齐：
//   os.getenv("X", "default")  → env_str("X", "default")
//   os.getenv("X", "") or None → env_optional（空串视作"未配置"）
// ---------------------------------------------------------------------------
std::string env_str(const char* name, const std::string& fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    return std::string(raw);
}

std::string env_optional(const char* name) {
    const char* raw = std::getenv(name);
    return raw == nullptr ? std::string() : std::string(raw);
}

bool env_flag(const char* name, bool fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    return std::string(raw) == "1";
}

int env_int(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
        log::warn(std::string("环境变量 ") + name + " 不是合法整数，改用默认值");
        return fallback;
    }
}

double env_double(const char* name, double fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return fallback;
    try {
        return std::stod(raw);
    } catch (...) {
        log::warn(std::string("环境变量 ") + name + " 不是合法数字，改用默认值");
        return fallback;
    }
}

std::vector<std::string> env_list(const char* name, const std::string& fallback,
                                  char delimiter = ',') {
    std::string raw = env_str(name, fallback);
    std::vector<std::string> out;
    std::stringstream stream(raw);
    std::string item;
    while (std::getline(stream, item, delimiter)) {
        // 去首尾空白（对应 Python 的 origin.strip()）
        const auto begin = item.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) continue;
        const auto end = item.find_last_not_of(" \t\r\n");
        out.push_back(item.substr(begin, end - begin + 1));
    }
    return out;
}

int hex_value(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

// URL 百分号解码。必须做：密码里的 '@' ':' '/' 在 URL 里一定被转义成
// %40 %3A %2F，不解码就会用错密码去连数据库，症状是"密码明明是对的却 Access denied"。
std::string percent_decode(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            const int hi = hex_value(input[i + 1]);
            const int lo = hex_value(input[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>(hi * 16 + lo));
                i += 2;
                continue;
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

bool is_directory(const std::string& path) {
    struct stat info {};
    if (::stat(path.c_str(), &info) != 0) return false;
    return S_ISDIR(info.st_mode);
}

std::string dirname_of(const std::string& path) {
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

}  // namespace

// ---------------------------------------------------------------------------
// URL 解析
// ---------------------------------------------------------------------------
bool parse_url(const std::string& url, std::string& scheme, std::string& user,
               std::string& password, std::string& host, unsigned int& port,
               std::string& path_and_query, std::string& error) {
    scheme.clear(); user.clear(); password.clear();
    host.clear(); port = 0; path_and_query.clear();

    const auto scheme_pos = url.find("://");
    if (scheme_pos == std::string::npos) {
        error = "缺少 '://'，无法识别协议";
        return false;
    }
    scheme = url.substr(0, scheme_pos);
    std::string rest = url.substr(scheme_pos + 3);

    // authority 到第一个 '/' 或 '?' 为止
    const auto auth_end = rest.find_first_of("/?");
    std::string authority = (auth_end == std::string::npos) ? rest : rest.substr(0, auth_end);
    path_and_query = (auth_end == std::string::npos) ? std::string() : rest.substr(auth_end);

    // userinfo 用**最后一个** '@' 切分：密码里未转义的 '@' 也能容错
    const auto at = authority.rfind('@');
    std::string host_port = authority;
    if (at != std::string::npos) {
        const std::string userinfo = authority.substr(0, at);
        host_port = authority.substr(at + 1);
        const auto colon = userinfo.find(':');
        if (colon == std::string::npos) {
            user = percent_decode(userinfo);
        } else {
            user = percent_decode(userinfo.substr(0, colon));
            password = percent_decode(userinfo.substr(colon + 1));
        }
    }

    // host[:port]，兼容 IPv6 的 [::1]:3307 写法
    if (!host_port.empty() && host_port.front() == '[') {
        const auto bracket = host_port.find(']');
        if (bracket == std::string::npos) {
            error = "IPv6 地址缺少 ']'";
            return false;
        }
        host = host_port.substr(1, bracket - 1);
        if (bracket + 1 < host_port.size() && host_port[bracket + 1] == ':') {
            port = static_cast<unsigned int>(std::stoul(host_port.substr(bracket + 2)));
        }
    } else {
        const auto colon = host_port.rfind(':');
        if (colon == std::string::npos) {
            host = host_port;
        } else {
            host = host_port.substr(0, colon);
            const std::string port_text = host_port.substr(colon + 1);
            if (!port_text.empty()) {
                port = static_cast<unsigned int>(std::stoul(port_text));
            }
        }
    }

    if (host.empty()) {
        error = "缺少主机名";
        return false;
    }
    return true;
}

namespace {

// 从 path_and_query 里取 ?key=value
std::string query_param(const std::string& path_and_query, const std::string& key) {
    const auto q = path_and_query.find('?');
    if (q == std::string::npos) return {};
    std::stringstream stream(path_and_query.substr(q + 1));
    std::string pair;
    while (std::getline(stream, pair, '&')) {
        const auto eq = pair.find('=');
        if (eq == std::string::npos) continue;
        if (pair.substr(0, eq) == key) return pair.substr(eq + 1);
    }
    return {};
}

// 探测项目根目录。
// C++ 没有 Python 的 __file__，所以用"从当前工作目录向上找标记目录"的办法：
// 同时存在 ai-service 与 backend 的那一层就是项目根。
// 找不到时给出明确指引，而不是静默用一个错路径 ——
// 数据集导出目录写错地方，是 Python 版踩过的真实坑。
std::string detect_project_root() {
    const std::string override_root = env_optional("PROJECT_ROOT");
    if (!override_root.empty()) return override_root;

    std::string dir = env_str("PWD", ".");
    for (int depth = 0; depth < 8; ++depth) {
        if (is_directory(dir + "/ai-service") && is_directory(dir + "/backend")) {
            return dir;
        }
        const std::string parent = dirname_of(dir);
        if (parent == dir) break;
        dir = parent;
    }
    return {};
}

}  // namespace

Config load_config() {
    Config cfg;

    cfg.project_root = detect_project_root();
    if (cfg.project_root.empty()) {
        log::warn("未能探测到项目根目录（需要同时含 ai-service 与 backend）；"
                  "数据集导出等依赖项目根的路径将不可用。"
                  "可在环境变量里显式设置 PROJECT_ROOT 解决。");
        cfg.project_root = ".";
    }

    cfg.port = env_int("BACKEND_PORT", 18001);
    cfg.bind_address = env_str("BIND_ADDRESS", "0.0.0.0");

    // ---------------- 数据库 ----------------
    // 默认值与 Python 版一致，端口 3307 而不是 3306：
    // 宿主机 3306 被本地装的 mysql-server-core 占用（历史坑，见 docs/端口配置说明.md）
    cfg.database_url = env_str(
        "DATABASE_URL",
        "mysql+pymysql://industrial:industrial123@127.0.0.1:3307/industrial?charset=utf8mb4");
    {
        std::string scheme, user, password, host, path_and_query, error;
        unsigned int port = 0;
        if (parse_url(cfg.database_url, scheme, user, password, host, port, path_and_query, error)) {
            if (!user.empty())     cfg.mysql.user = user;
            if (!password.empty()) cfg.mysql.password = password;
            cfg.mysql.host = host;
            if (port != 0) cfg.mysql.port = port;
            // path 形如 /industrial?charset=utf8mb4
            std::string path = path_and_query;
            const auto q = path.find('?');
            if (q != std::string::npos) path = path.substr(0, q);
            if (!path.empty() && path.front() == '/') path.erase(0, 1);
            if (!path.empty()) cfg.mysql.database = path;
            const std::string charset = query_param(path_and_query, "charset");
            if (!charset.empty()) cfg.mysql.charset = charset;
        } else {
            log::warn("DATABASE_URL 解析失败（" + error + "），将使用默认 MySQL 连接参数");
        }
    }

    // ---------------- Redis ----------------
    // 端口 6380 而不是 6379：6379 被另一个项目的容器（visionops-redis）占用。
    // 指向它会把本项目的告警队列写进别人的库，且对方容器一停本方补录就失效。
    cfg.redis_url = env_optional("REDIS_URL");
    if (!cfg.redis_url.empty()) {
        std::string scheme, user, password, host, path_and_query, error;
        unsigned int port = 0;
        if (parse_url(cfg.redis_url, scheme, user, password, host, port, path_and_query, error)) {
            cfg.redis.host = host;
            cfg.redis.port = (port != 0) ? port : 6379;
            cfg.redis.password = password;
            if (!path_and_query.empty() && path_and_query.front() == '/') {
                const std::string db_text = path_and_query.substr(1);
                if (!db_text.empty()) {
                    try { cfg.redis.db = std::stoi(db_text); } catch (...) {}
                }
            }
            cfg.redis.url = cfg.redis_url;
        } else {
            log::warn("REDIS_URL 解析失败（" + error + "），补录队列将不可用");
            cfg.redis_url.clear();
        }
    }

    cfg.alarm_queue_key = env_str("ALARM_QUEUE_KEY", "industrial:alarm_queue");
    cfg.alarm_queue_processing_key =
        env_str("ALARM_QUEUE_PROCESSING_KEY", "industrial:alarm_queue_processing");
    cfg.alarm_queue_poll_sec = env_double("ALARM_QUEUE_POLL_SEC", 2.0);
    cfg.alarm_queue_batch = env_int("ALARM_QUEUE_BATCH", 50);

    // ---------------- MQTT ----------------
    cfg.mqtt.enabled  = env_flag("MQTT_ENABLED", true);
    cfg.mqtt.host     = env_str("MQTT_HOST", "127.0.0.1");
    cfg.mqtt.port     = env_int("MQTT_PORT", 1883);
    cfg.mqtt.username = env_optional("MQTT_USERNAME");
    cfg.mqtt.password = env_optional("MQTT_PASSWORD");
    cfg.mqtt.topic    = env_str("MQTT_TOPIC", "industrial/alarms");
    cfg.mqtt.qos      = env_int("MQTT_QOS", 1);
    // 默认 false：告警是事件流不是状态。开 retain 会让前端一连上就收到
    // 最后一条历史告警，表现为"刚打开页面就弹旧告警"。
    cfg.mqtt.retain   = env_flag("MQTT_RETAIN", false);

    // ---------------- ZLMediaKit ----------------
    cfg.zlmediakit_url = env_str("ZLMEDIAKIT_URL", "http://127.0.0.1:8080");
    while (!cfg.zlmediakit_url.empty() && cfg.zlmediakit_url.back() == '/') {
        cfg.zlmediakit_url.pop_back();
    }
    cfg.zlmediakit_secret = env_str("ZLMEDIAKIT_SECRET", "industrial-zlm-secret-2026");

    cfg.allowed_origins = env_list("ALLOWED_ORIGINS", "*");

    // ---------------- 标注 ----------------
    cfg.annotation_classes = env_list("ANNOTATION_CLASSES", "person");
    cfg.annotation_kpt_mode = env_str("ANNOTATION_KPT_MODE", "pose7");
    cfg.annotation_export_dir = env_str(
        "ANNOTATION_EXPORT_DIR",
        cfg.project_root + "/ai-service/change/data/annotations");
    // 导出目录白名单：接口允许传自定义目录，但必须落在项目内。
    // 否则一个请求就能把数据集写到 /etc 或 ~/.ssh 下（目录穿越）。
    cfg.annotation_export_roots.push_back(cfg.project_root);

    cfg.prelabel_url = env_str("PRELABEL_URL", "http://127.0.0.1:8010");
    while (!cfg.prelabel_url.empty() && cfg.prelabel_url.back() == '/') {
        cfg.prelabel_url.pop_back();
    }

    return cfg;
}

void log_config_summary(const Config& cfg) {
    log::info("-------------- 后端配置（C++ 版）--------------");
    log::info("  监听          : " + cfg.bind_address + ":" + std::to_string(cfg.port));
    log::info("  项目根        : " + cfg.project_root);
    log::info("  MySQL         : " + cfg.mysql.user + "@" + cfg.mysql.host + ":" +
              std::to_string(cfg.mysql.port) + "/" + cfg.mysql.database +
              "  charset=" + cfg.mysql.charset);
    if (cfg.redis_url.empty()) {
        log::info("  补录队列      : 未启用（未配置 REDIS_URL）");
    } else {
        log::info("  补录队列      : redis://" + cfg.redis.host + ":" +
                  std::to_string(cfg.redis.port) + "/" + std::to_string(cfg.redis.db) +
                  "  队列=" + cfg.alarm_queue_key);
    }
    if (cfg.mqtt.ready()) {
        log::info("  MQTT          : " + cfg.mqtt.host + ":" + std::to_string(cfg.mqtt.port) +
                  "  主题=" + cfg.mqtt.topic + "  QoS=" + std::to_string(cfg.mqtt.qos) +
                  "  retain=" + (cfg.mqtt.retain ? "on" : "off"));
    } else {
        log::info("  MQTT          : 未启用（" +
                  std::string(cfg.mqtt.enabled ? "缺少 MQTT_USERNAME/MQTT_PASSWORD"
                                               : "MQTT_ENABLED=0") + "）");
    }
    log::info("  预标注服务    : " + cfg.prelabel_url);
    log::info("  数据集导出到  : " + cfg.annotation_export_dir);
    log::info("----------------------------------------------");
}

}  // namespace app
