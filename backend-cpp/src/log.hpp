#pragma once
//   线程安全日志 + 日志节流
//
// 为什么要自己写而不是用 printf：
//   1. **整行输出**。多线程并发 printf 会互相插入，产生半行粘连的日志
//      （Python 版踩过这个坑，用 _print_lock 解决）。这里用一把锁包住整行。
//   2. Rust/Python 版都有节流需求：摄像头永久故障、broker 认证失败这类
//      "持续失败"如果不节流，日志会在几分钟内涨到几十 MB。
//      Python 版实测：修复前 40 秒 741 行 → 修复后 14 行。

#include <mutex>
#include <string>
#include <unordered_map>

namespace app::log {

enum class Level { Debug, Info, Warn, Error };

// 从环境变量 LOG_LEVEL 读（debug/info/warn/error），默认 info
void init_from_env();

void set_level(Level level);
Level level();

void write(Level level, const std::string& message);

inline void debug(const std::string& m) { write(Level::Debug, m); }
inline void info(const std::string& m) { write(Level::Info, m); }
inline void warn(const std::string& m) { write(Level::Warn, m); }
inline void error(const std::string& m) { write(Level::Error, m); }

// 按 key 节流：同一 key 在 interval_sec 内只放行一次。
// 对应 Python 版的 _warn_throttled(key, message)。
class Throttle {
public:
    explicit Throttle(double interval_sec = 30.0) : interval_(interval_sec) {}

    // 返回 true 表示"这次应该打印"。key 通常取 "camera:error_type" 这种粒度，
    // 粒度太粗会把不同问题互相压掉，太细等于没节流。
    bool allow(const std::string& key);

private:
    double interval_;
    std::mutex mutex_;
    std::unordered_map<std::string, double> last_at_;
};

}  // namespace app::log
