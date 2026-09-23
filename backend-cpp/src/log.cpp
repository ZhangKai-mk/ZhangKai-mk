#include "log.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>

namespace app::log {
namespace {

std::mutex g_mutex;
Level g_level = Level::Info;

const char* level_tag(Level level) {
    switch (level) {
        case Level::Debug: return "DBG";
        case Level::Info:  return "INF";
        case Level::Warn:  return "WRN";
        case Level::Error: return "ERR";
    }
    return "???";
}

}  // namespace

void init_from_env() {
    const char* raw = std::getenv("LOG_LEVEL");
    if (raw == nullptr) return;
    std::string value(raw);
    for (auto& ch : value) ch = static_cast<char>(::tolower(ch));
    if (value == "debug")      g_level = Level::Debug;
    else if (value == "warn")  g_level = Level::Warn;
    else if (value == "error") g_level = Level::Error;
    else                       g_level = Level::Info;
}

void set_level(Level level) { g_level = level; }
Level level() { return g_level; }

void write(Level lvl, const std::string& message) {
    if (lvl < g_level) return;

    // 时间戳用本地时间 + 毫秒。日志是给人看的，用 UTC 会让现场排查多一步心算。
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&tt, &tm_buf);

    char stamp[32];
    std::snprintf(stamp, sizeof(stamp), "%02d:%02d:%02d.%03d",
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
                  static_cast<int>(ms.count()));

    // 整行在锁内拼好后一次性输出 —— 这是"不粘连"的关键
    {
        std::lock_guard<std::mutex> guard(g_mutex);
        std::fprintf(lvl >= Level::Warn ? stderr : stdout, "[%s] %s %s\n",
                     stamp, level_tag(lvl), message.c_str());
        std::fflush(lvl >= Level::Warn ? stderr : stdout);
    }
}

bool Throttle::allow(const std::string& key) {
    using namespace std::chrono;
    const double now = duration_cast<duration<double>>(
                           steady_clock::now().time_since_epoch()).count();

    std::lock_guard<std::mutex> guard(mutex_);
    auto it = last_at_.find(key);
    if (it != last_at_.end() && now - it->second < interval_) {
        return false;
    }
    last_at_[key] = now;
    return true;
}

}  // namespace app::log
