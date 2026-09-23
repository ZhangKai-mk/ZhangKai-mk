#include "alarm_service.hpp"

#include <cstdio>
#include <ctime>

#include "log.hpp"

namespace app::services {
namespace {

constexpr const char* kSelectColumns =
    "id, camera_id, type, message, confidence, timestamp";

models::AlarmRow row_to_alarm(const db::Result& result, size_t index) {
    models::AlarmRow row;
    row.id = result.get_int(index, "id").value_or(0);
    row.camera_id = db::value_or_empty(result.get(index, "camera_id"));
    row.type = db::value_or_empty(result.get(index, "type"));
    // message 列可空，而 Python 的 Alarm.message 是非 Optional 的 str。
    // 与 camera 的处理保持一致：NULL 读作空串（详见 json_models.hpp 的说明）。
    row.message = db::value_or_empty(result.get(index, "message"));
    row.confidence = result.get_double(index, "confidence");
    row.timestamp = result.get(index, "timestamp");
    return row;
}

// 在 naive UTC 文本时间上加减秒数，结果仍是 "YYYY-MM-DD HH:MM:SS"。
// 用来算去重窗口的上下界。
std::string shift_seconds(const std::string& naive_utc, double delta_seconds) {
    std::tm tm_value{};
    int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
    if (std::sscanf(naive_utc.c_str(), "%d-%d-%d %d:%d:%d", &year, &month, &day,
                    &hour, &minute, &second) != 6) {
        return naive_utc;
    }
    tm_value.tm_year = year - 1900;
    tm_value.tm_mon = month - 1;
    tm_value.tm_mday = day;
    tm_value.tm_hour = hour;
    tm_value.tm_min = minute;
    tm_value.tm_sec = second;

    std::time_t epoch = ::timegm(&tm_value);
    epoch += static_cast<std::time_t>(delta_seconds);
    std::tm shifted{};
    ::gmtime_r(&epoch, &shifted);

    char buffer[32] = {};
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &shifted);
    return std::string(buffer);
}

}  // namespace

std::optional<models::AlarmRow> AlarmService::create(
    const std::string& camera_id, const std::string& type, const std::string& message,
    const std::optional<double>& confidence,
    const std::optional<std::string>& timestamp_iso, std::string& error) {
    // 与 Python 的 `float(confidence) if confidence is not None else 0.0` 一致：
    // 未提供时写 0.0 而不是 NULL。这一点必须对齐，否则前端会看到
    // 一边是 0 一边是 null，而且按 confidence 排序/过滤的结果会不同。
    const double conf = confidence.value_or(0.0);

    std::string when;
    if (timestamp_iso.has_value() && !timestamp_iso->empty()) {
        const auto parsed = models::parse_iso_to_naive_utc(*timestamp_iso);
        if (parsed.has_value()) {
            when = *parsed;
        } else {
            // 解析不了就退回当前时间，而不是报错。
            // 理由：告警数据本身是有效的，只是时间字段格式不对；
            // 为了一个格式问题丢掉整条告警，对安防系统来说是更差的选择。
            // 但要**留下日志**，否则这个格式问题会永远静默存在。
            log::warn("告警 timestamp 无法解析（" + *timestamp_iso +
                      "），已回退为当前 UTC 时间");
            when = models::utc_now_string();
        }
    } else {
        when = models::utc_now_string();
    }

    const db::Result inserted = db_.execute(
        "INSERT INTO alarms (camera_id, type, message, confidence, timestamp) VALUES (?,?,?,?,?)",
        {db::Param::text(camera_id), db::Param::text(type), db::Param::text(message),
         db::Param::of(conf), db::Param::timestamp(when)});
    if (!inserted.ok) {
        error = inserted.error;
        return std::nullopt;
    }

    // 用 last_insert_id 精确取回刚插入的那一行。
    // 不用"按 camera_id+timestamp 查最新一条"：同一秒内可能有两条不同类型的告警，
    // 那样会取错行。
    const std::uint64_t new_id = db_.last_insert_id();
    return get(static_cast<std::int64_t>(new_id), error);
}

std::optional<models::AlarmRow> AlarmService::find_recent_duplicate(
    const std::string& camera_id, const std::string& type,
    const std::string& when_naive_utc, double window_seconds, std::string& error) {
    const std::string lower = shift_seconds(when_naive_utc, -window_seconds);
    const std::string upper = shift_seconds(when_naive_utc, window_seconds);

    const db::Result result = db_.query(
        std::string("SELECT ") + kSelectColumns +
            " FROM alarms WHERE camera_id = ? AND type = ?"
            " AND timestamp >= ? AND timestamp <= ?"
            " ORDER BY timestamp DESC LIMIT 1",
        {db::Param::text(camera_id), db::Param::text(type),
         db::Param::timestamp(lower), db::Param::timestamp(upper)});
    if (!result.ok) {
        error = result.error;
        return std::nullopt;
    }
    if (result.size() == 0) return std::nullopt;
    return row_to_alarm(result, 0);
}

std::vector<models::AlarmRow> AlarmService::list(int limit, std::string& error) {
    std::vector<models::AlarmRow> out;
    if (limit <= 0) return out;

    const db::Result result = db_.query(
        std::string("SELECT ") + kSelectColumns +
            " FROM alarms ORDER BY timestamp DESC LIMIT ?",
        {db::Param::of(static_cast<std::int64_t>(limit))});
    if (!result.ok) {
        error = result.error;
        return out;
    }
    out.reserve(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        out.push_back(row_to_alarm(result, i));
    }
    return out;
}

std::optional<models::AlarmRow> AlarmService::get(std::int64_t alarm_id,
                                                  std::string& error) {
    const db::Result result = db_.query(
        std::string("SELECT ") + kSelectColumns + " FROM alarms WHERE id = ?",
        {db::Param::of(alarm_id)});
    if (!result.ok) {
        error = result.error;
        return std::nullopt;
    }
    if (result.size() == 0) return std::nullopt;
    return row_to_alarm(result, 0);
}

}  // namespace app::services
