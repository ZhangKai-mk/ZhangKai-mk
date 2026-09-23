#include "json_models.hpp"

#include <cstdio>
#include <ctime>

namespace app::models {
namespace {

// MySQL 的 DATETIME 文本形式，也是我们输出的形式
constexpr const char* kSqlFormat = "%Y-%m-%d %H:%M:%S";

std::string format_tm_utc(const std::tm& tm_value) {
    char buffer[32] = {};
    if (std::strftime(buffer, sizeof(buffer), kSqlFormat, &tm_value) == 0) {
        return {};
    }
    return std::string(buffer);
}

}  // namespace

std::string iso_without_zone(const std::optional<std::string>& value) {
    if (!value.has_value() || value->empty()) return {};
    std::string text = *value;
    // "2026-09-20 06:30:00" → "2026-09-20T06:30:00"
    // 已经是 ISO 形式（含 T）就原样返回，避免二次处理
    if (text.find('T') == std::string::npos) {
        const auto space = text.find(' ');
        if (space != std::string::npos) text[space] = 'T';
    }
    return text;
}

std::optional<std::string> parse_iso_to_naive_utc(const std::string& text) {
    if (text.empty()) return std::nullopt;

    std::string input = text;
    // 去掉结尾的 'Z'（UTC 标记），其余按无时区处理
    if (!input.empty() && (input.back() == 'Z' || input.back() == 'z')) {
        input.pop_back();
    }

    // 分离时区偏移：从位置 10 之后找 '+' 或 '-'（位置 10 是日期里的那个 '-'）
    int offset_seconds = 0;
    bool has_offset = false;
    if (input.size() > 10) {
        const auto plus = input.find('+', 10);
        const auto minus = input.find('-', 10);
        if (plus != std::string::npos || minus != std::string::npos) {
            const bool is_plus = (plus != std::string::npos) &&
                                 (minus == std::string::npos || plus < minus);
            const auto pos = is_plus ? plus : minus;
            std::string zone = input.substr(pos);  // 形如 "+08:00" / "-0500"
            input = input.substr(0, pos);
            if (zone.size() >= 2) {
                const int sign = (zone[0] == '-') ? -1 : 1;
                int hours = 0;
                int minutes = 0;
                try {
                    hours = std::stoi(zone.substr(1, 2));
                    if (zone.size() >= 5) {
                        const std::string tail = zone.substr(zone.size() >= 6 ? 4 : 3);
                        minutes = std::stoi(tail.substr(0, 2));
                    }
                } catch (...) {
                    return std::nullopt;
                }
                offset_seconds = sign * (hours * 3600 + minutes * 60);
                has_offset = true;
            }
        }
    }

    // 截掉小数秒（MySQL DATETIME 未声明精度，存不进小数部分）
    const auto dot = input.find('.');
    if (dot != std::string::npos) {
        const auto end = input.find_first_of("+-Zz", dot);
        if (end == std::string::npos) {
            input = input.substr(0, dot);
        } else {
            input = input.substr(0, dot) + input.substr(end);
        }
    }

    // 把 'T' 统一成空格，然后用 sscanf 严格解析
    for (char& ch : input) {
        if (ch == 'T' || ch == 't') ch = ' ';
    }

    int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
    const int matched = std::sscanf(input.c_str(), "%d-%d-%d %d:%d:%d",
                                    &year, &month, &day, &hour, &minute, &second);
    if (matched != 6) {
        // 也接受纯日期 "2026-09-20"（3 段），时间补 00:00:00
        if (matched == 3) {
            hour = minute = second = 0;
        } else {
            return std::nullopt;
        }
    }
    if (month < 1 || month > 12 || day < 1 || day > 31) return std::nullopt;

    std::tm tm_value{};
    tm_value.tm_year = year - 1900;
    tm_value.tm_mon = month - 1;
    tm_value.tm_mday = day;
    tm_value.tm_hour = hour;
    tm_value.tm_min = minute;
    tm_value.tm_sec = second;

    // 先把解析出的字段当作 UTC 求 epoch，再减去偏移量。
    // 用 timegm 而不是 mktime：mktime 按**本地时区**解释 tm，
    // 会让结果随机器时区变化 —— 那正是 Python 版踩过的"差一个时区"的坑。
    std::time_t epoch = ::timegm(&tm_value);

    // 再做一次往返校验：sscanf 会把 "2026-13-45 99:99:99" 也解析成数字，
    // timegm 会把它规范化成另一个日期而**不报错**。往返比对能拦住这类脏输入。
    if (!has_offset) {
        std::tm check{};
        ::gmtime_r(&epoch, &check);
        if (check.tm_year != tm_value.tm_year || check.tm_mon != tm_value.tm_mon ||
            check.tm_mday != tm_value.tm_mday || check.tm_hour != tm_value.tm_hour ||
            check.tm_min != tm_value.tm_min || check.tm_sec != tm_value.tm_sec) {
            return std::nullopt;
        }
    }

    epoch -= offset_seconds;

    std::tm utc{};
    ::gmtime_r(&epoch, &utc);
    return format_tm_utc(utc);
}

std::string utc_now_string() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
    ::gmtime_r(&now, &utc);
    return format_tm_utc(utc);
}

// ---------------------------------------------------------------------------
http::Json camera_to_json(const CameraRow& row) {
    // 顺序 = CameraBase(camera_id, name, location, ip, status) + Camera(id, created_at, updated_at)
    http::Json out;
    out["camera_id"] = row.camera_id;
    out["name"] = row.name;
    out["location"] = row.location;
    out["ip"] = row.ip;
    out["status"] = row.status;
    out["id"] = row.id;
    // created_at / updated_at 是 Optional，NULL 输出 JSON null（与 pydantic 一致）
    if (row.created_at.has_value()) {
        out["created_at"] = iso_without_zone(row.created_at);
    } else {
        out["created_at"] = nullptr;
    }
    if (row.updated_at.has_value()) {
        out["updated_at"] = iso_without_zone(row.updated_at);
    } else {
        out["updated_at"] = nullptr;
    }
    return out;
}

http::Json alarm_to_json(const AlarmRow& row) {
    // 顺序 = AlarmBase(camera_id, type, message, confidence, timestamp) + Alarm(id)
    http::Json out;
    out["camera_id"] = row.camera_id;
    out["type"] = row.type;
    out["message"] = row.message;
    if (row.confidence.has_value()) {
        out["confidence"] = *row.confidence;
    } else {
        out["confidence"] = nullptr;
    }
    if (row.timestamp.has_value()) {
        out["timestamp"] = iso_without_zone(row.timestamp);
    } else {
        out["timestamp"] = nullptr;
    }
    out["id"] = row.id;
    return out;
}

}  // namespace app::models
