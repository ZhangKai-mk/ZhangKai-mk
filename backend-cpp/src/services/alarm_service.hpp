#pragma once
//   告警读写（对应 Python 版 app/services/alarm_service.py）
//
// 本文件还承载了两个**跨阶段的约定**，因为它们是告警写入路径的一部分：
//   1. to_naive_utc：把上报方给的 ISO 时间统一成 naive UTC。
//      HTTP 路径与 Redis 补录路径必须走同一个换算，否则会出现
//      "补录进来的告警时间比正常入库的早 8 小时"这种极难解释的现象。
//   2. find_recent_duplicate：补录去重（阶段 3 的消费者会用到）。

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "db.hpp"
#include "json_models.hpp"

namespace app::services {

class AlarmService {
public:
    explicit AlarmService(db::DbConn& conn) : db_(conn) {}

    // 写入一条告警并回读。
    //
    // `timestamp_iso` 是上报方给的 ISO8601 字符串（可能带时区）。
    // **优先采用上报方的时间**，而不是"写入这一刻"：
    //   后端宕机 10 分钟后再补录时，如果统一盖成"补录那一刻"，
    //   值班员看到的时间就变成"告警发生在后端恢复的时刻"，
    //   而真实告警时间（人是什么时候趴下的）就永久丢失了。
    // 为空或解析失败时退回当前 UTC（等价 Python 的 datetime.utcnow()）。
    std::optional<models::AlarmRow> create(const std::string& camera_id,
                                           const std::string& type,
                                           const std::string& message,
                                           const std::optional<double>& confidence,
                                           const std::optional<std::string>& timestamp_iso,
                                           std::string& error);

    // 查找时间窗内是否已存在同源告警，用于补录去重。
    //
    // 为什么需要去重：AI 服务的上报顺序是 [POST 后端] → 失败才 [写 Redis]。
    // 但"POST 成功、响应在路上丢了（超时/连接被重置）"这种情况，
    // AI 侧看到的是失败，于是同一条告警既进了 MySQL 又进了 Redis
    // → 消费者补录时就会记两次。
    //
    // 为什么 ±3 秒窗口是安全的：同类告警在每路摄像头上都有
    // ALARM_COOLDOWN_SEC（默认 60 秒）冷却，
    // 所以"同一路 + 同一类型 + 3 秒内出现两条"在正常情况下不可能发生。
    std::optional<models::AlarmRow> find_recent_duplicate(
        const std::string& camera_id, const std::string& type,
        const std::string& when_naive_utc, double window_seconds, std::string& error);

    // 对应 list_alarms(limit)：按 timestamp 降序
    std::vector<models::AlarmRow> list(int limit, std::string& error);

    std::optional<models::AlarmRow> get(std::int64_t alarm_id, std::string& error);

private:
    db::DbConn& db_;
};

}  // namespace app::services
