#pragma once
//   记录 → JSON 序列化（对应 Python 版的 app/schemas/*.py）
//
// ============================================================================
// 字段顺序为什么必须和 Python 版一致
// ============================================================================
// Pydantic 的输出顺序 = 模型里字段的**声明顺序**。迁移验收要拿两版的响应体
// 做 diff，顺序一致时 diff 是干净的；不一致的话每行都在动，等于没法比。
// 所以下面每个 to_json 的插入顺序都严格照着 schemas/*.py 的声明顺序写，
// 并在注释里标出对应的 Python 模型。
//
// ============================================================================
// ⚠️ 一处【有意】与 Python 不同的地方
// ============================================================================
// Camera.location / Camera.ip / Camera.status / Alarm.message 在 Python 里是
// **非 Optional** 的 str（`Field(default="")`），而数据库列允许 NULL。
// 一旦库里真出现 NULL，Python 的 Camera.model_validate(record) 会抛
// ValidationError → 接口返回 500。
//
// C++ 这边选择**容错**：NULL 读作空字符串。
// 理由：实测现有数据里这些列**没有一个 NULL**（两版行为完全一致），
// 而"NULL 就 500"在任何场景下都不算一个有价值的行为。
// 这条差异已记录在 docs/backend-cpp-migration.md，不是遗漏。

#include <cstdint>
#include <optional>
#include <string>

#include "http_util.hpp"

namespace app::models {

// ---------------------------------------------------------------------------
// cameras 表的一行（app/models/camera.py）
// ---------------------------------------------------------------------------
struct CameraRow {
    std::int64_t id = 0;
    std::string camera_id;
    std::string name;
    std::string location;
    std::string ip;
    std::string status;
    std::optional<std::string> created_at;
    std::optional<std::string> updated_at;
};

// ---------------------------------------------------------------------------
// alarms 表的一行（app/models/alarm.py）
// ---------------------------------------------------------------------------
struct AlarmRow {
    std::int64_t id = 0;
    std::string camera_id;
    std::string type;
    std::string message;
    std::optional<double> confidence;
    std::optional<std::string> timestamp;
};

// ---------------------------------------------------------------------------
// 时间格式转换
// ---------------------------------------------------------------------------

// "2026-09-20 06:30:00" → "2026-09-20T06:30:00"
//
// ⚠️ **刻意不补 Z**，这是为了与 Python 版严格一致：
//       Python 的 response_model 走 pydantic 序列化 naive datetime，
//       输出就是不带时区的 ISO（`datetime.isoformat()`）。
// 这与 MQTT payload 的处理**不同** —— 那边后端主动补了 Z
// （见 mqtt_publisher 的 _iso_utc_z 对应实现）。
// 前端因此会把这几个接口的时间按本地时区解析，比真实时间差一个时区。
// 这是 Python 版**既有的 bug**（docs/mqtt-redis.md 已记录），
// 本次迁移的原则是"原封不动"，所以这里如实复刻，不顺手改掉 ——
// 否则切换后前端显示会突然变化，反而像是 C++ 版引入了回归。
std::string iso_without_zone(const std::optional<std::string>& value);

// 把上报方给的 ISO8601 时间统一成 MySQL 的 naive UTC "YYYY-MM-DD HH:MM:SS"。
//
// 需要真正做时区换算，不能只做字符串裁剪：
//   "2026-09-20T06:30:00+00:00" → "2026-09-20 06:30:00"
//   "2026-09-20T14:30:00+08:00" → "2026-09-20 06:30:00"   ← 必须换算
//   "2026-09-20T06:30:00Z"      → "2026-09-20 06:30:00"
//   "2026-09-20T06:30:00"       → "2026-09-20 06:30:00"   （无时区按 UTC）
//
// 对应 Python 版的 to_naive_utc()。解析失败返回 nullopt，由调用方决定
// 是报 422 还是退回当前时间。
std::optional<std::string> parse_iso_to_naive_utc(const std::string& text);

// 当前 UTC 时间，格式同上。对应 Python 的 datetime.utcnow()。
std::string utc_now_string();

// ---------------------------------------------------------------------------
// 序列化（字段顺序 = Python schemas 的声明顺序）
// ---------------------------------------------------------------------------
// Camera: camera_id, name, location, ip, status, id, created_at, updated_at
http::Json camera_to_json(const CameraRow& row);

// Alarm: camera_id, type, message, confidence, timestamp, id
http::Json alarm_to_json(const AlarmRow& row);

}  // namespace app::models
