//   实时通道测试：MQTT 报文格式 + Redis 补录处理逻辑
//
// ============================================================================
// 这个测试为什么能在**没有 broker 凭据**的情况下验证 MQTT
// ============================================================================
// 把"构造报文"和"发送报文"拆开：
//   - build_payload() 是纯函数，可以逐字段断言（含最易错的补 Z）；
//   - 发送部分的失败路径（未连接时返回 false 而不是抛异常）可以直接调。
// 真正的"前端能收到"需要 Mosquitto 账号（需 sudo），不在本测试范围内。
//
// 补录部分则能完整验证：消费者处理一条报文 → 入库 → 去重 → 丢弃畸形数据。
//
// 运行：cd backend-cpp && cmake --build build && ./build/realtime_smoke_test
// ============================================================================

#include <cstdio>
#include <string>

#include "../src/config.hpp"
#include "../src/db.hpp"
#include "../src/http_util.hpp"
#include "../src/services/alarm_queue_consumer.hpp"
#include "../src/services/mqtt_publisher.hpp"

// 测试代码在全局命名空间，而项目代码都在 app:: 下。
// 用**命名空间别名**而不是 `using namespace app`：
//   - `using app::db;` 是非法的（using 声明不能命名命名空间，只有别名或 using namespace 可以）；
//   - `using namespace app;` 会把 app::log 一起引进来，和 <cmath> 的 std::log 打架。
namespace db = app::db;
namespace services = app::services;

namespace {

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) {
        std::printf("  [ OK ] %s\n", what.c_str());
    } else {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++g_failures;
    }
}

std::string json_field(const std::string& body, const std::string& key) {
    const auto parsed = app::http::Json::parse(body, nullptr, false);
    if (parsed.is_discarded()) return "<解析失败>";
    if (!parsed.contains(key)) return "<缺字段>";
    const auto& value = parsed[key];
    if (value.is_null()) return "null";
    if (value.is_string()) return value.get<std::string>();
    return value.dump();
}

}  // namespace

int main() {
    // ⚠️ 必须关掉 stdout 缓冲。
    // 输出重定向到文件时 stdout 是**全缓冲**的，进程被 timeout 杀掉后
    // 缓冲区里的断言结果全部丢失 —— 表现成"测试挂了但一行输出都没有"，
    // 完全无法定位。这与本项目在 Python 侧踩过的
    // "print() 重定向到文件时块缓冲、tail -f 看不到日志"是同一类问题
    // （当时的对策是 PYTHONUNBUFFERED=1）。
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    app::log::set_level(app::log::Level::Warn);

    app::Config cfg = app::load_config();

    // =======================================================================
    std::printf("========== 1) MQTT 报文格式 ==========\n");
    // =======================================================================
    {
        app::mqtt::AlarmSnapshot alarm;
        alarm.id = 4242;
        alarm.camera_id = "cam_02";
        alarm.type = "sleeping";
        alarm.message = "检测到睡岗：睡姿持续 23 秒，静止 11 秒";
        alarm.confidence = 0.91;
        alarm.timestamp = "2026-09-20 06:30:00";

        const std::string payload = app::mqtt::Publisher::build_payload(alarm);
        std::printf("  payload = %s\n", payload.c_str());

        check(json_field(payload, "event") == "alarm.created", "event 字段正确");
        check(json_field(payload, "id") == "4242", "id 字段正确");
        check(json_field(payload, "camera_id") == "cam_02", "camera_id 正确");
        check(json_field(payload, "type") == "sleeping", "type 正确");
        check(json_field(payload, "confidence") == "0.91", "confidence 正确");

        // ⚠️ 最关键的一条：时间必须带 Z。
        // 后端存的是 naive UTC，JS 的 new Date("2026-09-20T06:30:00")
        // 会按**本地时区**解析 —— 东八区就差 8 小时。
        const std::string stamp = json_field(payload, "timestamp");
        check(stamp == "2026-09-20T06:30:00Z",
              "timestamp 补了 Z 且把空格换成了 T -> " + stamp);
        check(stamp.find(' ') == std::string::npos, "timestamp 里没有残留空格");

        // 中文必须原样输出，不能被转成 \uXXXX（否则 mosquitto_sub 上看不了）
        check(payload.find("检测到睡岗") != std::string::npos,
              "中文未被转义为 \\uXXXX");

        // 字段顺序与 Python 版一致，便于直接对比两版报文
        const auto order = [&payload](const std::string& a, const std::string& b) {
            return payload.find("\"" + a + "\"") < payload.find("\"" + b + "\"");
        };
        check(order("event", "id") && order("id", "camera_id") &&
                  order("camera_id", "type") && order("type", "message") &&
                  order("message", "confidence") && order("confidence", "timestamp"),
              "字段顺序与 Python 版一致（event→id→camera_id→type→message→confidence→timestamp）");

        // 时间缺失时应输出 null 而不是空串
        app::mqtt::AlarmSnapshot empty_ts = alarm;
        empty_ts.timestamp.clear();
        check(json_field(app::mqtt::Publisher::build_payload(empty_ts), "timestamp") == "null",
              "时间缺失时输出 null（与 Python 的 None 对齐）");
    }

    // =======================================================================
    std::printf("\n========== 2) MQTT 未连接时的失败路径 ==========\n");
    // =======================================================================
    {
        // 配置故意给一个不存在的用户：模拟"账号还没创建"
        app::MqttConfig bad_cfg;
        bad_cfg.enabled = true;
        bad_cfg.host = "127.0.0.1";
        bad_cfg.port = 1883;
        bad_cfg.username = "definitely_not_a_user";
        bad_cfg.password = "wrong";

        app::mqtt::Publisher publisher(bad_cfg);
        publisher.start();

        app::mqtt::AlarmSnapshot alarm;
        alarm.id = 1;
        alarm.camera_id = "cam_x";
        alarm.type = "sleeping";
        alarm.timestamp = "2026-09-20 06:30:00";

        // 核心契约：**不抛异常**，只返回 false。
        // 如果这里抛异常，调用方就会变成 500 —— 那正是"MQTT 挂了导致
        // 告警写入失败、进而被 Redis 重复补录"的根源。
        bool threw = false;
        bool result = true;
        try {
            result = publisher.publish_alarm(alarm);
        } catch (...) {
            threw = true;
        }
        check(!threw, "未连接时 publish_alarm 不抛异常");
        check(!result, "未连接时 publish_alarm 返回 false");

        const app::mqtt::Status status = publisher.status();
        check(status.failed >= 1, "失败计数已累加（failed=" +
                                      std::to_string(status.failed) + "）");
        check(!status.connected, "status().connected 为 false（如实上报）");

        publisher.stop();
        // 重复 stop 不能崩（析构里还会调一次）
        publisher.stop();
        check(true, "重复 stop 安全");
    }

    // =======================================================================
    std::printf("\n========== 3) Redis 补录处理逻辑 ==========\n");
    // =======================================================================
    db::DbPool pool(cfg.mysql, 4);
    std::string error;
    if (!pool.verify(error)) {
        std::printf("  跳过：无法连接数据库（%s）\n", error.c_str());
        return g_failures == 0 ? 0 : 1;
    }

    app::mqtt::Publisher publisher(cfg.mqtt);  // 不 start()，发布必然失败但不影响入库
    app::services::AlarmQueueConsumer consumer(cfg, pool, publisher);

    const std::string probe_camera = "cam_queue_test";

    // 先清掉上次可能残留的测试数据
    {
        db::DbConn conn = pool.acquire();
        conn.execute("DELETE FROM alarms WHERE camera_id = ?",
                     {db::Param::text(probe_camera)});
    }

    const std::string body =
        R"({"camera_id":"cam_queue_test","type":"off_duty",)"
        R"("message":"补录测试：岗位区域连续 60 秒无人","confidence":0.77,)"
        R"("timestamp":"2026-09-20T14:30:00+08:00"})";

    check(consumer.handle_raw_for_test(body), "处理成功返回 true（可以 LREM 删除）");

    {
        db::DbConn conn = pool.acquire();
        const auto rows = conn.query(
            "SELECT id, camera_id, type, message, confidence, timestamp FROM alarms"
            " WHERE camera_id = ? ORDER BY id DESC LIMIT 1",
            {db::Param::text(probe_camera)});
        check(rows.ok && rows.size() == 1, "补录后数据库里有一条记录");
        if (rows.ok && rows.size() == 1) {
            check(db::value_or_empty(rows.get(0, "type")) == "off_duty", "type 正确");
            check(db::value_or_empty(rows.get(0, "message")).find("补录测试") !=
                      std::string::npos,
                  "message 正确（中文未损坏）");
            // 关键：+08:00 的 14:30 必须换算成 UTC 06:30。
            // 只做字符串裁剪的实现会存成 14:30 —— 差 8 小时。
            const std::string stored = db::value_or_empty(rows.get(0, "timestamp"));
            check(stored == "2026-09-20 06:30:00",
                  "时区换算正确：14:30+08:00 -> UTC " + stored);
        }
    }

    // 同一条再处理一次：应被去重拦住，不产生第二条
    const auto before = consumer.status().deduplicated;
    check(consumer.handle_raw_for_test(body), "重复报文也返回 true");
    const auto after = consumer.status().deduplicated;
    check(after == before + 1, "去重计数 +1（" + std::to_string(before) + " -> " +
                                   std::to_string(after) + "）");
    {
        db::DbConn conn = pool.acquire();
        const auto rows = conn.query("SELECT COUNT(*) AS n FROM alarms WHERE camera_id = ?",
                                     {db::Param::text(probe_camera)});
        check(rows.get_int(0, "n").value_or(0) == 1,
              "数据库里仍然只有 1 条（去重生效）");
    }

    // 畸形报文必须返回 true 并被丢弃，否则会**永久阻塞队列**
    // （每轮都取到它、每轮都失败）
    const auto discarded_before = consumer.status().discarded;
    check(consumer.handle_raw_for_test("{这不是合法 JSON"), "畸形报文返回 true（可被删除）");
    check(consumer.status().discarded == discarded_before + 1, "丢弃计数 +1");

    check(consumer.handle_raw_for_test("[1,2,3]"), "JSON 数组（非对象）也返回 true");
    check(consumer.status().discarded == discarded_before + 2, "丢弃计数再 +1");

    // 缺字段的报文：camera_id/type 缺席应退化为 unknown 而不是崩溃
    check(consumer.handle_raw_for_test("{}"), "空对象不崩溃且返回 true");

    // ---------------------------------------------------------------------
    std::printf("\n========== 4) 清理 ==========\n");
    {
        db::DbConn conn = pool.acquire();
        conn.execute("DELETE FROM alarms WHERE camera_id = ?",
                     {db::Param::text(probe_camera)});
        conn.execute("DELETE FROM alarms WHERE camera_id = ?",
                     {db::Param::text("unknown")});
    }
    std::printf("  已删除测试产生的告警记录\n");

    std::printf("\n=====================================\n");
    if (g_failures == 0) {
        std::printf("全部通过\n");
        return 0;
    }
    std::printf("失败 %d 项\n", g_failures);
    return 1;
}
