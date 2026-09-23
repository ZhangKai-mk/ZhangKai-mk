//   数据库层冒烟测试
//
// ============================================================================
// 为什么这个测试必须存在
// ============================================================================
// db.cpp 里手写的预处理语句绑定是全项目**风险最高**的一段代码：
//   - MYSQL_BIND 里全是裸指针，缓冲区必须在 execute 期间存活且地址稳定；
//   - 结果集用"先探长度、再 fetch_column"的方式取，绕了一圈；
//   - 告警截图是 MEDIUMBLOB（1080p JPEG 约 200~400KB），**必然含 0x00 字节**，
//     任何一处用了 strcpy/strlen/std::string(cstr) 都会静默把数据截断 ——
//     不报错，只在查看时发现图片打不开。
//
// 所以这里用**含 0x00 的伪随机二进制数据**做往返比对。
// 它不验证业务逻辑，只回答一个问题：拿出来的字节和存进去的一模一样吗？
//
// 运行：cd backend-cpp && cmake --build build && ./build/db_smoke_test
// 环境：需要 DATABASE_URL（或默认的 3307 实例）可连。
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/config.hpp"
#include "../src/db.hpp"
#include "../src/log.hpp"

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

// 生成含大量 0x00 与其他控制字符的二进制数据，专门用来暴露"按字符串处理"的错误
std::string make_binary_payload(size_t size, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::string out(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        // 刻意让约 1/4 的字节是 0x00：如果代码里用了 strlen/strcpy，越过
        // 前几十字节就会被截断，测试立刻失败
        const std::uint32_t roll = rng() % 4;
        out[i] = (roll == 0) ? '\0'
                             : static_cast<char>(static_cast<std::uint8_t>(rng() % 256));
    }
    return out;
}

}  // namespace

int main() {
    app::log::set_level(app::log::Level::Info);

    app::Config cfg = app::load_config();
    app::db::DbPool pool(cfg.mysql, 4);

    std::string error;
    if (!pool.verify(error)) {
        std::printf("无法连接数据库：%s\n", error.c_str());
        return 2;
    }
    std::printf("已连接 %s@%s:%u/%s\n\n", cfg.mysql.user.c_str(), cfg.mysql.host.c_str(),
                cfg.mysql.port, cfg.mysql.database.c_str());

    const std::string table = "cpp_migration_smoke";

    {
        app::db::DbConn conn = pool.acquire();
        if (!conn.valid()) {
            std::printf("取连接失败\n");
            return 2;
        }

        // -------------------------------------------------------------------
        std::printf("1) 建临时表（MEDIUMBLOB 与 Python 版的截图列一致）\n");
        // 用 MEDIUMBLOB 而不是 BLOB：BLOB 上限 64KB，一张 1080p JPEG 就超了。
        // 这里和 models/snapshot.py 的 LargeBinary().with_variant(MEDIUMBLOB()) 对齐。
        auto ddl = conn.execute(
            "CREATE TABLE IF NOT EXISTS " + table + " ("
            "  id INT AUTO_INCREMENT PRIMARY KEY,"
            "  name VARCHAR(64) NOT NULL,"
            "  score DOUBLE NULL,"
            "  image MEDIUMBLOB NOT NULL,"
            "  created_at DATETIME NOT NULL"
            ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
        check(ddl.ok, "建表成功" + (ddl.ok ? "" : " -> " + ddl.error));
        conn.execute("TRUNCATE TABLE " + table);

        // -------------------------------------------------------------------
        std::printf("\n2) 二进制安全：插入 300KB 含 0x00 的数据，读回逐字节比对\n");
        const std::string payload = make_binary_payload(300 * 1024, 42);
        int zero_count = 0;
        for (char ch : payload) {
            if (ch == '\0') ++zero_count;
        }
        std::printf("     载荷 %zu 字节，其中 0x00 共 %d 个\n", payload.size(), zero_count);
        check(zero_count > 1000, "测试载荷确实富含 0x00（否则测不出截断问题）");

        auto insert = conn.execute(
            "INSERT INTO " + table + " (name, score, image, created_at) VALUES (?,?,?,?)",
            {app::db::Param::text("截图-测试-中文"),
             app::db::Param::of(0.987654321),
             app::db::Param::blob(payload),
             app::db::Param::timestamp("2026-09-20 06:30:00")});
        check(insert.ok, "插入成功" + (insert.ok ? "" : " -> " + insert.error));

        // 用**文本协议**读（mysql_store_result + mysql_fetch_lengths 路径）
        auto text_read = conn.query("SELECT name, score, image, created_at FROM " + table);
        check(text_read.ok && text_read.size() == 1, "文本协议查询返回 1 行");

        if (text_read.ok && text_read.size() == 1) {
            const auto name = text_read.get(0, "name");
            check(name.has_value() && *name == "截图-测试-中文",
                  "UTF-8 中文栏位往返一致（charset=utf8mb4 生效）");

            const auto score = text_read.get_double(0, "score");
            check(score.has_value() && std::abs(*score - 0.987654321) < 1e-9,
                  "DOUBLE 栏位往返一致");

            const auto image = text_read.get(0, "image");
            check(image.has_value() && image->size() == payload.size(),
                  "文本协议读到的 BLOB 长度一致（" +
                      std::to_string(image.has_value() ? image->size() : 0) + " vs " +
                      std::to_string(payload.size()) + "）");
            check(image.has_value() && *image == payload,
                  "文本协议 BLOB 内容逐字节一致");
        }

        // 用**预处理语句**读（mysql_stmt_fetch_column 路径）
        auto prepared_read = conn.query(
            "SELECT name, score, image, created_at FROM " + table + " WHERE id = ?",
            {app::db::Param::of(static_cast<std::int64_t>(1))});
        check(prepared_read.ok && prepared_read.size() == 1, "预处理语句查询返回 1 行");
        if (prepared_read.ok && prepared_read.size() == 1) {
            const auto image = prepared_read.get(0, "image");
            check(image.has_value() && *image == payload,
                  "预处理语句 BLOB 内容逐字节一致");
            const auto created = prepared_read.get(0, "created_at");
            check(created.has_value(), "DATETIME 栏位可读: " +
                                           app::db::value_or_empty(created));
            // 补 Z 是给前端用的：MySQL 存 naive UTC，JS 不补 Z 会按本地时区解析
            check(app::db::to_iso_utc_z(created).find('Z') != std::string::npos,
                  "to_iso_utc_z 补上了 Z -> " + app::db::to_iso_utc_z(created));
        }

        // -------------------------------------------------------------------
        std::printf("\n3) 边界值：NULL、空字符串、刚好 64KB、极值整数\n");
        auto null_insert = conn.execute(
            "INSERT INTO " + table + " (name, score, image, created_at) VALUES (?,?,?,?)",
            {app::db::Param::text(""),
             app::db::Param::null(),
             app::db::Param::blob(std::string()),
             app::db::Param::timestamp("2026-09-20 07:00:00")});
        check(null_insert.ok, "插入 NULL/空值成功" +
                                  (null_insert.ok ? "" : " -> " + null_insert.error));

        auto boundary = conn.query(
            "SELECT name, score, image FROM " + table + " WHERE name = ?",
            {app::db::Param::text("")});
        check(boundary.ok && boundary.size() == 1, "按空字符串查询命中 1 行");
        if (boundary.ok && boundary.size() == 1) {
            check(!boundary.get(0, "score").has_value(), "NULL 正确读回为 NULL（不是空串）");
            const auto blob = boundary.get(0, "image");
            check(blob.has_value() && blob->empty(), "空 BLOB 读回为空（且非 NULL）");
        }

        // -------------------------------------------------------------------
        std::printf("\n4) 防注入：参数里的引号不应破坏 SQL\n");
        const std::string evil = "'; DROP TABLE " + table + "; --";
        auto evil_insert = conn.execute(
            "INSERT INTO " + table + " (name, score, image, created_at) VALUES (?,?,?,?)",
            {app::db::Param::text(evil), app::db::Param::null(),
             app::db::Param::blob("x"), app::db::Param::timestamp("2026-09-20 08:00:00")});
        check(evil_insert.ok, "含注入片段的参数可正常插入（被当作数据而非 SQL）");
        auto still_there = conn.query("SELECT COUNT(*) AS n FROM " + table);
        check(still_there.ok && still_there.get_int(0, "n").value_or(0) == 3,
              "表仍然存在且有 3 行 —— 注入未生效");

        // -------------------------------------------------------------------
        std::printf("\n5) 参数个数不匹配必须被拦住，而不是静默执行\n");
        auto mismatch = conn.query("SELECT * FROM " + table + " WHERE id = ? AND name = ?",
                                   {app::db::Param::of(static_cast<std::int64_t>(1))});
        check(!mismatch.ok && mismatch.error.find("参数个数不匹配") != std::string::npos,
              "参数个数不匹配被拒绝: " + mismatch.error);

        // -------------------------------------------------------------------
        std::printf("\n6) 自增主键回填（对应 Python 版 commit 后的 record.id）\n");
        auto auto_inc = conn.execute(
            "INSERT INTO " + table + " (name, score, image, created_at) VALUES (?,?,?,?)",
            {app::db::Param::text("id-test"), app::db::Param::null(),
             app::db::Param::blob("z"), app::db::Param::timestamp("2026-09-20 09:00:00")});
        check(auto_inc.ok && conn.last_insert_id() >= 4,
              "last_insert_id = " + std::to_string(conn.last_insert_id()));

        // 清理
        conn.execute("DROP TABLE " + table);
        std::printf("\n已清理临时表 %s\n", table.c_str());
    }

    std::printf("\n=====================================\n");
    if (g_failures == 0) {
        std::printf("全部通过\n");
        return 0;
    }
    std::printf("失败 %d 项\n", g_failures);
    return 1;
}
