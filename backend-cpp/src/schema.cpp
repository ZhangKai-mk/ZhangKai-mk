#include "schema.hpp"

#include <vector>

#include "log.hpp"
#include "schema_sql.hpp"  // 由 CMake 从 sql/schema.sql 生成

namespace app::schema {

std::vector<std::string> split_statements(const std::string& sql) {
    // 第一步：剥掉 `--` 行注释。
    // 必须做，原因有两个：
    //   1. 注释里如果出现分号，会把语句切歪，执行一段残缺 SQL；
    //   2. 注释里的中文/引号可能干扰后续处理。
    // （本项目的 DDL 里没有字符串字面量，所以不用担心 `--` 出现在字符串内。）
    std::string cleaned;
    cleaned.reserve(sql.size());
    size_t line_start = 0;
    while (line_start <= sql.size()) {
        const size_t line_end = sql.find('\n', line_start);
        const std::string line =
            sql.substr(line_start, line_end == std::string::npos ? std::string::npos
                                                                : line_end - line_start);
        const auto comment = line.find("--");
        cleaned += (comment == std::string::npos) ? line : line.substr(0, comment);
        cleaned.push_back('\n');
        if (line_end == std::string::npos) break;
        line_start = line_end + 1;
    }

    // 第二步：按分号切，逐条去掉首尾空白
    std::vector<std::string> statements;
    size_t start = 0;
    while (start < cleaned.size()) {
        const size_t semi = cleaned.find(';', start);
        if (semi == std::string::npos) break;
        std::string statement = cleaned.substr(start, semi - start);
        const auto begin = statement.find_first_not_of(" \t\r\n");
        if (begin != std::string::npos) {
            const auto end = statement.find_last_not_of(" \t\r\n");
            statements.push_back(statement.substr(begin, end - begin + 1));
        }
        start = semi + 1;
    }
    return statements;
}

bool ensure_schema(db::DbPool& pool, std::string& error) {
    // kSchemaSql 定义在由 CMake 生成的同名命名空间里，
    // 所以这里直接裸写 —— 写成 schema::kSchemaSql 会解析成
    // app::schema::schema::kSchemaSql 而编译失败。
    const std::vector<std::string> statements = split_statements(kSchemaSql);
    if (statements.empty()) {
        error = "schema.sql 里没有解析出任何语句（生成的文件可能被破坏了）";
        return false;
    }

    db::DbConn conn = pool.acquire();
    if (!conn.valid()) {
        error = "取数据库连接失败，无法建表";
        return false;
    }

    for (size_t i = 0; i < statements.size(); ++i) {
        const db::Result result = conn.execute(statements[i]);
        if (!result.ok) {
            // 报错时带上语句序号和语句开头，方便直接定位到 schema.sql 的哪一段。
            // 只报数据库错误（比如 "Table already exists"）是查不出所以然的。
            error = "第 " + std::to_string(i + 1) + "/" +
                    std::to_string(statements.size()) + " 条建表语句失败: " + result.error +
                    "\n  语句片段: " + statements[i].substr(0, 120) + "...";
            return false;
        }
    }

    log::info("表结构自检通过（" + std::to_string(statements.size()) +
              " 条 CREATE TABLE IF NOT EXISTS 全部就绪）");
    return true;
}

}  // namespace app::schema
