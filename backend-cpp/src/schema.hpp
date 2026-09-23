#pragma once
//   建表（等价于 Python 版 app/database.py 的 init_db() → Base.metadata.create_all）
//
// 与 Python 版的行为差异（有意为之）：
//   Python 版把 create_all 放在 main.py 的 **import 期**执行（模块级调用），
//   所以"建表失败"表现为 import 失败。C++ 版放进显式的 ensure_schema()，
//   在 main 的启动流程里调用 —— 顺序看得见，也便于单独测试。
//
// 语义保持一致的几点：
//   1. **幂等**：全部是 CREATE TABLE IF NOT EXISTS，重复执行不报错；
//   2. **启动即失败**：建表失败就不让服务起来，而不是带着半个 schema 跑；
//   3. 不删不改已有表。这也是本项目"不改已存在的表结构"约定的延续
//      （加列要走迁移，不能靠 create_all 静默处理）。

#include <string>
#include <vector>

#include "db.hpp"

namespace app::schema {

// 执行内嵌的 schema.sql。成功返回 true；失败时 error 里是**具体哪一条语句**
// 以及数据库的原始报错 —— 只说"建表失败"等于把排查成本全丢给后来的人。
bool ensure_schema(db::DbPool& pool, std::string& error);

// 暴露出来给测试用：把 SQL 文本切成单条语句。
// 需要把 `--` 注释剥掉再切 —— 注释里出现分号会把语句切歪，
// 而切歪的后果是执行一段残缺 SQL，报错信息毫无指向性。
std::vector<std::string> split_statements(const std::string& sql);

}  // namespace app::schema
