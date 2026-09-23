#pragma once
//   MySQL 连接池（替代 Python 版的 SQLAlchemy engine + SessionLocal）
//
// ============================================================================
// 为什么要自己写连接池，而不是每个请求新建连接
// ============================================================================
// MySQL 建连接要 TCP 握手 + 认证（caching_sha2_password 还要做 RSA 交换），
// 实测开销远大于一次简单查询。而本后端的检测框上报是高频调用
// （5 路 × 4fps ≈ 20 次/秒），每请求新建连接会直接压垮数据库。
//
// Python 版靠 SQLAlchemy 的 pool_pre_ping + pool_recycle 解决"长时间空闲后
// 连接被 MySQL 单方面断开"的问题（默认 wait_timeout=8h，不加会抛
// "MySQL server has gone away"）。C++ 这边用同样的办法：**取出连接前 ping 一次**，
// 失败就重连，而不是把这个错误抛给业务层。
//
// ============================================================================
// 为什么参数要分两种接口
// ============================================================================
//   query/execute(sql)                  —— 纯 SQL，用于没有外部输入的语句
//   query/execute(sql, {params...})     —— 预处理语句，用于任何带外部输入的场景
//
// 两种情况都必须走预处理，原因有两个，而且第二个更隐蔽：
//   1. SQL 注入（如 camera_id 里塞 ' OR 1=1 --）；
//   2. **二进制安全**。告警截图是 MEDIUMBLOB（1920x1080 JPEG 约 200~400KB），
//      里面必然含 0x00 字节。用字符串拼接 SQL 时，值会在第一个 0x00 处被截断，
//      存进去的图片是坏的 —— 而且不会报错，只在查看时发现图片打不开。
//      预处理语句带长度信息，天然二进制安全。

#include <mysql/mysql.h>

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "config.hpp"

namespace app::db {

// ---------------------------------------------------------------------------
// 预处理参数。用 variant 风格的标签联合，避免引入 std::variant 的模板膨胀
// ---------------------------------------------------------------------------
struct Param {
    enum class Kind { Null, Int, UInt, Double, Text, Blob, Timestamp };

    Kind kind = Kind::Null;
    std::int64_t int_value = 0;
    std::uint64_t uint_value = 0;
    double double_value = 0.0;
    std::string bytes;  // Text/Blob/Timestamp 共用；二进制安全

    static Param null() { return Param{}; }
    static Param of(std::int64_t v) { Param p; p.kind = Kind::Int; p.int_value = v; return p; }
    static Param of(std::uint64_t v) { Param p; p.kind = Kind::UInt; p.uint_value = v; return p; }
    static Param of(double v) { Param p; p.kind = Kind::Double; p.double_value = v; return p; }
    static Param text(std::string v) { Param p; p.kind = Kind::Text; p.bytes = std::move(v); return p; }
    static Param blob(std::string v) { Param p; p.kind = Kind::Blob; p.bytes = std::move(v); return p; }
    // 时间统一用 'YYYY-MM-DD HH:MM:SS' 文本形式传给 MySQL。
    // 这样不需要处理 MYSQL_TIME 结构，也不会因为时区标记导致整体偏移
    // （Python 版在这一点上踩过：aware datetime 直接塞 naive 列会差一个时区）。
    static Param timestamp(std::string v) { Param p; p.kind = Kind::Timestamp; p.bytes = std::move(v); return p; }
};

// 一行数据。用 optional<string> 表示 NULL，字符串本身二进制安全。
using Row = std::vector<std::optional<std::string>>;

struct Result {
    std::vector<std::string> columns;
    std::vector<Row> rows;
    // INSERT/UPDATE/DELETE 的受影响行数。
    // ⚠️ 用它判断"删掉了没有"要注意语义：MySQL 默认对**值未改变的 UPDATE**
    // 返回 0（除非连接开了 CLIENT_FOUND_ROWS）。所以判断记录是否存在
    // 应该先 SELECT 一次，而不是依赖 UPDATE 的 affected_rows。
    std::int64_t affected_rows = 0;
    bool ok = true;
    std::string error;

    // 取第 row 行第 name 列。列名不存在或值为 NULL 时返回空 optional。
    // 注意：列名的大小写按 MySQL 返回的原样匹配。
    std::optional<std::string> get(size_t row, const std::string& name) const;
    std::optional<std::int64_t> get_int(size_t row, const std::string& name) const;
    std::optional<double> get_double(size_t row, const std::string& name) const;
    size_t size() const { return rows.size(); }
};

class DbPool;

// ---------------------------------------------------------------------------
// RAII 连接句柄。析构时自动归还给池。
// ---------------------------------------------------------------------------
class DbConn {
public:
    DbConn() = default;
    ~DbConn();
    DbConn(const DbConn&) = delete;
    DbConn& operator=(const DbConn&) = delete;
    DbConn(DbConn&& other) noexcept;
    DbConn& operator=(DbConn&& other) noexcept;

    bool valid() const { return mysql_ != nullptr; }

    Result query(const std::string& sql);
    Result query(const std::string& sql, const std::vector<Param>& params);

    // 返回受影响行数；-1 表示失败（错误信息放 Result::error，或看 last_error()）
    Result execute(const std::string& sql);
    Result execute(const std::string& sql, const std::vector<Param>& params);

    // 最后一个自增 id（对应 Python 版 commit 后的 record.id）
    std::uint64_t last_insert_id() const;

    const std::string& last_error() const { return last_error_; }

private:
    friend class DbPool;
    DbConn(MYSQL* raw, DbPool* owner) : mysql_(raw), owner_(owner) {}

    void reset(MYSQL* raw, DbPool* owner);
    MYSQL* release();

    MYSQL* mysql_ = nullptr;
    DbPool* owner_ = nullptr;
    std::string last_error_;
};

// ---------------------------------------------------------------------------
class DbPool {
public:
    explicit DbPool(const MySqlConfig& cfg, size_t max_connections = 8);
    ~DbPool();
    DbPool(const DbPool&) = delete;
    DbPool& operator=(const DbPool&) = delete;

    // 取一个可用连接。池满时阻塞等待（避免请求洪峰把数据库连接数打爆）。
    // 返回的句柄即使 valid()==false 也要正常析构。
    DbConn acquire();

    // 启动自检：能否连上。失败返回 false 并给出原因。
    // 不做静默重试 —— 启动时连不上数据库必须立刻让人知道，
    // 否则会退化成"服务看着正常、所有接口 500"。
    bool verify(std::string& error);

    const MySqlConfig& config() const { return cfg_; }

private:
    friend class DbConn;
    MYSQL* create_connection(std::string& error);
    void give_back(MYSQL* raw);
    void destroy(MYSQL* raw);

    MySqlConfig cfg_;
    size_t max_connections_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<MYSQL*> idle_;
    size_t total_ = 0;
};

// 把 std::optional<std::string> 当成 UTF-8 文本输出（JSON 序列化用）。
// NULL 返回空字符串 —— 与 Python 版 pydantic 的 Optional 行为对齐（None → null
// 由调用方决定，这里只负责给值）。
std::string value_or_empty(const std::optional<std::string>& value);

// 把 'YYYY-MM-DD HH:MM:SS' 转成前端能正确解析的 ISO8601 UTC（带 Z）。
// ⚠️ 这个 Z 不是可选的：MySQL 里存的是 naive UTC，而 JS 的
// new Date("2026-09-20 10:00:00") 会按**本地时区**解析，东八区就差 8 小时。
// Python 版在 MQTT payload 里补了 Z（_iso_utc_z），这里保持一致。
std::string to_iso_utc_z(const std::optional<std::string>& value);

}  // namespace app::db
