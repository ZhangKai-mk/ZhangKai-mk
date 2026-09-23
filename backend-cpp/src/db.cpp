#include "db.hpp"

#include <cstring>
#include <memory>
#include <sstream>
#include <utility>

#include "log.hpp"

namespace app::db {
namespace {

// MySQL 的连接级超时。不设的话，网络异常时一个查询能挂住很久，
// 把请求线程和连接池一起拖死。Python 版没有显式设置，这里补上。
constexpr int kConnectTimeoutSec = 5;
constexpr int kReadTimeoutSec = 15;
constexpr int kWriteTimeoutSec = 30;  // 大 BLOB（截图）写入要给足

const char* mysql_error_of(MYSQL* raw) {
    return raw != nullptr ? mysql_error(raw) : "mysql handle is null";
}

}  // namespace

// ===========================================================================
// Result 取值辅助
// ===========================================================================
namespace {
int find_column(const Result& result, const std::string& name) {
    for (size_t i = 0; i < result.columns.size(); ++i) {
        if (result.columns[i] == name) return static_cast<int>(i);
    }
    return -1;
}
}  // namespace

std::optional<std::string> Result::get(size_t row, const std::string& name) const {
    if (row >= rows.size()) return std::nullopt;
    const int index = find_column(*this, name);
    if (index < 0) return std::nullopt;
    return rows[row][static_cast<size_t>(index)];
}

std::optional<std::int64_t> Result::get_int(size_t row, const std::string& name) const {
    const auto raw = get(row, name);
    if (!raw.has_value() || raw->empty()) return std::nullopt;
    try {
        return static_cast<std::int64_t>(std::stoll(*raw));
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<double> Result::get_double(size_t row, const std::string& name) const {
    const auto raw = get(row, name);
    if (!raw.has_value() || raw->empty()) return std::nullopt;
    try {
        return std::stod(*raw);
    } catch (...) {
        return std::nullopt;
    }
}

std::string value_or_empty(const std::optional<std::string>& value) {
    return value.has_value() ? *value : std::string();
}

std::string to_iso_utc_z(const std::optional<std::string>& value) {
    if (!value.has_value() || value->empty()) return {};
    std::string text = *value;
    // 已经是 ISO8601（含 T 或 Z）就原样返回，避免二次加工
    if (text.find('T') != std::string::npos) return text;
    const auto space = text.find(' ');
    if (space != std::string::npos) text[space] = 'T';
    return text + "Z";
}

// ===========================================================================
// DbPool
// ===========================================================================
DbPool::DbPool(const MySqlConfig& cfg, size_t max_connections)
    : cfg_(cfg), max_connections_(max_connections == 0 ? 1 : max_connections) {
    // MySQL 8 的库初始化。多线程下必须在起线程之前调用 mysql_library_init，
    // 否则首个并发连接会触发数据竞争（官方文档明确要求）。
    static std::once_flag library_init_flag;
    std::call_once(library_init_flag, []() {
        if (mysql_library_init(0, nullptr, nullptr) != 0) {
            log::error("mysql_library_init 失败");
        }
    });
}

DbPool::~DbPool() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (MYSQL* raw : idle_) destroy(raw);
    idle_.clear();
    total_ = 0;
}

MYSQL* DbPool::create_connection(std::string& error) {
    MYSQL* raw = mysql_init(nullptr);
    if (raw == nullptr) {
        error = "mysql_init 失败（内存不足）";
        return nullptr;
    }

    // 字符集必须在 connect 之前设置。设错会导致中文变 '?' 或直接报错。
    // utf8mb4 而不是 utf8：MySQL 的 "utf8" 是 3 字节的残缺实现，
    // 存不了 emoji 和部分生僻字，而 utf8mb4 才是真正的 UTF-8。
    mysql_options(raw, MYSQL_SET_CHARSET_NAME, cfg_.charset.c_str());
    mysql_options(raw, MYSQL_OPT_CONNECT_TIMEOUT, &kConnectTimeoutSec);
    mysql_options(raw, MYSQL_OPT_READ_TIMEOUT, &kReadTimeoutSec);
    mysql_options(raw, MYSQL_OPT_WRITE_TIMEOUT, &kWriteTimeoutSec);

    // MySQL 8 起 MYSQL_OPT_RECONNECT 已废弃且在 8.4 被移除。
    // 本项目改用"取出连接时 ping"的方式保证可用性（见 acquire），
    // 等价于 Python 版的 pool_pre_ping=True，且行为更可控。
    const unsigned int arg = 1;
    if (mysql_options(raw, MYSQL_OPT_COMPRESS, &arg) == 0) {
        // 压缩可选，失败不影响功能（截图 BLOB 较大，压缩有收益）
    }

    if (mysql_real_connect(raw, cfg_.host.c_str(), cfg_.user.c_str(),
                           cfg_.password.c_str(), cfg_.database.c_str(),
                           cfg_.port, nullptr, 0) == nullptr) {
        error = std::string("连接 MySQL 失败: ") + mysql_error_of(raw) +
                "（目标 " + cfg_.user + "@" + cfg_.host + ":" +
                std::to_string(cfg_.port) + "/" + cfg_.database + "）";
        mysql_close(raw);
        return nullptr;
    }
    return raw;
}

void DbPool::destroy(MYSQL* raw) {
    if (raw != nullptr) mysql_close(raw);
}

bool DbPool::verify(std::string& error) {
    MYSQL* raw = create_connection(error);
    if (raw == nullptr) return false;
    destroy(raw);
    return true;
}

DbConn DbPool::acquire() {
    MYSQL* raw = nullptr;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        // 先在空闲队列里找。ping 失败说明这条连接已被服务端断开
        // （MySQL 默认 wait_timeout=8h，长时间空闲后必然发生），直接丢弃重连。
        while (!idle_.empty()) {
            MYSQL* candidate = idle_.back();
            idle_.pop_back();
            if (mysql_ping(candidate) == 0) {
                raw = candidate;
                break;
            }
            // ping 失败：这条连接已死，销毁并释放名额，继续看下一条
            destroy(candidate);
            --total_;
        }

        if (raw == nullptr) {
            // 池未满就新建；满了则等别人归还
            while (total_ >= max_connections_) {
                cv_.wait_for(lock, std::chrono::seconds(10));
                // 唤醒后再检查一次空闲队列（可能有人刚归还又 ping 失败）
                while (!idle_.empty()) {
                    MYSQL* candidate = idle_.back();
                    idle_.pop_back();
                    if (mysql_ping(candidate) == 0) {
                        raw = candidate;
                        break;
                    }
                    destroy(candidate);
                    --total_;
                }
                if (raw != nullptr) break;
            }

            if (raw == nullptr) {
                std::string error;
                raw = create_connection(error);
                if (raw == nullptr) {
                    log::error("连接池取连接失败: " + error);
                } else {
                    ++total_;
                }
            }
        }
    }
    return DbConn(raw, this);
}

void DbPool::give_back(MYSQL* raw) {
    if (raw == nullptr) return;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        idle_.push_back(raw);
    }
    cv_.notify_one();
}

// ===========================================================================
// DbConn
// ===========================================================================
DbConn::DbConn(DbConn&& other) noexcept
    : mysql_(other.mysql_), owner_(other.owner_), last_error_(std::move(other.last_error_)) {
    other.mysql_ = nullptr;
    other.owner_ = nullptr;
}

DbConn& DbConn::operator=(DbConn&& other) noexcept {
    if (this != &other) {
        reset(other.mysql_, other.owner_);
        last_error_ = std::move(other.last_error_);
        other.mysql_ = nullptr;
        other.owner_ = nullptr;
    }
    return *this;
}

DbConn::~DbConn() { reset(nullptr, nullptr); }

void DbConn::reset(MYSQL* raw, DbPool* owner) {
    if (mysql_ != nullptr && owner_ != nullptr) {
        owner_->give_back(mysql_);
    }
    mysql_ = raw;
    owner_ = owner;
}

MYSQL* DbConn::release() {
    MYSQL* raw = mysql_;
    mysql_ = nullptr;
    owner_ = nullptr;
    return raw;
}

std::uint64_t DbConn::last_insert_id() const {
    return mysql_ != nullptr ? mysql_insert_id(mysql_) : 0;
}

// ---------------------------------------------------------------------------
// 纯 SQL（无外部输入时使用）
// ---------------------------------------------------------------------------
Result DbConn::query(const std::string& sql) {
    Result result;
    if (mysql_ == nullptr) {
        result.ok = false;
        result.error = "数据库连接不可用";
        return result;
    }
    if (mysql_real_query(mysql_, sql.c_str(), sql.size()) != 0) {
        result.ok = false;
        result.error = mysql_error_of(mysql_);
        last_error_ = result.error;
        return result;
    }
    MYSQL_RES* raw_result = mysql_store_result(mysql_);
    if (raw_result == nullptr) {
        // 语句不返回结果集时 store_result 返回 nullptr，且这不是错误
        if (mysql_field_count(mysql_) != 0) {
            result.ok = false;
            result.error = mysql_error_of(mysql_);
            last_error_ = result.error;
        }
        return result;
    }

    const unsigned int field_count = mysql_num_fields(raw_result);
    MYSQL_FIELD* fields = mysql_fetch_fields(raw_result);
    for (unsigned int i = 0; i < field_count; ++i) {
        result.columns.emplace_back(fields[i].name, fields[i].name_length);
    }

    while (MYSQL_ROW row = mysql_fetch_row(raw_result)) {
        unsigned long* lengths = mysql_fetch_lengths(raw_result);
        Row values;
        values.reserve(field_count);
        for (unsigned int i = 0; i < field_count; ++i) {
            if (row[i] == nullptr) {
                values.emplace_back(std::nullopt);
            } else {
                // ⚠️ 必须用 lengths[i] 而不是 strlen(row[i])。
                // BLOB 里含 0x00，用 strlen 会把图片截断在第一个 0 字节处 ——
                // 存进去的图是坏的，而且不报错。
                values.emplace_back(std::string(row[i], lengths[i]));
            }
        }
        result.rows.push_back(std::move(values));
    }
    mysql_free_result(raw_result);
    return result;
}

Result DbConn::execute(const std::string& sql) {
    Result result;
    if (mysql_ == nullptr) {
        result.ok = false;
        result.error = "数据库连接不可用";
        return result;
    }
    if (mysql_real_query(mysql_, sql.c_str(), sql.size()) != 0) {
        result.ok = false;
        result.error = mysql_error_of(mysql_);
        last_error_ = result.error;
        return result;
    }
    // 即使语句有结果集也要消费掉，否则连接上会残留未读数据
    if (MYSQL_RES* raw_result = mysql_store_result(mysql_)) {
        mysql_free_result(raw_result);
    }
    const my_ulonglong affected = mysql_affected_rows(mysql_);
    // mysql_affected_rows 用 (my_ulonglong)-1 表示出错
    result.affected_rows = (affected == static_cast<my_ulonglong>(-1))
                               ? -1
                               : static_cast<std::int64_t>(affected);
    return result;
}

// ---------------------------------------------------------------------------
// 预处理语句 —— 二进制安全 + 防注入
// ---------------------------------------------------------------------------
namespace {

// 绑定参数的临时存储。
// 之所以要单独开一个结构：MYSQL_BIND 里全是**裸指针**，指向的缓冲区必须在
// mysql_stmt_execute 期间保持存活且地址稳定。直接把调用方 vector 里的元素
// 地址塞进去很危险（比如 std::vector<bool> 是位压缩的，取不到地址）。
struct ParamStorage {
    std::vector<std::int64_t> ints;
    std::vector<std::uint64_t> uints;
    std::vector<double> doubles;
    std::vector<std::string> owned;
    std::vector<unsigned long> lengths;
    std::unique_ptr<bool[]> is_null;
    std::vector<MYSQL_BIND> binds;
};

void build_param_binds(const std::vector<Param>& params, ParamStorage& store) {
    const size_t n = params.size();
    store.ints.resize(n);
    store.uints.resize(n);
    store.doubles.resize(n);
    store.owned.resize(n);
    store.lengths.assign(n, 0);
    store.is_null = std::make_unique<bool[]>(n);
    store.binds.assign(n, MYSQL_BIND{});

    for (size_t i = 0; i < n; ++i) {
        const Param& param = params[i];
        MYSQL_BIND& bind = store.binds[i];
        std::memset(&bind, 0, sizeof(MYSQL_BIND));
        bind.is_null = &store.is_null[i];
        bind.length = &store.lengths[i];

        switch (param.kind) {
            case Param::Kind::Null:
                store.is_null[i] = true;
                bind.buffer_type = MYSQL_TYPE_NULL;
                break;
            case Param::Kind::Int:
                store.is_null[i] = false;
                store.ints[i] = param.int_value;
                bind.buffer_type = MYSQL_TYPE_LONGLONG;
                bind.buffer = &store.ints[i];
                bind.buffer_length = sizeof(std::int64_t);
                break;
            case Param::Kind::UInt:
                store.is_null[i] = false;
                store.uints[i] = param.uint_value;
                bind.buffer_type = MYSQL_TYPE_LONGLONG;
                bind.buffer = &store.uints[i];
                bind.buffer_length = sizeof(std::uint64_t);
                // 无符号标志必须设，否则 >2^63 的值会被当成负数
                bind.is_unsigned = true;
                break;
            case Param::Kind::Double:
                store.is_null[i] = false;
                store.doubles[i] = param.double_value;
                bind.buffer_type = MYSQL_TYPE_DOUBLE;
                bind.buffer = &store.doubles[i];
                bind.buffer_length = sizeof(double);
                break;
            case Param::Kind::Text:
            case Param::Kind::Blob:
            case Param::Kind::Timestamp:
                store.is_null[i] = false;
                // 复制一份到 store.owned，保证缓冲区在 execute 期间地址稳定
                store.owned[i] = param.bytes;
                store.lengths[i] = static_cast<unsigned long>(store.owned[i].size());
                bind.buffer_type = (param.kind == Param::Kind::Blob)
                                       ? MYSQL_TYPE_BLOB
                                       : MYSQL_TYPE_STRING;
                bind.buffer = store.owned[i].empty()
                                  ? nullptr
                                  : static_cast<void*>(store.owned[i].data());
                bind.buffer_length = store.lengths[i];
                break;
        }
    }
}

}  // namespace

Result DbConn::query(const std::string& sql, const std::vector<Param>& params) {
    Result result;
    if (mysql_ == nullptr) {
        result.ok = false;
        result.error = "数据库连接不可用";
        return result;
    }

    MYSQL_STMT* stmt = mysql_stmt_init(mysql_);
    if (stmt == nullptr) {
        result.ok = false;
        result.error = std::string("mysql_stmt_init 失败: ") + mysql_error_of(mysql_);
        last_error_ = result.error;
        return result;
    }

    // 统一的清理出口。任何一步失败都要 mysql_stmt_close，否则会泄漏语句句柄，
    // 高并发下很快耗尽服务端的 max_prepared_stmt_count。
    auto fail = [&](const std::string& message) {
        result.ok = false;
        result.error = message;
        last_error_ = message;
        mysql_stmt_close(stmt);
        return result;
    };

    if (mysql_stmt_prepare(stmt, sql.c_str(), sql.size()) != 0) {
        return fail(std::string("prepare 失败: ") + mysql_stmt_error(stmt) + " | SQL: " + sql);
    }
    if (mysql_stmt_param_count(stmt) != params.size()) {
        return fail("参数个数不匹配: SQL 需要 " +
                    std::to_string(mysql_stmt_param_count(stmt)) + " 个，实际给了 " +
                    std::to_string(params.size()) + " 个");
    }

    ParamStorage store;
    if (!params.empty()) {
        build_param_binds(params, store);
        if (mysql_stmt_bind_param(stmt, store.binds.data()) != 0) {
            return fail(std::string("bind_param 失败: ") + mysql_stmt_error(stmt));
        }
    }

    // ⚠️ 必须在 execute **之前**打开这个属性。
    // 它让 store_result 顺带算出每个结果列的**实际最大长度**（max_length），
    // 我们据此一次性分配结果缓冲区 —— 见下面取结果部分的说明。
    bool update_max_length = true;
    mysql_stmt_attr_set(stmt, STMT_ATTR_UPDATE_MAX_LENGTH, &update_max_length);

    if (mysql_stmt_execute(stmt) != 0) {
        return fail(std::string("execute 失败: ") + mysql_stmt_error(stmt));
    }

    if (mysql_stmt_store_result(stmt) != 0) {
        return fail(std::string("store_result 失败: ") + mysql_stmt_error(stmt));
    }

    // 受影响行数在关掉语句句柄之前取。
    // 对 INSERT/UPDATE/DELETE 是改动行数，对 SELECT 是返回行数（这里不依赖）。
    // 语句句柄在函数末尾就 mysql_stmt_close 了，所以必须此刻取 ——
    // 不能把它存到成员里"稍后再读"，那就是悬空句柄。
    {
        const my_ulonglong affected = mysql_stmt_affected_rows(stmt);
        result.affected_rows = (affected == static_cast<my_ulonglong>(-1))
                                   ? -1
                                   : static_cast<std::int64_t>(affected);
    }

    MYSQL_RES* meta = mysql_stmt_result_metadata(stmt);
    if (meta == nullptr) {
        mysql_stmt_close(stmt);
        return result;  // 无结果集的语句，正常情况
    }

    const unsigned int field_count = mysql_num_fields(meta);
    MYSQL_FIELD* fields = mysql_fetch_fields(meta);
    for (unsigned int i = 0; i < field_count; ++i) {
        result.columns.emplace_back(fields[i].name, fields[i].name_length);
    }

    // ---------------------------------------------------------------------
    // 取结果：按每列的**实际最大长度**一次性分配缓冲区并绑定。
    //
    // 为什么不用"先探长度、再 mysql_stmt_fetch_column"的两阶段取法：
    // 那个写法看起来更省内存，但实测在 FLOAT 列上会拿到 length = 0，
    // 于是 0.635777 被读成空字符串，最终序列化成 JSON null ——
    // 而 Python 版返回真实的 0.635777。这类"只有某一列类型出问题"的 bug
    // 极难定位，因为 INTEGER/DATETIME/VARCHAR 全都正常。
    //
    // 换成现在的做法后：
    //   - 缓冲区容量 = 该列在本结果集里的真实最大长度 + 1，不会截断；
    //   - 只有一个结果集分配一次（不是每行），行数多时也不会放大内存；
    //   - 对 MEDIUMBLOB 这类大列，容量就是那一行 BLOB 的真实大小（本来也要读出来）。
    // ---------------------------------------------------------------------
    std::vector<std::vector<char>> buffers(field_count);
    std::vector<MYSQL_BIND> result_binds(field_count, MYSQL_BIND{});
    std::vector<unsigned long> lengths(field_count, 0);
    std::vector<std::unique_ptr<bool[]>> null_flags;
    null_flags.reserve(field_count);
    for (unsigned int i = 0; i < field_count; ++i) {
        // max_length + 1：留一个字节给终止符（我们按 length 取数据，不影响二进制安全）
        const size_t capacity = static_cast<size_t>(fields[i].max_length) + 1;
        buffers[i].assign(capacity, '\0');
        null_flags.push_back(std::make_unique<bool[]>(1));
        std::memset(&result_binds[i], 0, sizeof(MYSQL_BIND));
        result_binds[i].buffer_type = MYSQL_TYPE_STRING;
        result_binds[i].buffer = buffers[i].data();
        result_binds[i].buffer_length = capacity;
        result_binds[i].length = &lengths[i];
        result_binds[i].is_null = null_flags[i].get();
    }
    if (mysql_stmt_bind_result(stmt, result_binds.data()) != 0) {
        mysql_free_result(meta);
        return fail(std::string("bind_result 失败: ") + mysql_stmt_error(stmt));
    }

    while (true) {
        const int rc = mysql_stmt_fetch(stmt);
        if (rc == MYSQL_NO_DATA) break;
        if (rc == 1) {
            mysql_free_result(meta);
            return fail(std::string("fetch 失败: ") + mysql_stmt_error(stmt));
        }

        Row values;
        values.reserve(field_count);
        for (unsigned int i = 0; i < field_count; ++i) {
            if (result_binds[i].is_null != nullptr && *result_binds[i].is_null) {
                values.emplace_back(std::nullopt);
                continue;
            }
            // 用 lengths[i] 而不是 strlen：BLOB 里含 0x00，
            // 用 strlen 会把图片截断在第一个 0 字节处（存进去是坏的，且不报错）
            values.emplace_back(
                std::string(buffers[i].data(), static_cast<size_t>(lengths[i])));
        }
        result.rows.push_back(std::move(values));
    }

    mysql_free_result(meta);
    mysql_stmt_close(stmt);
    return result;
}

Result DbConn::execute(const std::string& sql, const std::vector<Param>& params) {
    // 与 query 走同一条路径：预处理语句执行后如果不消费结果集，
    // 连接上会残留未读数据，下一条语句会莫名报错。
    Result result = query(sql, params);
    if (!result.ok) return result;
    // query() 已经填好 affected_rows（它在语句句柄关闭前取的值）
    result.rows.clear();
    return result;
}

}  // namespace app::db
