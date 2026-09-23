#include "http_util.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

#include "log.hpp"

namespace app::http {
namespace {

bool origin_allowed(const std::string& origin, const std::vector<std::string>& allowed) {
    for (const auto& item : allowed) {
        if (item == "*" || item == origin) return true;
    }
    return false;
}

}  // namespace

// 从匿名命名空间提升为公开函数：截图接口需要用它覆盖 httplib 默认的
// Cache-Control（默认是 no-cache），而 set_header 会追加出两份。
// 说明见 http_util.hpp。
void set_header_replacing(httplib::Response& res, const std::string& key,
                          const std::string& value) {
    res.headers.erase(key);
    res.set_header(key, value);
}

void json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(body.dump(), "application/json; charset=utf-8");
}

void error(httplib::Response& res, int status, const std::string& detail) {
    // 与 FastAPI 的 HTTPException 响应体保持同构，前端无需改动
    json(res, status, Json{{"detail", detail}});
}

void validation_error(httplib::Response& res, const std::vector<ValidationItem>& items) {
    Json detail = Json::array();
    for (const auto& item : items) {
        Json entry = Json::object();
        entry["type"] = item.type;
        entry["loc"] = item.loc;
        entry["msg"] = item.msg;
        // has_input 为真时**必须**写出去，哪怕值是 null ——
        // pydantic 对 `xxx_type`（非 Optional 字段收到 null）就是输出 "input": null。
        // 早期版本这里写的是"非 null 才输出"，结果这类错误体少一个字段。
        if (item.has_input) entry["input"] = item.input;
        if (item.ctx.is_object() && !item.ctx.empty()) entry["ctx"] = item.ctx;
        detail.push_back(std::move(entry));
    }
    json(res, 422, Json{{"detail", detail}});
}

void append_null_error(std::vector<ValidationItem>& errors, const Json& loc,
                       const std::string& pydantic_type) {
    ValidationItem item;
    // ⚠️ 类型名不是简单地加 "_type" 后缀：
    //    int → int_type, float → float_type, bool → bool_type,
    //    dict → dict_type, list → list_type   都能对得上，
    //    但 **str → string_type**（不是 str_type）。
    // 这个细节是从实测的错误体里对出来的：写错的话状态码一样、只有错误体差一个词，
    // 属于"看起来通过了、其实不一致"的典型。
    if (pydantic_type == "str") {
        item.type = "string_type";
    } else {
        item.type = pydantic_type + "_type";
    }
    // 文案照抄 pydantic v2 的输出（已实测）
    if (pydantic_type == "int") {
        item.msg = "Input should be a valid integer";
    } else if (pydantic_type == "float") {
        item.msg = "Input should be a valid number";
    } else if (pydantic_type == "bool") {
        item.msg = "Input should be a valid boolean";
    } else if (pydantic_type == "str") {
        item.msg = "Input should be a valid string";
    } else if (pydantic_type == "dict") {
        item.msg = "Input should be a valid dictionary";
    } else if (pydantic_type == "list") {
        item.msg = "Input should be a valid list";
    } else {
        item.msg = "Input should be a valid value";
    }
    item.loc = loc;
    item.input = Json(nullptr);
    item.has_input = true;  // 就是 null，但要输出这个字段
    errors.push_back(std::move(item));
}

bool coerce_int(const Json& value, const Json& loc, std::int64_t& out,
                std::vector<ValidationItem>& errors) {
    ValidationItem item;
    item.loc = loc;

    if (value.is_number_integer()) {
        out = value.get<std::int64_t>();
        return true;
    }
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            item.type = "int_from_float";
            item.msg = "Input should be a valid integer, got a number with a fractional part";
            item.input = value;
            item.has_input = true;
            errors.push_back(std::move(item));
            return false;
        }
        out = static_cast<std::int64_t>(raw);
        return true;
    }
    if (value.is_number_float()) {
        // pydantic: 12.0 → 12；12.7 → 报错（不截断）。
        // 报错而不是四舍五入是有道理的：静默截断会把 12.7 变成 12，
        // 调用方永远不知道自己传了非法值。
        const double raw = value.get<double>();
        if (std::floor(raw) != raw) {
            item.type = "int_from_float";
            item.msg = "Input should be a valid integer, got a number with a fractional part";
            item.input = value;
            item.has_input = true;
            errors.push_back(std::move(item));
            return false;
        }
        out = static_cast<std::int64_t>(raw);
        return true;
    }
    if (value.is_boolean()) {
        // 宽松模式接受 bool → int（true 是 1，false 是 0）
        out = value.get<bool>() ? 1 : 0;
        return true;
    }
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        try {
            std::size_t consumed = 0;
            const long long parsed = std::stoll(text, &consumed);
            if (consumed == text.size()) {
                out = parsed;
                return true;
            }
        } catch (const std::exception&) {
            // 落到下面统一报错
        }
        item.type = "int_parsing";
        item.msg = "Input should be a valid integer, unable to parse string as an integer";
        item.input = value;
        item.has_input = true;
        errors.push_back(std::move(item));
        return false;
    }

    item.type = "int_type";
    item.msg = "Input should be a valid integer";
    item.input = value;
    item.has_input = true;
    errors.push_back(std::move(item));
    return false;
}

bool coerce_double(const Json& value, const Json& loc, double& out,
                   std::vector<ValidationItem>& errors) {
    ValidationItem item;
    item.loc = loc;

    if (value.is_number()) {
        out = value.get<double>();
        return true;
    }
    if (value.is_boolean()) {
        out = value.get<bool>() ? 1.0 : 0.0;
        return true;
    }
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        try {
            std::size_t consumed = 0;
            const double parsed = std::stod(text, &consumed);
            if (consumed == text.size()) {
                out = parsed;
                return true;
            }
        } catch (const std::exception&) {
            // 落到下面统一报错
        }
        item.type = "float_parsing";
        item.msg = "Input should be a valid number, unable to parse string as a number";
        item.input = value;
        item.has_input = true;
        errors.push_back(std::move(item));
        return false;
    }

    item.type = "float_type";
    item.msg = "Input should be a valid number";
    item.input = value;
    item.has_input = true;
    errors.push_back(std::move(item));
    return false;
}

bool coerce_bool(const Json& value, const Json& loc, bool& out,
                 std::vector<ValidationItem>& errors) {
    ValidationItem item;
    item.loc = loc;

    if (value.is_boolean()) {
        out = value.get<bool>();
        return true;
    }
    if (value.is_number_integer() || value.is_number_unsigned()) {
        // pydantic 只接受 0 / 1，其他整数报 bool_parsing。
        // 这一点容易被想当然地写成"非零即真"，那样 alarm=2 会被接受而 Python 拒绝。
        const auto raw = value.get<std::int64_t>();
        if (raw == 0 || raw == 1) {
            out = raw == 1;
            return true;
        }
        item.type = "bool_parsing";
        item.msg = "Input should be a valid boolean, unable to interpret input";
        item.input = value;
        item.has_input = true;
        errors.push_back(std::move(item));
        return false;
    }
    if (value.is_string()) {
        std::string text = value.get<std::string>();
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (text == "true" || text == "1" || text == "yes" || text == "on") {
            out = true;
            return true;
        }
        if (text == "false" || text == "0" || text == "no" || text == "off") {
            out = false;
            return true;
        }
        item.type = "bool_parsing";
        item.msg = "Input should be a valid boolean, unable to interpret input";
        item.input = value;
        item.has_input = true;
        errors.push_back(std::move(item));
        return false;
    }

    item.type = "bool_type";
    item.msg = "Input should be a valid boolean";
    item.input = value;
    item.has_input = true;
    errors.push_back(std::move(item));
    return false;
}

bool coerce_string(const Json& value, const Json& loc, std::string& out,
                   std::vector<ValidationItem>& errors) {
    if (value.is_string()) {
        out = value.get<std::string>();
        return true;
    }
    // 注意：pydantic **不**把数字或布尔转成字符串。
    // `label: 123` 会报 string_type，而不是变成 "123"。
    // 这一点与 int/float/bool 之间的互相强转形成对比，别想当然。
    ValidationItem item;
    item.type = "string_type";
    item.msg = "Input should be a valid string";
    item.loc = loc;
    item.input = value;
    item.has_input = true;
    errors.push_back(std::move(item));
    return false;
}

void append_missing_error(std::vector<ValidationItem>& errors, const Json& loc,
                          const Json& parent) {
    ValidationItem item;
    item.type = "missing";
    item.msg = "Field required";
    item.loc = loc;
    // pydantic 把**父对象**放进 input（实测确认）：
    //   {"type":"missing","loc":["body","detections",0,"bbox"],
    //    "msg":"Field required","input":{"confidence":0.5}}
    item.input = parent;
    item.has_input = true;
    errors.push_back(std::move(item));
}

void apply_cors(const httplib::Request& req, httplib::Response& res,
                const std::vector<std::string>& allowed_origins) {
    const auto it = req.headers.find("Origin");
    // 没有 Origin 就是同源请求或 curl，不需要 CORS 头。
    // 但仍要把可能已存在的头清掉，避免上一次调用留下的半套头。
    if (it == req.headers.end()) return;

    const std::string& origin = it->second;
    if (!origin_allowed(origin, allowed_origins)) return;

    bool has_wildcard = false;
    for (const auto& item : allowed_origins) {
        if (item == "*") has_wildcard = true;
    }

    // 配了 "*" 就回 "*"，否则回显具体 Origin。
    // 注意：这里没有用 "凭据模式"（Access-Control-Allow-Credentials），
    // 本项目前后端都用无 cookie 的纯 tokenless 调用，不需要它；
    // 而且一旦开凭据，浏览器就**禁止** Allow-Origin 用 "*"，两者互斥。
    set_header_replacing(res, "Access-Control-Allow-Origin",
                         has_wildcard ? "*" : origin);
    set_header_replacing(res, "Vary", "Origin");
    set_header_replacing(res, "Access-Control-Allow-Methods",
                         "GET, POST, PUT, PATCH, DELETE, OPTIONS");
    set_header_replacing(res, "Access-Control-Allow-Headers",
                         "Content-Type, Authorization");
    set_header_replacing(res, "Access-Control-Max-Age", "600");
}

void install_global_handlers(httplib::Server& server,
                             const std::vector<std::string>& allowed_origins) {
    // 请求体上限。超过时 cpp-httplib 直接返回 413，不会进入 handler。
    server.set_payload_max_length(kMaxBodyBytes);

    // 预检请求。必须在注册具体路由之前处理，否则 OPTIONS 会落到 404。
    server.Options(R"(.*)", [allowed_origins](const httplib::Request& req,
                                              httplib::Response& res) {
        apply_cors(req, res, allowed_origins);
        res.status = 204;
    });

    // 所有响应统一补 CORS 头
    server.set_post_routing_handler(
        [allowed_origins](const httplib::Request& req, httplib::Response& res) {
            apply_cors(req, res, allowed_origins);
        });

    // 异常兜底。cpp-httplib 默认不捕获 handler 里的异常 ——
    // 一旦抛出，客户端只会看到连接被重置，没有状态码、没有错误信息，
    // 排查时只能靠猜。这里统一转成 500 + JSON。
    server.set_exception_handler([](const httplib::Request& req, httplib::Response& res,
                                    std::exception_ptr eptr) {
        std::string detail = "未知异常";
        try {
            if (eptr) std::rethrow_exception(eptr);
        } catch (const std::exception& ex) {
            detail = ex.what();
        } catch (...) {
            detail = "非 std::exception 类型的异常";
        }
        log::error("请求处理异常 " + req.method + " " + req.path + " : " + detail);
        error(res, 500, detail);
    });

    // 兜底 404。FastAPI 的默认 404 也是 {"detail":"Not Found"}，保持一致。
    server.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
        if (res.body.empty()) {
            if (res.status == 404) {
                error(res, 404, "Not Found: " + req.method + " " + req.path);
            } else {
                error(res, res.status, "HTTP " + std::to_string(res.status));
            }
        }
    });
}

std::optional<Json> parse_json_body(const httplib::Request& req,
                                    httplib::Response& res) {
    // ⚠️ 全部用 422 而不是 400。
    // FastAPI 的请求体校验（包括 JSON 解析本身）统一返回 422，
    // 客户端的错误分支就是按 422 写的。这里如果"更像 HTTP 语义"地返回 400，
    // 前端就会跳过"表单校验失败"的提示逻辑，表现为"提交失败但没有任何提示"。
    if (req.body.empty()) {
        unprocessable(res, "请求体为空");
        return std::nullopt;
    }
    // 用 parse 的 no-throw 版本，避免畸形 JSON 触发异常兜底变成 500 ——
    // 畸形输入属于客户端错误，不是服务端故障。
    Json body = Json::parse(req.body, nullptr, false);
    if (body.is_discarded()) {
        unprocessable(res, "请求体不是合法 JSON");
        return std::nullopt;
    }
    if (!body.is_object()) {
        unprocessable(res, "请求体必须是 JSON 对象");
        return std::nullopt;
    }
    return body;
}

// ---------------------------------------------------------------------------
std::optional<std::string> require_string(const Json& body,
                                          const std::string& key,
                                          std::string& reason) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
        reason = "缺少必填字段: " + key;
        return std::nullopt;
    }
    if (!it->is_string()) {
        reason = "字段 " + key + " 必须是字符串";
        return std::nullopt;
    }
    return it->get<std::string>();
}

std::string optional_string(const Json& body, const std::string& key,
                            const std::string& fallback) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null() || !it->is_string()) return fallback;
    return it->get<std::string>();
}

std::optional<long long> optional_int(const Json& body,
                                      const std::string& key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (it->is_number_integer()) return it->get<long long>();
    // 也接受 "123" 这种字符串数字：查询参数天然是字符串，
    // 前端有时会把它们直接塞进 JSON body。宽容处理能少一类 422。
    if (it->is_string()) {
        try {
            return std::stoll(it->get<std::string>());
        } catch (...) {
            return std::nullopt;
        }
    }
    if (it->is_number_float()) return static_cast<long long>(it->get<double>());
    return std::nullopt;
}

std::optional<double> optional_double_in_range(const Json& body,
                                               const std::string& key,
                                               double low, double high,
                                               std::string& reason) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (!it->is_number()) {
        reason = "字段 " + key + " 必须是数字";
        return std::nullopt;
    }
    const double value = it->get<double>();
    if (value < low || value > high) {
        reason = "字段 " + key + " 必须在 [" + std::to_string(low) + ", " +
                 std::to_string(high) + "] 之间，实际为 " + std::to_string(value);
        return std::nullopt;
    }
    return value;
}

std::optional<long long> path_int(const httplib::Request& req, size_t index,
                                  const std::string& name, httplib::Response& res) {
    if (index >= req.matches.size()) {
        unprocessable(res, "缺少路径参数 " + name);
        return std::nullopt;
    }
    const std::string raw = req.matches[index].str();
    try {
        size_t consumed = 0;
        const long long value = std::stoll(raw, &consumed);
        if (consumed != raw.size()) throw std::invalid_argument("trailing");
        return value;
    } catch (...) {
        // 与 FastAPI 行为一致：路径参数类型转换失败返回 422（不是 400）
        unprocessable(res, "路径参数 " + name + " 必须是整数，实际为: " + raw);
        return std::nullopt;
    }
}

// ---------------------------------------------------------------------------
// 字段级读取
// ---------------------------------------------------------------------------
namespace {

// 把约束上界写成 pydantic 文案里的样子。
//
// 为什么不能直接用 std::to_string：它把 1.0 写成 "1.000000"，
// 而 pydantic 的实际输出是 "1"。实测样本（confidence 越界）：
//   {"type":"less_than_equal","loc":[...],"msg":"Input should be less than or
//    equal to 1","input":1.5,"ctx":{"le":1.0}}
// 注意 msg 里是 "1"，ctx 里是 1.0 —— 同一份响应里两种写法，都要照抄。
std::string bound_text(double value) {
    if (std::floor(value) == value && std::fabs(value) < 1e15) {
        return std::to_string(static_cast<long long>(value));
    }
    std::ostringstream out;
    out << value;  // 0.35 → "0.35"，0.002 → "0.002"
    return out.str();
}

// ge / le 越界错误的统一构造（pydantic 会带 ctx）
void append_range_error(std::vector<ValidationItem>& errors, const Json& loc,
                        bool below_min, double bound, const Json& input,
                        bool integral) {
    ValidationItem item;
    item.type = below_min ? "greater_than_equal" : "less_than_equal";
    item.msg = (below_min ? "Input should be greater than or equal to "
                          : "Input should be less than or equal to ") +
               bound_text(bound);
    item.loc = loc;
    item.input = input;
    item.has_input = true;
    // ctx 里保留原类型：int 约束给整数，float 约束给浮点（1 vs 1.0）
    item.ctx = integral ? Json{{below_min ? "ge" : "le",
                                static_cast<long long>(bound)}}
                        : Json{{below_min ? "ge" : "le", bound}};
    errors.push_back(std::move(item));
}

}  // namespace

std::int64_t int_field(const Json& body, const std::string& key, std::int64_t fallback,
                       std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            return fallback;
        case FieldState::Null:
            // 非 Optional 字段收到 null：报 int_type 而不退回默认值。
            // 这个分支早期被我写成了"和缺失一样用默认值"，
            // 结果是 Python 返回 422 而我返回 200 —— 静默的契约差异。
            append_null_error(errors, loc, "int");
            return fallback;
        case FieldState::Present: {
            std::int64_t value = fallback;
            if (!coerce_int(body[key], loc, value, errors)) return fallback;
            return value;
        }
    }
    return fallback;
}

double double_field(const Json& body, const std::string& key, double fallback,
                    std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            return fallback;
        case FieldState::Null:
            append_null_error(errors, loc, "float");
            return fallback;
        case FieldState::Present: {
            double value = fallback;
            if (!coerce_double(body[key], loc, value, errors)) return fallback;
            return value;
        }
    }
    return fallback;
}

bool bool_field(const Json& body, const std::string& key, bool fallback,
                std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            return fallback;
        case FieldState::Null:
            append_null_error(errors, loc, "bool");
            return fallback;
        case FieldState::Present: {
            bool value = fallback;
            if (!coerce_bool(body[key], loc, value, errors)) return fallback;
            return value;
        }
    }
    return fallback;
}

std::string string_field(const Json& body, const std::string& key,
                         const std::string& fallback,
                         std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            return fallback;
        case FieldState::Null:
            append_null_error(errors, loc, "str");
            return fallback;
        case FieldState::Present: {
            std::string value = fallback;
            if (!coerce_string(body[key], loc, value, errors)) return fallback;
            return value;
        }
    }
    return fallback;
}

std::int64_t int_field_between(const Json& body, const std::string& key,
                               std::int64_t fallback, std::int64_t minimum,
                               std::int64_t maximum,
                               std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    std::int64_t value = int_field(body, key, fallback, errors, prefix);
    // 只有在真的拿到了值（没被 null/类型错误拦下）时才做范围判断，
    // 否则一次请求里会同时报 "int_type" 和 "greater_than_equal" 两条，
    // 而 pydantic 在类型就不对的时候不会再叠加约束错误。
    const bool type_ok = errors.empty() ||
                         (errors.back().loc != loc);
    if (!type_ok) return fallback;
    // ⚠️ input 要回显**原始** JSON 值，不是强转后的结果。
    // 实测：confidence 传整数 2 时，Python 的 input 是 2（整数），
    // 而早期实现写 Json(value)（double）会得到 2.0 —— 值一样，类型不一样，
    // 逐字节对比时就是一处差异。
    if (value < minimum) {
        append_range_error(errors, loc, true, static_cast<double>(minimum),
                           body[key], true);
        return fallback;
    }
    if (value > maximum) {
        append_range_error(errors, loc, false, static_cast<double>(maximum),
                           body[key], true);
        return fallback;
    }
    return value;
}

double double_field_between(const Json& body, const std::string& key, double fallback,
                            double minimum, double maximum,
                            std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    double value = double_field(body, key, fallback, errors, prefix);
    const bool type_ok = errors.empty() || (errors.back().loc != loc);
    if (!type_ok) return fallback;
    // 同上：input 回显原始值
    if (value < minimum) {
        append_range_error(errors, loc, true, minimum, body[key], false);
        return fallback;
    }
    if (value > maximum) {
        append_range_error(errors, loc, false, maximum, body[key], false);
        return fallback;
    }
    return value;
}

std::optional<std::int64_t> optional_int_field(const Json& body, const std::string& key,
                                               const Json& loc,
                                               std::vector<ValidationItem>& errors) {
    switch (field_state(body, key)) {
        case FieldState::Missing:
        case FieldState::Null:
            return std::nullopt;  // Optional：null 合法
        case FieldState::Present: {
            std::int64_t value = 0;
            if (!coerce_int(body[key], loc, value, errors)) return std::nullopt;
            return value;
        }
    }
    return std::nullopt;
}

std::optional<double> optional_double_field(const Json& body, const std::string& key,
                                            const Json& loc,
                                            std::vector<ValidationItem>& errors) {
    switch (field_state(body, key)) {
        case FieldState::Missing:
        case FieldState::Null:
            return std::nullopt;
        case FieldState::Present: {
            double value = 0.0;
            if (!coerce_double(body[key], loc, value, errors)) return std::nullopt;
            return value;
        }
    }
    return std::nullopt;
}

void optional_string_field(const Json& body, const std::string& key, Json& out,
                           std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
        case FieldState::Null:
            out = Json(nullptr);
            return;
        case FieldState::Present: {
            std::string value;
            if (coerce_string(body[key], loc, value, errors)) {
                out = value;
            } else {
                out = Json(nullptr);
            }
            return;
        }
    }
}

void optional_object_field(const Json& body, const std::string& key, Json& out,
                           std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
        case FieldState::Null:
            out = Json(nullptr);
            return;
        case FieldState::Present:
            if (body[key].is_object()) {
                out = body[key];
            } else {
                ValidationItem item;
                item.type = "dict_type";
                item.msg = "Input should be a valid dictionary";
                item.loc = loc;
                item.input = body[key];
                item.has_input = true;
                errors.push_back(std::move(item));
                out = Json(nullptr);
            }
            return;
    }
}

void object_field(const Json& body, const std::string& key, Json& out,
                  std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            // 这几个容器字段在 schema 里都有默认值（default_factory），
            // 所以"缺失"是合法输入，只有**显式 null** 才是错误。
            // 一开始我把两者都当"缺失"处理，于是 {"tasks":null} 被接受，
            // 而 Python 返回 422 —— 这类差异不会报错，只会静默走岔。
            out = Json::object();
            return;
        case FieldState::Null:
            append_null_error(errors, loc, "dict");
            out = Json::object();
            return;
        case FieldState::Present:
            if (body[key].is_object()) {
                out = body[key];
            } else {
                ValidationItem item;
                item.type = "dict_type";
                item.msg = "Input should be a valid dictionary";
                item.loc = loc;
                item.input = body[key];
                item.has_input = true;
                errors.push_back(std::move(item));
                out = Json::object();
            }
            return;
    }
}

void array_field(const Json& body, const std::string& key, Json& out,
                 std::vector<ValidationItem>& errors, const Json& prefix) {
    const Json loc = field_loc(prefix, key);
    switch (field_state(body, key)) {
        case FieldState::Missing:
            out = Json::array();
            return;
        case FieldState::Null:
            append_null_error(errors, loc, "list");
            out = Json::array();
            return;
        case FieldState::Present:
            if (body[key].is_array()) {
                out = body[key];
            } else {
                ValidationItem item;
                item.type = "list_type";
                item.msg = "Input should be a valid list";
                item.loc = loc;
                item.input = body[key];
                item.has_input = true;
                errors.push_back(std::move(item));
                out = Json::array();
            }
            return;
    }
}

}  // namespace app::http
