#pragma once
//   HTTP 层公共设施：统一响应格式、CORS、错误处理、请求体校验
//
// ============================================================================
// 为什么要有一层薄封装，而不是在每个 handler 里裸写
// ============================================================================
// 三件事如果每个 handler 各写一遍，必然写漏：
//   1. **CORS 头**。少一个 response 漏加 Access-Control-Allow-Origin，
//      就变成"某个页面偶然报跨域"，极难定位。
//   2. **异常兜底**。cpp-httplib 的 handler 里抛异常会终止连接，
//      客户端只看到连接被重置，没有状态码也没有错误信息。
//   3. **错误响应格式**。Python 版是 FastAPI，错误体是 `{"detail": "..."}`。
//      前端已有代码按这个格式读，C++ 版必须保持一致 —— 否则切换后
//      前端的错误提示全部变成 undefined。

#include <httplib.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace app::http {

// ---------------------------------------------------------------------------
// 用 ordered_json 而不是默认的 json
// ---------------------------------------------------------------------------
// nlohmann 的默认 json 底层是 std::map，键会**按字典序重排**；
// ordered_json 保持插入顺序。这不只是好看不好看的问题：
//   1. 迁移验收要拿 C++ 版和 Python 版的响应体对比，
//      FastAPI 的输出顺序就是 schema 里字段的声明顺序；
//      顺序一致时 diff 是干净的，不一致时每行都在动，等于没法 diff。
//   2. 排查时直接看日志里的 JSON，字段顺序符合直觉才看得快。
using Json = nlohmann::ordered_json;

// ---------------------------------------------------------------------------
// 请求体上限。
// 截图是 base64 上传（1080p JPEG 约 200~400KB，base64 后 ×1.37），
// 加上标注帧原图，给到 24MB。与 Python 版 prelabel.py 的
// MAX_BASE64_LENGTH（21MB）+ JSON 外壳对齐。
// 不设上限的话，一个超大请求就能把内存打爆。
// ---------------------------------------------------------------------------
constexpr size_t kMaxBodyBytes = 24 * 1024 * 1024;

// 统一 JSON 响应
void json(httplib::Response& res, int status, const Json& body);

// 错误响应。格式与 FastAPI 对齐：{"detail": "..."}
void error(httplib::Response& res, int status, const std::string& detail);

// 常用错误快捷方式（Pydantic 校验失败在 FastAPI 里返回 422）
inline void bad_request(httplib::Response& res, const std::string& detail) { error(res, 400, detail); }
inline void not_found(httplib::Response& res, const std::string& detail) { error(res, 404, detail); }
inline void unprocessable(httplib::Response& res, const std::string& detail) { error(res, 422, detail); }
inline void server_error(httplib::Response& res, const std::string& detail) { error(res, 500, detail); }

// ---------------------------------------------------------------------------
// 请求体校验失败的 422 响应体
// ---------------------------------------------------------------------------
// 注意：FastAPI/Pydantic 的 422 响应体里 `detail` 是**对象数组**，不是字符串：
//   {"detail":[{"type":"greater_than_equal","loc":["body","frame_width"],
//                "msg":"Input should be greater than or equal to 0",
//                "input":-1,"ctx":{"ge":0}}]}
//
// 这个形状不能图省事简化成字符串：前端常见的错误提示逻辑会直接
// `detail.map(item => item.msg)`，拿到字符串会抛异常；反过来，只读
// `detail` 是否存在（本项目 AI 服务就是这么干的）则两种形状都能用。
// 既然保真的代价只是几十行，就没理由主动制造一个不兼容。
//
// `loc` 里混着字符串（字段名）和整数（数组下标），所以用 Json 承载。
struct ValidationItem {
    std::string type;   // 如 missing / greater_than_equal / too_short
    Json loc = Json::array();
    std::string msg;
    Json input = Json();
    // 是否需要输出 input 字段。
    //
    // 为什么要单独一个标志，而不是"input 非 null 就输出"：
    // pydantic 对**不同类型**的错误的处理不同 ——
    //   · missing：input 是**父对象**（如 {"confidence": 0.5}）
    //   · `xxx_type`（非 Optional 字段收到 null）：input 就是 **null 本身**
    //   · 其余大多数：input 是那个具体的非法值
    // 如果按"非 null 才输出"来写，第二种情况的 `"input": null` 就会丢掉，
    // 而它是 pydantic 实际会输出的字段，逐字对比时就是一处差异。
    bool has_input = false;
    Json ctx = Json();  // 没有约束上下文时为空对象（会被省略）
};

// 把若干校验错误按 FastAPI 的形状写进 response（状态码固定 422）
void validation_error(httplib::Response& res, const std::vector<ValidationItem>& items);

// 便捷构造：单个字段的一个错误
inline void validation_error(httplib::Response& res, const std::string& type,
                             const std::string& field, const std::string& msg,
                             const Json& input = Json()) {
    ValidationItem item;
    item.type = type;
    item.loc = Json::array({"body", field});
    item.msg = msg;
    item.input = input;
    item.has_input = !input.is_null();
    validation_error(res, std::vector<ValidationItem>{item});
}

// ---------------------------------------------------------------------------
// 请求体字段的校验助手
// ---------------------------------------------------------------------------
// 这一组是照着 pydantic v2 的**宽松模式**行为实现的。为什么要费这个劲：
//
// 一开始我把"缺失"和"显式 null"当成同一件事处理（都退回默认值），
// 也按 JSON 原生类型严格判断。实测发现 pydantic 实际是这样：
//
//   1. `null` 只对 `Optional[...]` 字段合法，其余一律 422。
//      错误类型按**声明类型**给：int_type / float_type / bool_type /
//      string_type / dict_type / list_type，且都带 `"input": null`。
//
//   2. 数值与布尔之间是**互相强转**的（宽松模式的默认行为）：
//        int   ← "12" / 12.0 / true     （但 12.7 报 int_from_float）
//        float ← "0.5" / 1 / true
//        bool  ← 1 / 0 / "true" / "1"   （但 2 报 bool_parsing）
//   3. 但**字符串不做反向强转**：`label: 123` 或 `label: true` 都报 string_type。
//
// 这一组行为散落在 4 个请求模型的归一化里（detections / metrics /
// analysis / snapshots），各写一遍必然会漏掉某处。所以集中在这里实现一次。
//
// 实践上这些强转分支几乎不会被走到（AI 服务用 json.dumps 发的都是原生类型），
// 但"不接受别人能接受的输入"是实打实的行为差异，成本又只有几十行，不值得省。

enum class FieldState {
    Missing,  // 键不存在 → 用默认值
    Null,     // 显式 null → 只有 Optional 字段合法
    Present,  // 有值 → 按类型校验
};

inline FieldState field_state(const Json& body, const std::string& key) {
    if (!body.contains(key)) return FieldState::Missing;
    return body[key].is_null() ? FieldState::Null : FieldState::Present;
}

// 拼出错误里的 loc 路径。
//
// 为什么需要 prefix：`detections` 是个数组，里层字段的错误位置必须带上下标
// （["body","detections",0,"label"]），否则前端不知道是第几个框出的问题。
// 顶层字段用默认的 ["body"] 即可。
inline Json field_loc(const Json& prefix, const std::string& key) {
    Json loc = prefix;
    loc.push_back(key);
    return loc;
}

// 非 Optional 字段收到了显式 null。pydantic_type 传 "int"/"float"/"bool"/
// "str"/"dict"/"list"，本函数据它拼出 type 与 msg。
void append_null_error(std::vector<ValidationItem>& errors, const Json& loc,
                       const std::string& pydantic_type);

// 把 JSON 值解释成整数（含 pydantic 的宽松强转）。成功返回 true。
bool coerce_int(const Json& value, const Json& loc, std::int64_t& out,
                std::vector<ValidationItem>& errors);

// 把 JSON 值解释成浮点数。成功返回 true。
bool coerce_double(const Json& value, const Json& loc, double& out,
                   std::vector<ValidationItem>& errors);

// 把 JSON 值解释成布尔。成功返回 true。
bool coerce_bool(const Json& value, const Json& loc, bool& out,
                 std::vector<ValidationItem>& errors);

// 校验是不是字符串（**不做**强转，与 pydantic 一致）。成功返回 true。
bool coerce_string(const Json& value, const Json& loc, std::string& out,
                   std::vector<ValidationItem>& errors);

// 追加一个 "missing" 错误。parent 是该字段所在的**父对象** ——
// pydantic 的 missing 错误会把父对象放进 input，不是省略。
void append_missing_error(std::vector<ValidationItem>& errors, const Json& loc,
                          const Json& parent);

// ---------------------------------------------------------------------------
// 字段级读取（非 Optional）：缺失 → 默认值；显式 null → 报错；有值 → 按类型强转
// ---------------------------------------------------------------------------
std::int64_t int_field(const Json& body, const std::string& key, std::int64_t fallback,
                       std::vector<ValidationItem>& errors,
                       const Json& prefix = Json::array({"body"}));
double double_field(const Json& body, const std::string& key, double fallback,
                    std::vector<ValidationItem>& errors,
                    const Json& prefix = Json::array({"body"}));
bool bool_field(const Json& body, const std::string& key, bool fallback,
                std::vector<ValidationItem>& errors,
                const Json& prefix = Json::array({"body"}));
std::string string_field(const Json& body, const std::string& key,
                         const std::string& fallback,
                         std::vector<ValidationItem>& errors,
                         const Json& prefix = Json::array({"body"}));

// 带下限/下限+上限的 int（对应 pydantic 的 ge / le）。
// 越界时写 ge-le 形状的错误并返回 fallback。
std::int64_t int_field_between(const Json& body, const std::string& key,
                               std::int64_t fallback, std::int64_t minimum,
                               std::int64_t maximum,
                               std::vector<ValidationItem>& errors,
                               const Json& prefix = Json::array({"body"}));

// 带上下限的 double（对应 pydantic 的 ge / le）
double double_field_between(const Json& body, const std::string& key, double fallback,
                            double minimum, double maximum,
                            std::vector<ValidationItem>& errors,
                            const Json& prefix = Json::array({"body"}));

// ---------------------------------------------------------------------------
// 字段级读取（Optional）：缺失或 null 都合法，返回 nullopt
// ---------------------------------------------------------------------------
std::optional<std::int64_t> optional_int_field(const Json& body, const std::string& key,
                                               const Json& loc,
                                               std::vector<ValidationItem>& errors);
std::optional<double> optional_double_field(const Json& body, const std::string& key,
                                            const Json& loc,
                                            std::vector<ValidationItem>& errors);

// Optional[str]：缺失或 null → out 置为 JSON null；有值 → 必须是字符串
void optional_string_field(const Json& body, const std::string& key, Json& out,
                           std::vector<ValidationItem>& errors,
                           const Json& prefix = Json::array({"body"}));

// ---------------------------------------------------------------------------
// 容器字段（在 schema 里都有默认值，所以"缺失"合法、只有显式 null 才报错）
// ---------------------------------------------------------------------------
// 有默认值的对象字段：缺失 → {}；null → dict_type 错误；有值必须是对象
void object_field(const Json& body, const std::string& key, Json& out,
                  std::vector<ValidationItem>& errors,
                  const Json& prefix = Json::array({"body"}));
void array_field(const Json& body, const std::string& key, Json& out,
                 std::vector<ValidationItem>& errors,
                 const Json& prefix = Json::array({"body"}));

// Optional[Model] 字段（如 sleeping_progress / alarm_type）：
// 缺失或 null → out 置为 JSON null（都合法）；有值必须是对象，否则报 dict_type。
// 与 object_field 的区别正在"null 合不合法"这一点上 —— 二者不能混用。
void optional_object_field(const Json& body, const std::string& key, Json& out,
                           std::vector<ValidationItem>& errors,
                           const Json& prefix = Json::array({"body"}));

// 给响应加 CORS 头。allowed_origins 含 "*" 时回 "*"，否则回显请求的 Origin
// （前提是它在白名单里；不在白名单则不加头，让浏览器自己拦）。
void apply_cors(const httplib::Request& req, httplib::Response& res,
                const std::vector<std::string>& allowed_origins);

// 写入响应头，**先删除同名旧值**再设。
//
// 为什么需要这个：httplib 的 `Response::set_header` 是**追加**语义，
// 重复调用会得到同名头多份。实测踩过：OPTIONS 预检 handler 与
// post_routing_handler 都会调用 apply_cors，结果响应里出现两个
// Access-Control-Max-Age、两个 Vary。
// 这不仅是难看 —— 浏览器对重复的 Access-Control-Allow-Origin 会直接判定
// 跨域失败，症状是"接口能用 curl 调通、浏览器却报 CORS error"。
//
// 需要覆盖 httplib 默认头（如 Cache-Control）的场景也必须用这个，
// 否则会同时出现两份，语义不确定。
void set_header_replacing(httplib::Response& res, const std::string& key,
                          const std::string& value);

// 在 server 上安装全局 CORS / 异常处理 / 请求体上限。
// 必须在注册路由之前调用（pre_routing_handler 的安装顺序会影响 OPTIONS 短路）。
void install_global_handlers(httplib::Server& server,
                             const std::vector<std::string>& allowed_origins);

// 解析 JSON 请求体。失败时**自动写好 400/413 响应**并返回 nullopt。
std::optional<Json> parse_json_body(const httplib::Request& req,
                                    httplib::Response& res);

// ---------------------------------------------------------------------------
// JSON 取值辅助
// 对应 Pydantic 的必填/类型校验。Python 版靠 Pydantic 自动完成，
// C++ 没有这个过程，必须显式写 —— 少写一处就是"字段缺失时用了未初始化值"。
// ---------------------------------------------------------------------------

// 取必填字符串。缺失或类型不对时返回 nullopt 并给出 reason。
std::optional<std::string> require_string(const Json& body,
                                          const std::string& key,
                                          std::string& reason);

// 取可选字符串，缺省返回 fallback
std::string optional_string(const Json& body, const std::string& key,
                            const std::string& fallback = "");

// 取可选数字（整型），缺省返回 fallback
std::optional<long long> optional_int(const Json& body,
                                      const std::string& key);

// 取可选浮点并做区间校验（对应 pydantic 的 ge/le）。
// 越界时返回 nullopt 并写 reason。
std::optional<double> optional_double_in_range(const Json& body,
                                               const std::string& key,
                                               double low, double high,
                                               std::string& reason);

// 路径参数转整数。失败时写好 422 响应并返回 nullopt。
std::optional<long long> path_int(const httplib::Request& req, size_t index,
                                  const std::string& name, httplib::Response& res);

}  // namespace app::http
