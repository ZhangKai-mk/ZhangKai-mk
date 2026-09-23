//   报警截图 API（对应 Python 版 app/api/v1/snapshots.py）
//
//     POST   /api/v1/snapshots              写入截图（AI 服务调用）
//     GET    /api/v1/snapshots              列表（只返回元数据）
//     GET    /api/v1/snapshots/{id}         单条元数据
//     GET    /api/v1/snapshots/{id}/image   图片本体（按需）
//     DELETE /api/v1/snapshots/{id}         删除
//
// ============================================================================
// 接口设计的两个要点
// ============================================================================
// 1. **列表与图片分离**：列表只传元数据。50 条 × 300KB ≈ 15MB JSON，
//    如果列表直接带图片，前端会直接卡死。所以图片走 /{id}/image 单独取，
//    并且加上 Cache-Control 让浏览器复用（同一张截图会被反复展示，
//    每次看都重新读一遍 BLOB 是纯浪费）。
//
// 2. **校验参数的边界值必须显式做**：Python 版靠 FastAPI 的
//    `Query(50, ge=1, le=200)` 自动校验，超出范围返回 422。
//    C++ 版没有这层，不写就会变成"limit=100000 一次拉空整张表" ——
//    这是**可用性问题**，不是安全问题：一个手滑的请求就能把后端拖垮。
//    错误体形状已实测对齐（loc 是 ["query", "limit"]，且 input 是**字符串**，
//    因为查询参数在解析成 int 之前就是字符串）。

#include <climits>
#include <optional>
#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"
#include "../services/snapshot_service.hpp"
#include "json_models.hpp"

namespace app::api {
namespace {

using http::Json;

// 查询参数的整数解析。Python 版的 Query(int) 会对非数字返回 422（int_parsing）。
//
// 注意 input 里放的是**原始字符串**：实测 FastAPI 返回的是
//   {"type":"int_parsing","loc":["query","limit"],"msg":"Input should be a valid
//    integer, unable to parse string as an integer","input":"abc"}
// 而不是数字。因为校验发生在类型转换之前。
std::optional<long long> parse_query_int(const httplib::Request& req,
                                         const std::string& name, long long fallback,
                                         long long min_value, long long max_value,
                                         httplib::Response& res) {
    const auto it = req.params.find(name);
    if (it == req.params.end()) return fallback;

    const std::string raw = it->second;
    std::size_t consumed = 0;
    long long value = 0;
    bool ok = !raw.empty();
    try {
        value = std::stoll(raw, &consumed);
        ok = ok && consumed == raw.size();
    } catch (const std::exception&) {
        ok = false;
    }

    if (!ok) {
        http::ValidationItem item;
        item.type = "int_parsing";
        item.loc = Json::array({"query", name});
        item.msg = "Input should be a valid integer, unable to parse string as an integer";
        item.input = raw;  // 字符串，不是数字
        http::validation_error(res, std::vector<http::ValidationItem>{item});
        return std::nullopt;
    }
    if (value < min_value) {
        http::ValidationItem item;
        item.type = "greater_than_equal";
        item.loc = Json::array({"query", name});
        item.msg = "Input should be greater than or equal to " + std::to_string(min_value);
        item.input = raw;
        item.ctx = Json{{"ge", min_value}};
        http::validation_error(res, std::vector<http::ValidationItem>{item});
        return std::nullopt;
    }
    if (value > max_value) {
        http::ValidationItem item;
        item.type = "less_than_equal";
        item.loc = Json::array({"query", name});
        item.msg = "Input should be less than or equal to " + std::to_string(max_value);
        item.input = raw;
        item.ctx = Json{{"le", max_value}};
        http::validation_error(res, std::vector<http::ValidationItem>{item});
        return std::nullopt;
    }
    return value;
}

// 校验字符串字段的 min_length。用于 camera_id / alarm_type / image_base64。
//
// 返回值语义有点微妙：`true` 表示“拿到了有效值”（会写进 out），
// `false` 表示“没拿到”，但“没拿到”又分两种：
//   - 必填字段缺失 / 类型错误 → 已经往 errors 里追加了一条，调用方最终会返回 422
//   - 选填字段缺失 → 正常情况，用默认值

// 统计 UTF-8 字符数（不是字节数）。
// min_length / max_length 在 pydantic 里算的都是**字符**：
// "中文" 是 6 字节但 2 个字符，用 value.size() 会把合法输入误判成超长。
std::size_t utf8_length(const std::string& text) {
    std::size_t count = 0;
    for (unsigned char ch : text) {
        if ((ch & 0xC0) != 0x80) ++count;  // 只在首字节处计数
    }
    return count;
}

// 必填 + 最小长度的字符串字段（camera_id / alarm_type / image_base64）。
//
// 三种情况必须分开处理，这正是之前写错的地方：
//   缺失        → missing 错误（"Field required"）
//   显式 null   → string_type 错误（**不是** missing）
//   有值但不是字符串 → string_type
//   有值且过短  → string_too_short
// 早期版本把"缺失"和"null"合成了一条分支，结果 `{"camera_id":null}`
// 返回 200 而 Python 返回 422。
bool required_short_string(const Json& body, const std::string& key,
                           std::size_t min_length, std::string& out,
                           std::vector<http::ValidationItem>& errors) {
    const Json loc = Json::array({"body", key});
    switch (http::field_state(body, key)) {
        case http::FieldState::Missing:
            http::append_missing_error(errors, loc, body);
            return false;
        case http::FieldState::Null:
            http::append_null_error(errors, loc, "str");
            return false;
        case http::FieldState::Present: {
            std::string value;
            if (!http::coerce_string(body[key], loc, value, errors)) return false;
            if (utf8_length(value) < min_length) {
                http::ValidationItem item;
                item.type = "string_too_short";
                item.loc = loc;
                item.msg = "String should have at least " + std::to_string(min_length) +
                           " character" + (min_length == 1 ? "" : "s");
                item.input = value;
                item.has_input = true;
                item.ctx = Json{{"min_length", min_length}};
                errors.push_back(std::move(item));
                return false;
            }
            out = std::move(value);
            return true;
        }
    }
    return false;
}

}  // namespace

void register_snapshot_routes(httplib::Server& server, ApiContext& ctx) {
    // -----------------------------------------------------------------------
    // POST /api/v1/snapshots —— 创建（成功 201）
    // -----------------------------------------------------------------------
    server.Post("/api/v1/snapshots", [&ctx](const httplib::Request& req,
                                            httplib::Response& res) {
        const auto body = http::parse_json_body(req, res);
        if (!body.has_value()) return;

        std::vector<http::ValidationItem> errors;
        std::string camera_id, alarm_type, image_base64, message;
        double confidence = 0.0;
        std::optional<std::int64_t> alarm_id;

        required_short_string(*body, "camera_id", 1, camera_id, errors);
        required_short_string(*body, "alarm_type", 1, alarm_type, errors);
        required_short_string(*body, "image_base64", 1, image_base64, errors);

        // message: str = ""，max_length=512（**不是** Optional，所以 null 要报错）
        switch (http::field_state(*body, "message")) {
            case http::FieldState::Missing:
                break;  // 有默认值，用 ""
            case http::FieldState::Null:
                http::append_null_error(errors, Json::array({"body", "message"}), "str");
                break;
            case http::FieldState::Present: {
                std::string value;
                if (http::coerce_string((*body)["message"],
                                        Json::array({"body", "message"}), value, errors)) {
                    if (utf8_length(value) > 512) {
                        http::ValidationItem item;
                        item.type = "string_too_long";
                        item.loc = Json::array({"body", "message"});
                        item.msg = "String should have at most 512 characters";
                        item.input = value;
                        item.has_input = true;
                        item.ctx = Json{{"max_length", 512}};
                        errors.push_back(std::move(item));
                    }
                    message = std::move(value);
                }
                break;
            }
        }

        // confidence: float = 0.0, ge=0, le=1
        confidence = http::double_field_between(*body, "confidence", 0.0, 0.0, 1.0, errors);

        // alarm_id: Optional[int] = None —— null 合法
        alarm_id = http::optional_int_field(*body, "alarm_id",
                                            Json::array({"body", "alarm_id"}), errors);

        if (!errors.empty()) {
            http::validation_error(res, errors);
            return;
        }

        services::SnapshotService service(*ctx.db);
        try {
            const auto created = service.create(camera_id, alarm_type, image_base64,
                                                message, confidence, alarm_id);
            // 201 + SnapshotCreated 的字段声明顺序：id, camera_id, alarm_type,
            // image_size, created_at —— 实测确认
            Json response = Json::object();
            response["id"] = created.id;
            response["camera_id"] = created.camera_id;
            response["alarm_type"] = created.alarm_type;
            response["image_size"] = created.image_size;
            response["created_at"] = created.created_at;
            http::json(res, 201, response);
        } catch (const services::SnapshotError& error) {
            // ⚠️ 这里是**字符串** detail，不是 pydantic 的数组 ——
            // 因为 Python 抛的是 HTTPException(422, detail=str(error))。
            // 实测：{"detail":"不是有效的图片文件: ..."} [422]
            http::unprocessable(res, error.what());
        }
    });

    // -----------------------------------------------------------------------
    // GET /api/v1/snapshots —— 列表
    // -----------------------------------------------------------------------
    server.Get("/api/v1/snapshots", [&ctx](const httplib::Request& req,
                                           httplib::Response& res) {
        const auto limit = parse_query_int(req, "limit", 50, 1, 200, res);
        if (!limit.has_value()) return;
        const auto offset = parse_query_int(req, "offset", 0, 0, LLONG_MAX, res);
        if (!offset.has_value()) return;

        auto get_param = [&req](const std::string& name) -> std::string {
            const auto it = req.params.find(name);
            return it == req.params.end() ? std::string() : it->second;
        };

        services::SnapshotService service(*ctx.db);
        // 空串 = 不过滤（与 Python 的 `if camera_id:` 一致）
        const auto [total, items] =
            service.list(get_param("camera_id"), get_param("alarm_type"),
                         static_cast<int>(*limit), static_cast<int>(*offset));

        Json response = Json::object();
        response["total"] = total;
        response["items"] = items;
        http::json(res, 200, response);
    });

    // -----------------------------------------------------------------------
    // GET /api/v1/snapshots/{id}/image —— 图片本体
    // 必须注册在 /{id} **之前**？不需要：两条路由的正则不同，
    // 带 /image 后缀的不会匹配 /([^/]+)$。这里按可读性把更具体的放前面。
    // -----------------------------------------------------------------------
    server.Get(R"(/api/v1/snapshots/([^/]+)/image)",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   const auto id = http::path_int(req, 1, "snapshot_id", res);
                   if (!id.has_value()) return;

                   services::SnapshotService service(*ctx.db);
                   const auto image = service.get_image(*id);
                   if (!image.has_value()) {
                       http::not_found(res, "Snapshot not found");
                       return;
                   }
                   // Response(content=image_bytes, media_type=mime,
                   //          headers={"Cache-Control": "public, max-age=86400"})
                   // 不加这个缓存头，每次翻到这张截图都要重读一遍 BLOB。
                   http::set_header_replacing(res, "Cache-Control",
                                              "public, max-age=86400");
                   res.set_content(image->first, image->second);
               });

    // -----------------------------------------------------------------------
    // DELETE /api/v1/snapshots/{id}
    // -----------------------------------------------------------------------
    server.Delete(R"(/api/v1/snapshots/([^/]+))",
                  [&ctx](const httplib::Request& req, httplib::Response& res) {
                      const auto id = http::path_int(req, 1, "snapshot_id", res);
                      if (!id.has_value()) return;

                      services::SnapshotService service(*ctx.db);
                      if (!service.remove(*id)) {
                          http::not_found(res, "Snapshot not found");
                          return;
                      }
                      Json response = Json::object();
                      response["ok"] = true;
                      response["id"] = *id;
                      http::json(res, 200, response);
                  });

    // -----------------------------------------------------------------------
    // GET /api/v1/snapshots/{id} —— 单条元数据
    // -----------------------------------------------------------------------
    server.Get(R"(/api/v1/snapshots/([^/]+))",
               [&ctx](const httplib::Request& req, httplib::Response& res) {
                   const auto id = http::path_int(req, 1, "snapshot_id", res);
                   if (!id.has_value()) return;

                   services::SnapshotService service(*ctx.db);
                   const auto meta = service.get(*id);
                   if (!meta.has_value()) {
                       http::not_found(res, "Snapshot not found");
                       return;
                   }
                   http::json(res, 200, *meta);
               });
}

}  // namespace app::api
