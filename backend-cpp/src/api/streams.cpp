//   ZLMediaKit 实时流状态查询（对应 Python 版 app/api/v1/streams.py）
//
//     GET /api/v1/streams
//
// ============================================================================
// 为什么由业务后端代查，而不是浏览器直连 ZLMediaKit
// ============================================================================
// 1. **密钥不能进浏览器**。ZLMediaKit 的管理接口用 `?secret=...` 鉴权，
//    一旦前端直连，密钥就出现在页面源码和浏览器网络面板里，
//    任何访问者都能拿到——而它足以打开/关闭任意流。
// 2. **跨域**。ZLMediaKit 的管理接口不给 CORS 头，浏览器直连会被拦。
//
// 所以这里是一次纯粹的服务端转发，只向前端暴露必要的流信息。
//
// ============================================================================
// 这个接口的一个重要设计选择：**失败不报错**
// ============================================================================
// ZLMediaKit 挂了的时候返回 200 + `{"online": false, "error": "..."}`，
// 而不是 500 或 502。为什么：
//   ZLMediaKit 是不可用时的**局部**故障——它的死活不该让"整个系统的健康状态"
//   变成红色。前端拿到 online=false 后会显示"流媒体服务未连接"，
//   然后把视频区域留空；而如果返回 500，前端的通用错误处理会弹出
//   "接口异常"的告警，运维会以为是后端崩了，排查方向就错了。
//   把"下游依赖不可用"如实表达成业务状态，而不是伪装成自身故障。

#include <string>
#include <vector>

#include "../app.hpp"
#include "../http_util.hpp"

namespace app::api {
namespace {

using http::Json;

// 按流名去重：同一路流在 ZLMediaKit 里会有 rtmp / rtsp / hls / ts / fmp4
// 多条记录（每条对应一种协议的封装），前端的流列表只应看到一路。
//
// 保留规则（与 Python 一致）：优先保留**带视频轨信息**的那条，
// 因为列表要显示分辨率/帧率/编码，只有带视频轨的记录才有这些值。
// 顺序按首次出现的顺序，且覆盖已有条目时**不改变位置**（Python dict 语义）。
class StreamTable {
public:
    void add(const std::string& stream, Json info, bool has_video_codec) {
        for (auto& entry : entries_) {
            if (entry.name == stream) {
                // 已经有带视频轨的记录，就不要被后面的无轨记录覆盖掉
                if (entry.has_video_codec) return;
                entry.info = std::move(info);
                entry.has_video_codec = has_video_codec;
                return;
            }
        }
        entries_.push_back(Entry{stream, std::move(info), has_video_codec});
    }

    Json to_array() const {
        Json out = Json::array();
        for (const auto& entry : entries_) out.push_back(entry.info);
        return out;
    }

private:
    struct Entry {
        std::string name;
        Json info;
        bool has_video_codec = false;
    };
    std::vector<Entry> entries_;
};

// 从 ZLMediaKit 的 getMediaList 响应里提取视频轨。
// codec_type == 0 表示视频轨（1 是音频轨）。
const Json* find_video_track(const Json& item) {
    if (!item.contains("tracks") || !item["tracks"].is_array()) return nullptr;
    for (const auto& track : item["tracks"]) {
        if (track.is_object() && track.contains("codec_type") &&
            track["codec_type"].is_number() &&
            track["codec_type"].get<int>() == 0) {
            return &track;
        }
    }
    return nullptr;
}

// 取可能为空的字段。Python 用 `track.get("width") if track else None`，
// 缺字段就是 JSON null —— 不能退化成 0，否则前端会把"未知分辨率"
// 显示成 0x0，还会据此算出一个错误的宽高比。
Json optional_number(const Json& source, const char* key) {
    if (!source.is_object() || !source.contains(key)) return nullptr;
    const auto& value = source[key];
    return value.is_null() ? Json(nullptr) : value;
}

}  // namespace

void register_stream_routes(httplib::Server& server, ApiContext& ctx) {
    server.Get("/api/v1/streams", [&ctx](const httplib::Request&,
                                         httplib::Response& res) {
        const Config& config = ctx.config;

        // 转发到 ZLMediaKit 的管理接口。
        // 超时 5 秒与 Python 的 `urlopen(url, timeout=5)` 对齐 ——
        // 这个接口会被前端定期轮询，超时太长会把后端的工作线程占满。
        httplib::Client client(config.zlmediakit_url);
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(5, 0);
        client.set_write_timeout(5, 0);

        httplib::Params params{{"secret", config.zlmediakit_secret}};
        const auto response = client.Get("/index/api/getMediaList", params, {});

        if (!response) {
            // 连不上：httplib 把失败原因放在 Result::error()（枚举），
            // 用 httplib::to_string 转成可读文案。
            // 这一步值得做："无法连接"和"密钥不对"是两件完全不同的事，
            // 前者查 ZLMediaKit 是否在跑，后者查配置。
            Json payload = Json::object();
            payload["online"] = false;
            payload["streams"] = Json::array();
            payload["error"] =
                std::string("无法连接 ZLMediaKit: ") + httplib::to_string(response.error());
            http::json(res, 200, payload);
            return;
        }
        if (response->status != 200) {
            Json payload = Json::object();
            payload["online"] = false;
            payload["streams"] = Json::array();
            payload["error"] =
                "无法连接 ZLMediaKit: HTTP " + std::to_string(response->status);
            http::json(res, 200, payload);
            return;
        }

        Json body;
        try {
            body = Json::parse(response->body);
        } catch (const std::exception& error) {
            // Python 侧 ValueError 也是走"online: false"这一条路径
            Json payload = Json::object();
            payload["online"] = false;
            payload["streams"] = Json::array();
            payload["error"] = std::string("无法连接 ZLMediaKit: ") + error.what();
            http::json(res, 200, payload);
            return;
        }

        // ZLMediaKit 自己的返回码：code != 0 表示它拒绝了这次查询
        // （密钥不对、接口被禁用等）
        if (!body.is_object() || !body.contains("code") || !body["code"].is_number() ||
            body["code"].get<int>() != 0) {
            Json payload = Json::object();
            payload["online"] = false;
            payload["streams"] = Json::array();
            // Python: payload.get("msg", "ZLMediaKit 返回错误")
            std::string message = "ZLMediaKit 返回错误";
            if (body.is_object() && body.contains("msg") && body["msg"].is_string()) {
                message = body["msg"].get<std::string>();
            }
            payload["error"] = message;
            http::json(res, 200, payload);
            return;
        }

        StreamTable table;
        if (body.contains("data") && body["data"].is_array()) {
            for (const auto& item : body["data"]) {
                if (!item.is_object()) continue;
                // 没有流名的记录无法归属，跳过（Python: `if not stream: continue`）
                if (!item.contains("stream") || !item["stream"].is_string()) continue;
                const std::string stream = item["stream"].get<std::string>();
                if (stream.empty()) continue;

                const Json* video_track = find_video_track(item);

                Json info = Json::object();
                info["stream"] = stream;
                info["app"] = item.contains("app") ? item["app"] : Json(nullptr);
                // 字段名就叫 "schema"（协议类型 rtmp/rtsp/hls），
                // 虽然与 JSON Schema 那个词同形，但这里是 ZLMediaKit 的字段，保持不变
                info["schema"] = item.contains("schema") ? item["schema"] : Json(nullptr);
                if (video_track != nullptr) {
                    info["video_codec"] = optional_number(*video_track, "codec_id_name");
                    info["width"] = optional_number(*video_track, "width");
                    info["height"] = optional_number(*video_track, "height");
                    info["fps"] = optional_number(*video_track, "fps");
                } else {
                    info["video_codec"] = nullptr;
                    info["width"] = nullptr;
                    info["height"] = nullptr;
                    info["fps"] = nullptr;
                }
                // readerCount 缺省按 0（Python: item.get("readerCount", 0)）：
                // 观众数是要显示成数字的，"未知"没有意义，0 更贴近事实（没人看）
                info["readers"] = item.contains("readerCount") ? item["readerCount"]
                                                               : Json(0);
                // aliveSecond 缺省是 None（Python: item.get("aliveSecond")）
                info["alive_seconds"] =
                    item.contains("aliveSecond") ? item["aliveSecond"] : Json(nullptr);

                table.add(stream, std::move(info), video_track != nullptr);
            }
        }

        Json payload = Json::object();
        payload["online"] = true;
        payload["streams"] = table.to_array();
        http::json(res, 200, payload);
    });
}

}  // namespace app::api
