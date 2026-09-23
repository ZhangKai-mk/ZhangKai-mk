#include "prelabel_client.hpp"

#include <algorithm>
#include <cmath>

namespace app::services {
namespace {

// 从 URL 里拆出 httplib::Client 能接受的形式。
// cpp-httplib 的 Client 构造函数本身接受 "http://host:port"，这里直接透传即可，
// 但要把可能存在的路径部分（如 http://host:8080/api）去掉 ——
// 否则拼出来的请求路径会变成 /api/prelabel/prelabel 这种重复段。
std::string base_of(const std::string& url) {
    const auto scheme_end = url.find("://");
    if (scheme_end == std::string::npos) return url;
    const auto path_start = url.find('/', scheme_end + 3);
    return path_start == std::string::npos ? url : url.substr(0, path_start);
}

}  // namespace

PrelabelHealth PrelabelClient::health() const {
    PrelabelHealth result;

    httplib::Client client(base_of(url_));
    client.set_connection_timeout(kPrelabelHealthTimeoutSec, 0);
    client.set_read_timeout(kPrelabelHealthTimeoutSec, 0);
    client.set_write_timeout(kPrelabelHealthTimeoutSec, 0);

    const auto response = client.Get("/health");
    if (!response) {
        // 与 Python 一致：消息里带上异常类名的位置换成 httplib 的错误说明。
        // 保留 URL 很重要 —— 排查时第一个要确认的就是"到底在连哪个地址"。
        result.message = "AI 服务不可用（" + url_ + "）：" +
                         httplib::to_string(response.error());
        return result;
    }
    if (response->status != 200) {
        result.message = "AI 服务返回 " + std::to_string(response->status);
        return result;
    }

    http::Json body;
    try {
        body = http::Json::parse(response->body);
    } catch (const std::exception&) {
        // Python 侧 response.json() 抛 ValueError 时会被 httpx.HTTPError 之外
        // 的路径漏出去，这里统一按"不可用"处理，比抛出去更符合本模块的定位。
        result.message = "AI 服务返回了非 JSON 内容";
        return result;
    }

    // 注意这里是 `bool(data.get("ok"))` —— 字段缺失或为假都算不可用
    result.available = body.contains("ok") && body["ok"].is_boolean() &&
                       body["ok"].get<bool>();
    if (body.contains("model_kpt_count") && body["model_kpt_count"].is_number()) {
        result.model_kpt_count = body["model_kpt_count"].get<int>();
    }
    // available 为真时 message 保持空串（与 Python 一致）
    return result;
}

PrelabelResult PrelabelClient::prelabel(const std::string& image_base64, double conf) const {
    PrelabelResult result;

    httplib::Client client(base_of(url_));
    client.set_connection_timeout(kPrelabelTimeoutSec, 0);
    client.set_read_timeout(kPrelabelTimeoutSec, 0);
    client.set_write_timeout(kPrelabelTimeoutSec, 0);

    http::Json request = http::Json::object();
    request["image_base64"] = image_base64;
    request["conf"] = conf;

    const auto response = client.Post("/prelabel", request.dump(), "application/json");
    if (!response) {
        result.message = "AI 预标注服务不可用（" + url_ + "），请手工标注。（" +
                         httplib::to_string(response.error()) + "）";
        return result;
    }

    if (response->status != 200) {
        // Python 优先读响应体里的 `error` 字段，读不到才退化成正文前 200 字符。
        std::string detail;
        try {
            const auto body = http::Json::parse(response->body);
            if (body.is_object() && body.contains("error") && body["error"].is_string()) {
                detail = body["error"].get<std::string>();
            }
        } catch (const std::exception&) {
            // 落到下面的正文截断
        }
        if (detail.empty()) {
            detail = response->body.substr(0, 200);
        }
        result.message = "AI 预标注失败（HTTP " + std::to_string(response->status) +
                         "）：" + detail;
        return result;
    }

    http::Json body;
    try {
        body = http::Json::parse(response->body);
    } catch (const std::exception& error) {
        result.message = std::string("AI 预标注返回了非 JSON 内容：") + error.what();
        return result;
    }

    if (body.contains("model_kpt_count") && body["model_kpt_count"].is_number()) {
        result.model_kpt_count = body["model_kpt_count"].get<int>();
    }

    // 模型关键点个数与方案不一致时给出**明确提示**，而不是硬映射。
    // 索引含义不同的两套关键点之间做映射，产生的是错位的关键点，
    // 而且存进库里以后看不出来 —— 不如直接拒绝并告诉使用者怎么改配置。
    int max_coco_index = 0;
    for (int index : schema_.coco_index) max_coco_index = std::max(max_coco_index, index);
    if (result.model_kpt_count > 0 && result.model_kpt_count < max_coco_index + 1) {
        result.message = "预标注模型只有 " + std::to_string(result.model_kpt_count) +
                         " 个关键点，而当前方案需要 COCO 索引到 " +
                         std::to_string(max_coco_index) +
                         "。请把 ANNOTATION_KPT_MODE 改成 pose" +
                         std::to_string(result.model_kpt_count) +
                         "，或换用 17 点模型。";
        return result;
    }

    if (body.contains("persons") && body["persons"].is_array()) {
        for (const auto& person : body["persons"]) {
            if (!person.is_object()) continue;

            std::vector<http::Json> points;
            points.reserve(schema_.coco_index.size());
            for (int coco_position : schema_.coco_index) {
                double x = 0.0;
                double y = 0.0;
                double point_conf = 0.0;
                if (person.contains("keypoints") && person["keypoints"].is_array() &&
                    coco_position < static_cast<int>(person["keypoints"].size())) {
                    const auto& point = person["keypoints"][coco_position];
                    if (point.is_array()) {
                        if (point.size() > 0 && point[0].is_number()) {
                            x = point[0].get<double>();
                        }
                        if (point.size() > 1 && point[1].is_number()) {
                            y = point[1].get<double>();
                        }
                        if (point.size() > 2 && point[2].is_number()) {
                            point_conf = point[2].get<double>();
                        }
                    }
                }
                http::Json mapped = http::Json::object();
                mapped["x"] = x;
                mapped["y"] = y;
                mapped["visible"] = visible_from_conf(point_conf);
                points.push_back(std::move(mapped));
            }
            if (points.size() != static_cast<std::size_t>(schema_.keypoint_count)) {
                continue;  // 防御性检查
            }

            PrelabelPerson out;
            out.label = (person.contains("label") && person["label"].is_string())
                            ? person["label"].get<std::string>()
                            : "person";
            if (person.contains("score") && person["score"].is_number()) {
                out.score = person["score"].get<double>();
            }
            // bbox 缺失时按 [0,0,0,0]（与 Python 一致）：
            // 这种情况下框会在界面上表现为"零尺寸"，标注员一眼就能看到并手工修，
            // 比整体丢弃这个人更好（关键点初值仍然可用）。
            if (person.contains("bbox") && person["bbox"].is_array() &&
                person["bbox"].size() >= 4) {
                const auto& bbox = person["bbox"];
                for (int i = 0; i < 4; ++i) {
                    if (!bbox[i].is_number()) continue;
                    const double value = bbox[i].get<double>();
                    if (i == 0) out.x1 = value;
                    else if (i == 1) out.y1 = value;
                    else if (i == 2) out.x2 = value;
                    else out.y2 = value;
                }
            }
            out.keypoints = std::move(points);
            result.persons.push_back(std::move(out));
        }
    }

    result.available = true;
    if (result.persons.empty()) {
        result.message = "本帧没有检出可预标注的人（可能画面里没人，或置信度偏低）。";
    }
    return result;
}

}  // namespace app::services
