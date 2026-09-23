#include "analysis_store.hpp"

#include <chrono>
#include <cmath>
#include <map>

namespace app::services {
namespace {

double now_seconds() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

double round2(double value) {
    return std::round(value * 100.0) / 100.0;
}

// 已知任务清单，与 AI 侧 ai-service/tasks/registry.py 的约定一致。
//
// ⚠️ 这里**故意**再写一份（而不是"从 AI 侧读"），原因见头文件第 3 点：
// AI 服务没启动时前端仍要能渲染出完整的能力面板。
// 顺序即前端面板的显示顺序，不要随意调整。
struct KnownTask {
    const char* name;
    const char* title;
    const char* description;
};

const KnownTask kKnownTasks[] = {
    {"depth", "深度估计", "单目深度：人与镜头的大致距离、近中远景占比"},
    {"face", "人脸检测（可选打码）", "只检测与打码，不做身份识别（合规）"},
    {"pose", "姿态识别", "17 关键点 + 坐/站/睡姿判定（睡岗链路的主依据）"},
    {"track", "目标跟踪", "给每个人分配跨帧稳定的 track_id"},
    {"reid", "跨镜重识别（ReID）", "外观特征跨摄像头关联同一个人（不使用人脸）"},
};

std::string opt_string(const http::Json& value, const std::string& fallback) {
    if (value.is_string()) return value.get<std::string>();
    return fallback;
}

}  // namespace

void AnalysisStore::update(const std::string& camera_id, http::Json payload) {
    const double stamp = now_seconds();
    // 与 detection_store 同理：camera_id 必须写进记录本身，
    // 因为 GET /api/v1/analysis 返回的是数组，每个元素要自带归属信息。
    payload["camera_id"] = camera_id;
    std::lock_guard<std::mutex> guard(mutex_);
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].first == camera_id) {
            entries_[i].second = std::move(payload);
            received_at_[i] = stamp;
            return;
        }
    }
    entries_.emplace_back(camera_id, std::move(payload));
    received_at_.push_back(stamp);
}

void AnalysisStore::decorate(http::Json& record, double received_at) {
    const double age = now_seconds() - received_at;

    // 顺序说明：Python 里是先 age_seconds / stale / task_count / task_age_seconds
    // 依次追加，再 pop received_at。但 GET 有 response_model=AnalysisFrameView，
    // pydantic 会用 AnalysisFrameView(**record) 重建，重排成模型声明顺序：
    //   camera_id, frame_ts, tasks, task_ts, task_meta,
    //   task_age_seconds, task_count, age_seconds, stale, <扩展字段>
    // 所以这里直接按 view 的顺序写，API 层就不用再重建一次。
    http::Json view = http::Json::object();
    view["camera_id"] = record.value("camera_id", "");
    view["frame_ts"] = record.contains("frame_ts") ? record["frame_ts"] : http::Json(nullptr);
    view["tasks"] = record.contains("tasks") ? record["tasks"] : http::Json::object();
    view["task_ts"] = record.contains("task_ts") ? record["task_ts"] : http::Json::object();
    view["task_meta"] = record.contains("task_meta") ? record["task_meta"] : http::Json::array();

    // 每个任务自己的"落后多少"。
    // frame_ts / task_ts 都来自 AI 侧（epoch 秒），是同一套时钟，可以直接相减；
    // 而 age 用的是本进程的 steady_clock —— 两者不在同一时间轴上，
    // 但这里只是把"多久以前收到"和"收到时它已经滞后多久"相加，量纲一致，语义正确。
    http::Json task_ages = http::Json::object();
    const double frame_ts = record.contains("frame_ts") && record["frame_ts"].is_number()
                                ? record["frame_ts"].get<double>()
                                : 0.0;
    if (record.contains("task_ts") && record["task_ts"].is_object()) {
        for (auto it = record["task_ts"].begin(); it != record["task_ts"].end(); ++it) {
            double lag = 0.0;
            if (it.value().is_number()) {
                lag = std::max(0.0, frame_ts - it.value().get<double>());
            }
            task_ages[it.key()] = round2(age + lag);
        }
    }
    view["task_age_seconds"] = std::move(task_ages);

    view["task_count"] = record.contains("tasks") && record["tasks"].is_object()
                             ? static_cast<int>(record["tasks"].size())
                             : 0;
    view["age_seconds"] = round2(age);
    view["stale"] = age > kAnalysisStaleAfterSeconds;

    // extra="allow"：AI 侧多带的字段要透出去，放在声明字段之后
    for (auto it = record.begin(); it != record.end(); ++it) {
        const std::string& key = it.key();
        if (key == "camera_id" || key == "frame_ts" || key == "tasks" ||
            key == "task_ts" || key == "task_meta" || key == "received_at") {
            continue;
        }
        view[key] = it.value();
    }
    record = std::move(view);
}

std::optional<http::Json> AnalysisStore::get(const std::string& camera_id) const {
    std::lock_guard<std::mutex> guard(mutex_);
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].first == camera_id) {
            http::Json copy = entries_[i].second;
            const double stamp = received_at_[i];
            decorate(copy, stamp);
            return copy;
        }
    }
    return std::nullopt;
}

std::vector<http::Json> AnalysisStore::get_all() const {
    std::lock_guard<std::mutex> guard(mutex_);
    std::vector<http::Json> out;
    out.reserve(entries_.size());
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        http::Json copy = entries_[i].second;
        decorate(copy, received_at_[i]);
        out.push_back(std::move(copy));
    }
    return out;
}

std::vector<http::Json> AnalysisStore::task_catalog() const {
    // 聚合**所有**摄像头最近一次上报里的 task_meta。
    // 同一任务被多个摄像头报过时，后报的字段覆盖先报的
    // （Python 用 setdefault(name, {}).update(item) 累积，语义相同）。
    std::vector<std::pair<std::string, http::Json>> order;  // 保持首次出现的顺序
    std::map<std::string, http::Json> reported;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (const auto& entry : entries_) {
            if (!entry.second.contains("task_meta") ||
                !entry.second["task_meta"].is_array()) {
                continue;
            }
            for (const auto& item : entry.second["task_meta"]) {
                if (!item.is_object() || !item.contains("name") ||
                    !item["name"].is_string()) {
                    continue;
                }
                const std::string name = item["name"].get<std::string>();
                if (reported.find(name) == reported.end()) {
                    reported[name] = http::Json::object();
                    order.emplace_back(name, http::Json());
                }
                for (auto it = item.begin(); it != item.end(); ++it) {
                    reported[name][it.key()] = it.value();
                }
            }
        }
    }

    std::vector<http::Json> catalog;
    std::vector<std::string> seen;

    // 第一轮：5 个已知任务为骨架，保证顺序与中文名稳定
    for (const auto& known : kKnownTasks) {
        const std::string name = known.name;
        seen.push_back(name);

        http::Json merged = http::Json::object();
        merged["name"] = name;
        merged["title"] = known.title;
        merged["description"] = known.description;

        const auto it = reported.find(name);
        if (it != reported.end()) {
            // 排除 name/title：它们是"显示用什么"的骨架字段，以本地定义为准。
            // description 允许被覆盖（AI 侧可能给出更具体的说明），
            // 且因为键已存在，nlohmann 的 ordered_json 会**原位更新**，
            // 顺序仍保持 name, title, description —— 与 Python dict 行为一致。
            for (auto field = it->second.begin(); field != it->second.end(); ++field) {
                if (field.key() == "name" || field.key() == "title") continue;
                merged[field.key()] = field.value();
            }
        }
        merged["reported"] = (it != reported.end());
        catalog.push_back(std::move(merged));
    }

    // 第二轮：AI 侧报了但本地不认识的任务也要透出来。
    // 现场自己加一个任务时不应该被后端吞掉。
    //
    // ⚠️ Python 版这里是 `{"name":..., "title":..., "description":"AI 侧上报的自定义任务",
    //    "reported": True, **item}` —— `**item` 在最**后**，所以 item 里的同名字段
    //    会覆盖前面写死的默认值（包括 description）。必须照抄这个优先级。
    for (const auto& entry : order) {
        const std::string& name = entry.first;
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
        const http::Json& item = reported[name];

        http::Json merged = http::Json::object();
        merged["name"] = name;
        merged["title"] = opt_string(item.value("title", http::Json()), name);
        merged["description"] = "AI 侧上报的自定义任务";
        merged["reported"] = true;
        for (auto field = item.begin(); field != item.end(); ++field) {
            merged[field.key()] = field.value();
        }
        catalog.push_back(std::move(merged));
    }

    return catalog;
}

void AnalysisStore::clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    entries_.clear();
    received_at_.clear();
}

AnalysisStore& analysis_store() {
    static AnalysisStore instance;
    return instance;
}

}  // namespace app::services
