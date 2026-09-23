#include "detection_store.hpp"

#include <chrono>
#include <cmath>

namespace app::services {
namespace {

// 注意：这里用的是 steady_clock（单调时钟），而 Python 版用的是 time.time()。
// 对本用途而言单调时钟更正确 —— 算的是"过了多久"，不是"绝对时刻"，
// 系统时间被 NTP 校正时不应该凭空产生一个负的 age_seconds。
// 对外表现完全一致（都是秒，保留两位小数），所以不影响兼容性。
double now_seconds() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

// Python 的 round(x, 2)。用它而不是 snprintf 格式化，
// 是为了让 JSON 里出现的是数值而不是字符串 —— 前端直接当数字用。
double round2(double value) {
    return std::round(value * 100.0) / 100.0;
}

}  // namespace

void DetectionStore::update(const std::string& camera_id, http::Json payload) {
    const double stamp = now_seconds();
    // 把 camera_id 写进记录本身，而不是只当查找用的 key。
    //
    // 为什么必须存进去：GET /api/v1/detections 返回的是一个**数组**，
    // 数组里的每个元素都必须自带 camera_id —— 前端拿到 5 个帧，
    // 全靠这个字段决定哪个框画到哪路视频上。
    // 只把 camera_id 当 map 的 key，数组一扁平化就丢了归属信息。
    // （Python 版同样是在 update() 里 `record["camera_id"] = camera_id`）
    payload["camera_id"] = camera_id;
    std::lock_guard<std::mutex> guard(mutex_);
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].first == camera_id) {
            // 覆盖内容但**保留位置** —— 与 Python dict 的语义一致
            entries_[i].second = std::move(payload);
            received_at_[i] = stamp;
            return;
        }
    }
    entries_.emplace_back(camera_id, std::move(payload));
    received_at_.push_back(stamp);
}

void DetectionStore::decorate(http::Json& record, double received_at) {
    const double age = now_seconds() - received_at;
    record["age_seconds"] = round2(age);
    record["stale"] = age > kStaleAfterSeconds;
    // 内部计时用的 received_at 不出现在响应里（与 Python 的 pop 一致）。
    //
    // ⚠️ 字段顺序：Python 版里 camera_id 是在 update() 中**追加**到 payload 末尾的，
    // 但 GET 接口的 response_model=DetectionFrameView 会用 pydantic 模型重建：
    //     DetectionFrameView(**record)
    // 重建后字段顺序变成模型声明顺序，即 camera_id 被提到**最前面**。
    // 实测确认（GET /api/v1/detections/cam_probe）：
    //     camera_id, frame_width, frame_height, alarm, alarm_type,
    //     detections, sleeping_progress, age_seconds, stale
    // 所以 C++ 侧在 API 层构造响应时必须按这个顺序，而不是复用 store 里的顺序。
    record.erase("received_at");
}

std::optional<http::Json> DetectionStore::get(const std::string& camera_id) const {
    std::lock_guard<std::mutex> guard(mutex_);
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].first == camera_id) {
            http::Json copy = entries_[i].second;
            const double stamp = received_at_[i];
            // decorate 会调 now_seconds()，不需要在锁内做耗时操作，但也就是一次
            // 时钟读取，留在锁内更简单且没有正确性风险
            decorate(copy, stamp);
            return copy;
        }
    }
    return std::nullopt;
}

std::vector<http::Json> DetectionStore::get_all() const {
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

void DetectionStore::clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    entries_.clear();
    received_at_.clear();
}

DetectionStore& detection_store() {
    // C++ 的局部 static 初始化是线程安全的（自 C++11 起由标准保证），
    // 所以这里不需要额外加锁
    static DetectionStore instance;
    return instance;
}

}  // namespace app::services
