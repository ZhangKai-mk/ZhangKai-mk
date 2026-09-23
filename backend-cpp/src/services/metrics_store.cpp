#include "metrics_store.hpp"

#include <chrono>
#include <cmath>

namespace app::services {
namespace {

double now_seconds() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

double round2(double value) {
    return std::round(value * 100.0) / 100.0;
}

}  // namespace

void MetricsStore::update(http::Json payload) {
    const double stamp = now_seconds();
    std::lock_guard<std::mutex> guard(mutex_);
    latest_ = std::move(payload);
    received_at_ = stamp;
}

std::optional<http::Json> MetricsStore::get() const {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!latest_.has_value()) return std::nullopt;
    http::Json result = *latest_;
    result["age_seconds"] = round2(now_seconds() - received_at_);
    result.erase("received_at");
    // 字段顺序说明：age_seconds 是**追加在末尾**的。
    // Python 版 GET /metrics 没有 response_model，直接把 store 里的 dict 返回，
    // 所以顺序就是"声明字段 → 扩展字段 → age_seconds"。
    // 归一化在 api/metrics.cpp 的 POST 里做，这里只负责追加。
    return result;
}

void MetricsStore::clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    latest_.reset();
    received_at_ = 0.0;
}

MetricsStore& metrics_store() {
    static MetricsStore instance;
    return instance;
}

}  // namespace app::services
