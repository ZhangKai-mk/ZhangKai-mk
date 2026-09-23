#pragma once
//   运行指标的实时缓存（对应 Python 版 app/services/metrics_store.py）
//
// ============================================================================
// 为什么只留"最新一份快照"
// ============================================================================
// 指标每 5 秒推一份完整快照，落库只会把库里塞满历史垃圾数据，
// 而运维真正关心的是"现在多少"。要看长期趋势应该上 Prometheus + Grafana，
// 而不是往业务库里堆时序数据。
//
// ⚠️ 这个"只留最新"的设计有一个**已知的坑**，而且真踩过：
//     ai-service/change/run_experiment.py 靠读这个接口来填基准测试表。
//     换了模型重启 AI 服务后，旧进程的最后一份快照还留在内存里，
//     于是它填的是**上一个模型**的数据。
//     现有缓解办法是比对快照里的 `weights` 字段是否符合预期
//     （见 run_experiment.py 的 _wait_for_stream_metrics）。
//     => C++ 版必须把 AI 服务传来的载荷**原样透传**，尤其不能丢
//        `weights` 这种"载荷里的字段"（它在 pydantic 里是声明字段，
//        但仍要保证位置与透传正确，否则老消费者会读不到）。
//
// 消费者是外部代码，不是本仓库内部约定：
//   - ai-service/change/run_experiment.py 读 metrics["weights"] 与
//     metrics["cameras"][cam]["push"]["ready_ms"]
//   - frontend/src/views/MultiModelView.vue 读 cameras 下的分段耗时
// 所以这里**不能**做任何字段裁剪或改名。

#include <mutex>
#include <optional>

#include "http_util.hpp"

namespace app::services {

class MetricsStore {
public:
    // 写入最新一份快照（调用方应已完成字段归一化）
    void update(http::Json payload);

    // 取最新快照，附带 age_seconds。
    // 注意：这里**没有** stale 字段 —— 检测框有 stale，指标没有，与 Python 一致。
    // 指标本来就只有 0.2Hz，8 秒内必然过期，用它做陈旧判断没有意义。
    std::optional<http::Json> get() const;

    void clear();

private:
    std::optional<http::Json> latest_;
    double received_at_ = 0.0;
    mutable std::mutex mutex_;
};

MetricsStore& metrics_store();

}  // namespace app::services
