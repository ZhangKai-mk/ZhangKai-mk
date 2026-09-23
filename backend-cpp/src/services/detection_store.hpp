#pragma once
//   最新检测结果的实时缓存（对应 Python 版 app/services/detection_store.py）
//
// ============================================================================
// 为什么检测框不落库
// ============================================================================
// 检测框是"高频、短生命周期"的数据：5 路摄像头 × 每秒约 4~5 次 ≈ 每秒 20 次写入。
// 如果落库，数据库会被无意义的瞬时数据淹没，而前端真正需要的只是"最近一帧的结果"。
//
// 所以采用内存缓存 + 过期判断：
//   - AI 服务写入最新结果；
//   - 前端按 5Hz 轮询读取；
//   - 超过 STALE_AFTER_SECONDS 未更新就标记 stale，前端应**清空画布上的框**，
//     而不是让一批"冻结的旧框"继续挂在画面上误导值班员。
//
// ============================================================================
// ⚠️ 线程模型：这是与 Python 版最本质的一处差异
// ============================================================================
// Python 版是单事件循环，所有 handler 天然串行执行，所以
// `threading.Lock` 只是"以防万一"。而 C++ 版有 8 个 HTTP 工作线程**真并发**，
// 同时还有 Redis 补录线程在跑 —— 锁是**必需**的，不是保险。
//
// 这里的并发形态：
//   - 写：AI 服务按 4~5Hz 调 POST /detections/{camera_id}（可能多路同时在写）
//   - 读：前端按 5Hz 调 GET /detections/{camera_id}
// 读多写多，但临界区都只是"拷贝一个 JSON 对象"，所以一把 mutex 足够，
// 不需要读写锁（用读写锁反而会因为写频繁而收益甚微）。

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "http_util.hpp"

namespace app::services {

// 超过这个时间没有新结果，就认为推理已停止
constexpr double kStaleAfterSeconds = 8.0;

class DetectionStore {
public:
    // 写入某路摄像头的最新结果（payload 应是已归一化过的完整帧）
    void update(const std::string& camera_id, http::Json payload);

    // 取某路的最新结果（已附加 age_seconds / stale）
    std::optional<http::Json> get(const std::string& camera_id) const;

    // 取全部摄像头的最新结果
    std::vector<http::Json> get_all() const;

    // 清空（测试用）
    void clear();

private:
    // 用 vector 保存 insertion order：Python 的 dict 保证"先插入的在前"，
    // 而且**对已存在的 key 赋值不会改变位置**。C++ 的 std::map 会按 key 排序、
    // unordered_map 完全无序，两者都对不上。
    // 摄像头只有 5 路，线性查找的代价可以忽略。
    using Entry = std::pair<std::string, http::Json>;
    std::vector<Entry> entries_;
    // received_at 单独存，不塞进 payload —— 否则它会出现在响应里
    std::vector<double> received_at_;
    mutable std::mutex mutex_;

    static void decorate(http::Json& record, double received_at);
};

// 全局单例。整个后端进程共享一份（也因此**后端必须单进程**，
// 开多 worker 会变成每个 worker 各存各的，前端轮询到的框会来回跳）。
DetectionStore& detection_store();

}  // namespace app::services
