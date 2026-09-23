#pragma once
//   多模型分析结果的实时缓存（对应 Python 版 app/services/analysis_store.py）
//
// ============================================================================
// 与 detection_store 同样是"内存缓存 + 过期判断"，但有两处关键不同
// ============================================================================
//
// 1. **过期阈值是 15 秒，不是 8 秒。**
//    检测框是 4~5Hz（200ms 一次），8 秒没更新基本可以断定推理停了。
//    而多模型任务里人脸是 0.5fps、整体上报间隔 5 秒，
//    沿用 8 秒会让前端一直显示"已过期"并不断清空画面。
//    → 阈值不是随手取的，是跟着数据频率定的。
//
// 2. **除了整条记录的年龄，还要给每个任务各自算"落后多少"。**
//    `task_age_seconds[name] = 整条记录的年龄 + max(0, frame_ts - task_ts[name])`。
//    例：记录刚到，track 是 0.2 秒前的、depth 是 3 秒前的 ——
//    前端按任务各自的频率判断，就不会因为"depth 比 track 旧"误判成过期。
//    这个字段是前端正常显示的必要条件，不是锦上添花。
//
// 3. `task_catalog()` 是个**跨摄像头聚合**的特殊接口：
//    它以写死在本文件里的 5 个已知任务为骨架（保证顺序与中文名稳定），
//    再把 AI 侧上报的 available/reason/backend 覆盖上去。
//    写死一份的意义：AI 服务没起来时，前端仍要能显示"有这 5 个能力、当前未启用"，
//    而不是给用户一个空白面板。

#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "http_util.hpp"

namespace app::services {

// 见头文件说明第 1 点：放宽到 15 秒
constexpr double kAnalysisStaleAfterSeconds = 15.0;

class AnalysisStore {
public:
    void update(const std::string& camera_id, http::Json payload);

    std::optional<http::Json> get(const std::string& camera_id) const;
    std::vector<http::Json> get_all() const;

    // 任务清单：5 个已知任务 + AI 侧上报的可用性
    std::vector<http::Json> task_catalog() const;

    void clear();

private:
    // 与 DetectionStore 同样用 vector 保存插入顺序（Python dict 语义）
    using Entry = std::pair<std::string, http::Json>;
    std::vector<Entry> entries_;
    std::vector<double> received_at_;
    mutable std::mutex mutex_;

    static void decorate(http::Json& record, double received_at);
};

AnalysisStore& analysis_store();

}  // namespace app::services
