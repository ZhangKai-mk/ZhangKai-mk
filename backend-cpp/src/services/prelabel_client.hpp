#pragma once
//   AI 预标注客户端（对应 Python 版 app/services/prelabel_service.py）
//
// ============================================================================
// 为什么要单独一个客户端，而不是在后端里再加载一份模型
// ============================================================================
// 1. 模型只在 AI 服务进程里加载着。后端再加载一份要多占几百 MB 内存，
//    还要把 onnxruntime / opencv 拖进后端的依赖 —— 后端只需要一个 HTTP 客户端。
// 2. 走 HTTP 是**服务端到服务端**，不经过浏览器，因此不受跨域限制。
//
// ============================================================================
// 最重要的一条设计：AI 服务不可用时**返回 available=false，而不是抛错**
// ============================================================================
// 预标注只是"提效手段"，不是标注流程的必要环节。
// 如果它抛错，AI 服务一挂，人工标注也跟着用不了 —— 那就把"可选优化"
// 变成了"单点故障"。
//
// 与之配套的是 `_visible_from_conf`：低置信度的点标成"未标/遮挡"，
// 而不是硬塞一个坐标。把模型瞎猜的点当真值存下去，等于往训练集里注入噪声，
// 而且这种噪声在训练日志里**完全看不出来**（loss 照常下降，只是模型学偏了）。

#include <optional>
#include <string>
#include <vector>

#include "http_util.hpp"
#include "keypoint_schema.hpp"

namespace app::services {

// 预标注的置信度 → 关键点状态
constexpr double kConfLabeled = 0.50;   // ≥ 该值：按"已标可见"预填
constexpr double kConfOccluded = 0.30;  // ≥ 该值：按"已标但遮挡"预填；更低视为未标

// 预标注是同步请求，标注员在等。给一个不算长的超时，失败就让他手工标。
constexpr int kPrelabelTimeoutSec = 20;
// 探活要快：它只用来决定"要不要走预标注"，不该让导入流程卡住
constexpr int kPrelabelHealthTimeoutSec = 3;

struct PrelabelPerson {
    std::string label = "person";
    double score = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    std::vector<http::Json> keypoints;  // {x, y, visible}
};

struct PrelabelResult {
    bool available = false;
    std::string message;
    int model_kpt_count = 0;
    std::vector<PrelabelPerson> persons;
};

struct PrelabelHealth {
    bool available = false;
    int model_kpt_count = 0;
    std::string message;
};

class PrelabelClient {
public:
    PrelabelClient(std::string url, const KptSchema& schema)
        : url_(std::move(url)), schema_(schema) {
        while (!url_.empty() && url_.back() == '/') url_.pop_back();
    }

    // 探测 AI 预标注服务是否可用。任何异常都转成 available=false。
    PrelabelHealth health() const;

    // 请求预标注。conf 是模型置信度阈值。
    PrelabelResult prelabel(const std::string& image_base64, double conf) const;

    static int visible_from_conf(double confidence) {
        if (confidence >= kConfLabeled) return kVisibleLabeled;
        if (confidence >= kConfOccluded) return kVisibleOccluded;
        return kVisibleNotLabeled;
    }

private:
    std::string url_;
    KptSchema schema_;
};

}  // namespace app::services
