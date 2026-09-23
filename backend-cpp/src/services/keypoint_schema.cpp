#include "keypoint_schema.hpp"

#include <algorithm>
#include <array>

#include "../config.hpp"

namespace app::services {
namespace {

// ---------------------------------------------------------------------------
// COCO 17 关键点（0-based）
// ---------------------------------------------------------------------------
const char* const kCocoNames[] = {
    "nose",            // 0
    "left_eye",        // 1
    "right_eye",       // 2
    "left_ear",        // 3
    "right_ear",       // 4
    "left_shoulder",   // 5
    "right_shoulder",  // 6
    "left_elbow",      // 7
    "right_elbow",     // 8
    "left_wrist",      // 9
    "right_wrist",     // 10
    "left_hip",        // 11
    "right_hip",       // 12
    "left_knee",       // 13
    "right_knee",      // 14
    "left_ankle",      // 15
    "right_ankle",     // 16
};
constexpr int kCocoCount = 17;

// 骨架连线（0-based）。
//
// ⚠️ 注意：ultralytics 官方 coco-pose.yaml 里的 skeleton 是 **1-based**（历史遗留），
// 直接拿来做前端绘图会整体错位一格。所以这里自己维护一份 0-based 的。
// 这个坑在 Python 版的注释里专门写了，C++ 侧照抄原因，避免以后有人"顺手对齐官方配置"。
constexpr int kCocoSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12},  // 双腿 + 髋
    {5, 11},  {6, 12},                                 // 肩-髋
    {5, 6},                                            // 双肩
    {5, 7},   {6, 8}, {7, 9}, {8, 10},                 // 双臂
    {1, 2},   {0, 1}, {0, 2},                          // 眼
    {1, 3},   {2, 4},                                  // 耳
    {3, 5},   {4, 6},                                  // 耳-肩
};
constexpr int kCocoSkeletonCount = 19;

// 水平翻转时左右关键点如何交换。
//
// **必须写对**：YOLO 的姿态增强会做随机水平翻转。
// 如果 flip_idx 是恒等映射（默认值），翻转后"左肩"的标签会落在右肩上，
// 模型就会学出左右不一致的解剖结构 —— 而且训练不报错，只是效果变差。
constexpr int kCocoFlipIdx[] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15};

// 中文名，仅用于界面展示
const std::array<std::pair<const char*, const char*>, kCocoCount>& coco_names_zh() {
    static const std::array<std::pair<const char*, const char*>, kCocoCount> table{{
        {"nose", "鼻"},
        {"left_eye", "左眼"},
        {"right_eye", "右眼"},
        {"left_ear", "左耳"},
        {"right_ear", "右耳"},
        {"left_shoulder", "左肩"},
        {"right_shoulder", "右肩"},
        {"left_elbow", "左肘"},
        {"right_elbow", "右肘"},
        {"left_wrist", "左腕"},
        {"right_wrist", "右腕"},
        {"left_hip", "左髋"},
        {"right_hip", "右髋"},
        {"left_knee", "左膝"},
        {"right_knee", "右膝"},
        {"left_ankle", "左踝"},
        {"right_ankle", "右踝"},
    }};
    return table;
}

std::string zh_for(const std::string& name) {
    for (const auto& entry : coco_names_zh()) {
        if (name == entry.first) return entry.second;
    }
    return name;  // 与 Python 的 COCO_NAMES_ZH.get(name, name) 一致
}

// 标注方案预设：从 COCO 17 点里取哪些下标
struct Preset {
    const char* mode;
    const char* label;
    std::vector<int> source_index;
};

const std::vector<Preset>& presets() {
    static const std::vector<Preset> table{
        // 睡岗判定只用到鼻、双耳、双肩（见 ai-service/detector.py）。
        // 只标这 7 个点：标注量约为 17 点的 40%，输出通道从 56 降到 26。
        {"pose7", "精简 7 点（鼻 + 双眼 + 双耳 + 双肩）", {0, 1, 2, 3, 4, 5, 6}},
        {"pose17", "COCO 完整 17 点",
         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
    };
    return table;
}

}  // namespace

KptSchema resolve_kpt_schema(const std::string& requested_mode) {
    std::string mode = requested_mode;
    const Preset* preset = nullptr;
    for (const auto& entry : presets()) {
        if (mode == entry.mode) {
            preset = &entry;
            break;
        }
    }
    if (preset == nullptr) {
        // 配置写错时回退到 pose7，而不是让服务起不来。
        // 调用方（前端）会看到返回里的 mode 与配置不一致，可以据此提示。
        preset = &presets()[0];
        mode = "pose7";
    }

    KptSchema schema;
    schema.mode = mode;
    schema.label = preset->label;
    schema.coco_index = preset->source_index;

    // COCO 原索引 → 新索引
    std::vector<int> remap(kCocoCount, -1);
    for (std::size_t new_index = 0; new_index < schema.coco_index.size(); ++new_index) {
        remap[static_cast<std::size_t>(schema.coco_index[new_index])] =
            static_cast<int>(new_index);
    }

    for (int coco : schema.coco_index) {
        const std::string name = kCocoNames[coco];
        schema.names.push_back(name);
        schema.names_zh.push_back(zh_for(name));
    }
    schema.keypoint_count = static_cast<int>(schema.coco_index.size());
    schema.kpt_shape = {schema.keypoint_count, 3};

    // 只保留**两端都在这套关键点里**的连线。
    // 剪掉连线而不是补上占位点，是因为骨架只是可视化辅助：
    // 一根连到不存在点的线会让前端画到坐标原点，比不画更糟。
    for (int i = 0; i < kCocoSkeletonCount; ++i) {
        const int a = kCocoSkeleton[i][0];
        const int b = kCocoSkeleton[i][1];
        if (a < 0 || a >= kCocoCount || b < 0 || b >= kCocoCount) continue;
        if (remap[a] < 0 || remap[b] < 0) continue;
        schema.skeleton.push_back({remap[a], remap[b]});
    }

    for (int coco : schema.coco_index) {
        // 先按 COCO 的翻转映射找到"对应的另一个点"，再映射到新索引。
        // 顺序反了会得到错误结果（例如 pose7 下 remap[flip[0]] 与 flip[remap[0]] 并不等价）。
        schema.flip_idx.push_back(remap[kCocoFlipIdx[coco]]);
    }

    return schema;
}

http::Json kpt_schema_to_json(const KptSchema& schema) {
    using http::Json;
    Json out = Json::object();
    out["mode"] = schema.mode;
    out["label"] = schema.label;
    out["kpt_shape"] = schema.kpt_shape;
    out["keypoint_count"] = schema.keypoint_count;
    out["coco_index"] = schema.coco_index;
    out["names"] = schema.names;
    out["names_zh"] = schema.names_zh;
    out["skeleton"] = schema.skeleton;
    out["flip_idx"] = schema.flip_idx;
    return out;
}

}  // namespace app::services
