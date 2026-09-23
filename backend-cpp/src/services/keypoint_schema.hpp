#pragma once
//   姿态关键点的定义（对应 Python 版 app/keypoint_schema.py）
//
// ============================================================================
// 为什么关键点需要一份"唯一定义源"
// ============================================================================
// "关键点"不是一个数字，而是一套**有序**的约定：
// 第 0 个点必须是鼻、第 5 个必须是左肩……
//
// 有四处代码依赖这个顺序：
//     1. 前端画骨架（连线两端用下标表示）
//     2. 后端导出 YOLO 数据集（每行按顺序写 K 组 x y visible）
//     3. AI 预标注（模型输出 COCO 17 点，要按下标取子集）
//     4. 训练脚本的 flip_idx（水平翻转时左右点如何交换）
//
// 四处各写一份，就会出现"能训但学不出来"的隐蔽错误：
// 训练不报错、日志也正常，只是效果莫名地差。
//
// 关键设计：精简子集只从 COCO 17 点里**按下标取子集**，不重新排序。
// 这样 COCO 索引与新索引可以互相映射，而 ai-service/detector.py 的睡岗规则
// （鼻=0 / 双眼=1,2 / 双耳=3,4 / 双肩=5,6）在 7 点模型下**一行都不用改**。

#include <string>
#include <vector>

#include "http_util.hpp"

namespace app::services {

// 关键点状态值（与 YOLO 的 v 定义一致）
constexpr int kVisibleNotLabeled = 0;  // 未标 → 训练时该点被忽略，不产生 loss
constexpr int kVisibleOccluded = 1;    // 已标但被遮挡
constexpr int kVisibleLabeled = 2;     // 已标且可见

// 展开后的完整方案，对应 Python 的 resolve_kpt_schema() 返回值。
// 用结构体而不是 Json，是因为这些字段在后端逻辑里都要参与计算
// （coco_index 用来取子集、keypoint_count 用来校验个数），
// 只在最后输出给接口时转成 JSON。
struct KptSchema {
    std::string mode;
    std::string label;
    int keypoint_count = 0;
    std::vector<int> kpt_shape;       // [K, 3]
    std::vector<int> coco_index;      // 新索引 → COCO 原索引
    std::vector<std::string> names;
    std::vector<std::string> names_zh;
    std::vector<std::vector<int>> skeleton;  // 每项是 [a, b] 两个新索引
    std::vector<int> flip_idx;
};

// 未知 mode 时**不抛异常**，回退到 pose7 并把 mode 改成 "pose7"
// （与 Python 一致：配置写错不该让服务起不来）
KptSchema resolve_kpt_schema(const std::string& mode);

// 转成 app/annotations/schema 接口要返回的 JSON。
// 字段顺序 = Python 版 KeypointSchema 的声明顺序：
//   mode, label, kpt_shape, keypoint_count, coco_index,
//   names, names_zh, skeleton, flip_idx
http::Json kpt_schema_to_json(const KptSchema& schema);

}  // namespace app::services
