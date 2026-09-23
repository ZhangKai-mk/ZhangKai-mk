"""姿态关键点的定义（COCO 顺序 + 精简子集）。

为什么要有这个模块：
    "关键点"不是一个数字，而是一套**有序**的约定：
    第 0 个点必须是鼻、第 5 个必须是左肩…… 前端画骨架、后端导出数据集、
    AI 预标注把 17 点映射成 7 点、训练脚本写 flip_idx，
    这四处必须用**同一份定义**，否则会出现"能训但学不出来"的隐蔽错误。

关键设计：精简子集只从 COCO 17 点里**按下标取子集**，不重新排序。
    这样 COCO 索引与新索引可以互相映射，
    并且 detector.py 的睡岗规则（鼻=0 / 双眼=1,2 / 双耳=3,4 / 双肩=5,6）
    在 7 点模型下**一行都不用改**。
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# COCO 17 关键点（0-based）
# ---------------------------------------------------------------------------
COCO_NAMES: List[str] = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

# 骨架连线（0-based）。
# 注意：ultralytics 官方 coco-pose.yaml 里的 skeleton 是 1-based（历史遗留），
# 用在前端绘图会整体错位一格，所以这里自己维护一份 0-based 的。
COCO_SKELETON: List[List[int]] = [
    [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],  # 双腿 + 髋
    [5, 11], [6, 12],                                   # 肩-髋
    [5, 6],                                             # 双肩
    [5, 7], [6, 8], [7, 9], [8, 10],                    # 双臂
    [1, 2], [0, 1], [0, 2],                             # 眼
    [1, 3], [2, 4],                                     # 耳
    [3, 5], [4, 6],                                     # 耳-肩
]

# 水平翻转时左右关键点如何交换。
# 必须写对：YOLO 的姿态增强会做随机水平翻转，
# 若 flip_idx 是恒等映射（默认），翻转后"左肩"的标签会落在右肩上，
# 模型就会学出左右不一致的解剖结构 —— 而且训练不报错，只是效果变差。
COCO_FLIP_IDX: List[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# 中文名，仅用于界面展示
COCO_NAMES_ZH: Dict[str, str] = {
    "nose": "鼻",
    "left_eye": "左眼",
    "right_eye": "右眼",
    "left_ear": "左耳",
    "right_ear": "右耳",
    "left_shoulder": "左肩",
    "right_shoulder": "右肩",
    "left_elbow": "左肘",
    "right_elbow": "右肘",
    "left_wrist": "左腕",
    "right_wrist": "右腕",
    "left_hip": "左髋",
    "right_hip": "右髋",
    "left_knee": "左膝",
    "right_knee": "右膝",
    "left_ankle": "左踝",
    "right_ankle": "右踝",
}

# ---------------------------------------------------------------------------
# 标注方案预设：从 COCO 17 点里取哪些下标
# ---------------------------------------------------------------------------
KPT_PRESETS: Dict[str, Dict] = {
    # 睡岗判定只用到鼻、双耳、双肩（见 ai-service/detector.py）。
    # 只标这 7 个点：标注量约为 17 点的 40%，输出通道从 56 降到 26。
    "pose7": {
        "source_index": [0, 1, 2, 3, 4, 5, 6],
        "label": "精简 7 点（鼻 + 双眼 + 双耳 + 双肩）",
    },
    "pose17": {
        "source_index": list(range(17)),
        "label": "COCO 完整 17 点",
    },
}

# 关键点状态值（与 YOLO 的 v 定义一致）
VISIBLE_NOT_LABELED = 0   # 未标 → 训练时该点被忽略，不产生 loss
VISIBLE_OCCLUDED = 1      # 已标但被遮挡
VISIBLE_LABELED = 2       # 已标且可见


def resolve_kpt_schema(mode: str) -> Dict:
    """把预设展开成前后端共用的完整定义。"""
    preset = KPT_PRESETS.get(mode)
    if preset is None:
        # 配置写错时不要让服务起不来，回退到默认并让调用方自己提示
        preset = KPT_PRESETS["pose7"]
        mode = "pose7"

    source_index: List[int] = list(preset["source_index"])
    # COCO 原索引 → 新索引
    remap = {old: new for new, old in enumerate(source_index)}

    names = [COCO_NAMES[index] for index in source_index]
    # 只保留两端都在这套关键点里的连线
    skeleton = [
        [remap[a], remap[b]] for a, b in COCO_SKELETON if a in remap and b in remap
    ]
    flip_idx = [remap[COCO_FLIP_IDX[index]] for index in source_index]

    return {
        "mode": mode,
        "label": preset["label"],
        "kpt_shape": [len(source_index), 3],
        "keypoint_count": len(source_index),
        # 新索引 → COCO 原索引。AI 预标注（输出 COCO 17 点）靠它取子集。
        "coco_index": source_index,
        "names": names,
        "names_zh": [COCO_NAMES_ZH.get(name, name) for name in names],
        "skeleton": skeleton,
        "flip_idx": flip_idx,
    }


def current_schema() -> Dict:
    """当前生效的方案。

    放在这里而不是各 service 里，是为了让"方案的唯一来源"就是本模块；
    service 之间就不需要互相 import（那样很容易写出循环导入）。
    """
    from app.config import settings

    return resolve_kpt_schema(settings.ANNOTATION_KPT_MODE)
