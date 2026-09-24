#!/usr/bin/env python
"""B0 探针：知识蒸馏可行性诊断（只读，不动 .env / 不重启服务 / 不写既有实验结果）。

============================================================================
为什么要先跑这个脚本
============================================================================
在线蒸馏（路线 B）要成立，必须同时满足三个**可以事先验证**的前提，
缺任何一个，实现方式就得换（不是"跑起来再说"就能补救的）：

  ① head 原始输出能按通道对齐
     teacher(17 点) 与 student(7 点) 的 head 在训练模式下输出的张量形状
     必须只差关键点那一段，box / cls 两段要能一一对应。

  ② 关键点通道的**语义**对齐（本方案最核心的一条）
     student 的第 i 个关键点通道 ← teacher 的第 i 个关键点通道（i < 7）。
     这一条不能靠"看代码觉得对"来确认：把 teacher 的 51 行关键点卷积核
     按前 21 行切片灌进 student，如果映射错了，关键点会整体错位到
     别人的部位上去（例如把"耳朵"学成"膝盖"）。所以这里做双变体对照：
     正确切片 vs 故意错位切片，用像素误差量出差别。

  ③ 训练循环允许替换损失函数
     蒸馏项必须挂在 criterion 上（它拿得到计算图），挂在 callback 上
     只能拿到标量 loss 值、没有梯度，是做不成的。所以要去读
     ultralytics 的源码，找出 criterion 的赋值位置与 on_train_start 的
     先后顺序，给出可用的注入点。

  （实测补充）ultralytics 8.4.147 的 Pose head 在 training 模式下返回的是
  dict：{boxes(64,A), scores(1,A), kpts(3K,A), feats[P3,P4,P5]}，
  锚点已经跨尺度 flatten 好（A=8400）。也就是说蒸馏要做的是
  **整张量逐元素对齐**，不需要自己处理多尺度 concat 顺序；
  中间层特征也在 dict 里，**不需要注册 forward hook**。

另外顺带做一次 **teacher 体检**：student 的能力上限就是 teacher，
teacher 本身在目标场景上要是不准，蒸馏出来的东西没有意义。
（这一步就是原方案里的 A1，1 分钟，产出"teacher 配不配当老师"的证据表。）

============================================================================
用法
============================================================================
    cd ai-service
    python change/kd/probe.py                    # 全部章节
    python change/kd/probe.py --section shapes   # 只看某几节
    python change/kd/probe.py --section teacher --frames 300:320

产物：控制台报告 + change/kd/reports/b0_probe.json / b0_probe.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

# ultralytics 会自动补装/升级依赖，实测会把 GPU 版 onnxruntime 换成 CPU-only 版。
# 必须在 import ultralytics 之前关掉。
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent

# 复用既有脚本的能力，而不是复制一份实现（迁移逻辑必须与线上口径一致）
for _path in (CHANGE_DIR, AI_SERVICE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TEACHER_PT = AI_SERVICE_DIR / "models" / "yolov8n-pose.pt"
STUDENT_YAML = CHANGE_DIR / "yolov8n-pose7-relu.yaml"
ANNOTATION_DATA = CHANGE_DIR / "data" / "annotations"
FRAMES_DIR = PROJECT_ROOT / "output3"
REPORTS_DIR = KD_DIR / "reports"

TEACHER_KPT_SHAPE = (17, 3)
STUDENT_KPT_SHAPE = (7, 3)
IMGSZ = 640

# 7 个关键点的名字（与 backend/app/keypoint_schema.py 一致，报告里按名字打误差）
KPT_NAMES_7 = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
               "left_shoulder", "right_shoulder")

ALL_SECTIONS = ("env", "shapes", "kpt", "loss", "feature", "teacher")


# ===========================================================================
# 小工具
# ===========================================================================
def pick_device(requested: str = "") -> str:
    """训练/推理设备。默认用 GPU：teacher 体检要在 20 帧上跑，CPU 会慢一个量级。"""
    if requested:
        return requested
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def torch_device(device: str) -> str:
    """ultralytics 用 '0' 表示第一块 GPU，但 torch 建张量只认 'cuda:0'。

    这个差别很小但会让探针直接崩（实测：Invalid device string: '0'），
    所以统一在这里转换，推理入口仍传 ultralytics 口径的字符串。
    """
    if not device or device == "cpu":
        return "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    return device


def describe(value: Any, depth: int = 0) -> str:
    """把嵌套的 tensor / list / tuple / dict 形状压成一行，便于写进报告。

    必须支持 dict：ultralytics 8.4 的 head 在 training 模式下返回的是
    dict（不是早期版本的 list），蒸馏要按 key 取张量，所以键名本身就是结论。
    """
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return f"Tensor{tuple(value.shape)}"
    if isinstance(value, dict):
        if depth >= 3:
            return "{...}"
        inner = ", ".join(f"{key}: {describe(item, depth + 1)}" for key, item in value.items())
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(describe(item, depth + 1) for item in value)
        return f"{type(value).__name__}[{inner}]"
    return type(value).__name__


def load_teacher():
    from ultralytics import YOLO

    return YOLO(str(TEACHER_PT))


def build_student(relu: bool):
    """建 7 点 student。relu=True 时先打激活补丁再建模型（顺序错了补丁不生效）。

    注意 Conv.default_act 是**类属性**，改完必须在同一进程里恢复，
    否则后面再建的模型（哪怕只是想看形状）也会被一起改成 ReLU，
    报告里的数字就不可信了。
    """
    import torch.nn as nn

    from ultralytics.nn.modules import Conv

    import train_pose_annotations as tpa

    if not relu:
        return tpa.build_model(STUDENT_YAML, relu=False)

    original = getattr(Conv, "default_act", None)
    Conv.default_act = nn.ReLU(inplace=True)
    try:
        return tpa.build_model(STUDENT_YAML, relu=False)  # 激活已由上面的补丁改掉
    finally:
        if original is not None:
            Conv.default_act = original


def activation_counts(model) -> Dict[str, int]:
    """统计激活函数个数。

    必须用 remove_duplicate=False：换 ReLU 的方式是把同一个 nn.ReLU 实例
    赋给 Conv.default_act（类属性），所有卷积层**共享同一个实例**，
    默认的 modules() 会去重，数出来只有 1 个，看起来像"没生效"。
    """
    import torch.nn as nn

    return {
        "ReLU": sum(1 for _name, m in model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.ReLU)),
        "SiLU": sum(1 for _name, m in model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.SiLU)),
    }


def head_branch_channels(head) -> Dict[str, List[Optional[int]]]:
    """读出 head 三个分支每个尺度最后一层的输出通道数。

    Pose 头结构（ultralytics）：
        cv2 → box 分支，输出 4*reg_max（默认 64）
        cv3 → cls 分支，输出 nc（pose 模型恒为 1）
        cv4 → kpt 分支，输出 3*K（17 点 = 51，7 点 = 21）
    """
    result: Dict[str, List[Optional[int]]] = {}
    for branch in ("cv2", "cv3", "cv4"):
        modules = getattr(head, branch, None)
        if modules is None:
            continue
        per_scale: List[Optional[int]] = []
        for sequential in modules:
            last = sequential[-1] if hasattr(sequential, "__getitem__") else None
            per_scale.append(getattr(last, "out_channels", None))
        result[branch] = per_scale
    return result


def _alignment_table(teacher_raw: Any, student_raw: Any) -> List[Dict[str, Any]]:
    """逐键比较 teacher / student 的 raw 输出，给出"能不能直接对齐"的结论表。

    为什么值得单独成表：蒸馏 loss 的写法完全取决于这张表。
    形状一致 = 直接逐元素算损失；只差关键点通道 = 切片后算损失；
    形状完全对不上 = 得先想清楚语义，不能硬凑。
    """
    rows: List[Dict[str, Any]] = []
    if not isinstance(teacher_raw, dict) or not isinstance(student_raw, dict):
        return [{"error": f"raw 输出不是 dict（teacher {type(teacher_raw).__name__} / "
                           f"student {type(student_raw).__name__}），需要按实际类型重建对齐逻辑"}]

    for key in ("boxes", "scores", "kpts", "feats"):
        if key not in teacher_raw or key not in student_raw:
            continue
        teacher_value, student_value = teacher_raw[key], student_raw[key]
        row: Dict[str, Any] = {
            "key": key,
            "teacher": describe(teacher_value),
            "student": describe(student_value),
            "identical": describe(teacher_value) == describe(student_value),
        }
        if key == "feats" and isinstance(teacher_value, (list, tuple)) and isinstance(student_value, (list, tuple)):
            row["per_level_match"] = [
                tuple(a.shape) == tuple(b.shape) for a, b in zip(teacher_value, student_value)
            ]
        if key == "kpts" and hasattr(teacher_value, "shape") and hasattr(student_value, "shape"):
            row["row_slice"] = f"0:{student_value.shape[1]}（= 前 7 个关键点的 x,y,conf）"
        rows.append(row)
    return rows


def forward_head(model, device: str, training: bool):
    """跑一次前向，拿到 head 的**原始输出**（蒸馏就是在这个张量上做对齐）。

    注意两点（都实测踩过）：
      1. ultralytics 从 yaml 建出来的模型默认在 CPU 上，而这里要按 device 建输入张量，
         不把模型搬到同一设备会报 "Input type (cuda) and weight type (cpu) should be the same"。
      2. 必须调 `model(blob)`（BaseModel.forward → _predict_once），**不能**直接调
         `model.model(blob)`：后者是裸 nn.Sequential，中间层的 Concat 需要的是
         "上一层的多路输出"这种由 f 索引机制维护的结构，直接调会报
         "cat(): argument 'tensors' must be tuple of Tensors"。
    """
    import torch

    model.to(torch_device(device))
    model.train() if training else model.eval()
    blob = torch.zeros(1, 3, IMGSZ, IMGSZ, device=torch_device(device))
    with torch.no_grad():
        return model(blob)


# ===========================================================================
# ① 环境
# ===========================================================================
def probe_env(device: str, args) -> Dict[str, Any]:
    import torch
    import ultralytics

    info: Dict[str, Any] = {
        "device": device,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "ultralytics": ultralytics.__version__,
        "teacher": str(TEACHER_PT),
        "teacher_exists": TEACHER_PT.is_file(),
        "student_yaml": str(STUDENT_YAML),
        "student_yaml_exists": STUDENT_YAML.is_file(),
        "frames_dir": str(FRAMES_DIR),
        "frames_total": len(list(FRAMES_DIR.glob("*.jpg"))) if FRAMES_DIR.is_dir() else 0,
        "annotation_dir": str(ANNOTATION_DATA),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    return info


# ===========================================================================
# ② head 原始输出形状 / 通道对齐表
# ===========================================================================
def probe_shapes(device: str, args) -> Dict[str, Any]:
    teacher = load_teacher()
    teacher_model = teacher.model
    teacher_head = teacher_model.model[-1]

    student_silu = build_student(relu=False)
    student_relu = build_student(relu=True)

    payload: Dict[str, Any] = {
        "teacher_head_class": type(teacher_head).__name__,
        "teacher_head_attrs": {
            "nc": getattr(teacher_head, "nc", None),
            "reg_max": getattr(teacher_head, "reg_max", None),
            "kpt_shape": list(getattr(teacher_head, "kpt_shape", []) or []),
            "nk": getattr(teacher_head, "nk", None),
            "nl": getattr(teacher_head, "nl", None),
            "f": list(getattr(teacher_head, "f", []) or []),
        },
        "teacher_branch_channels": head_branch_channels(teacher_head),
    }

    teacher_raw: Any = None
    student_raw: Any = None
    for label, model in (("teacher", teacher_model), ("student_silu", student_silu.model),
                         ("student_relu", student_relu.model)):
        head = model.model[-1]
        payload[f"{label}_head_class"] = type(head).__name__
        payload[f"{label}_kpt_shape"] = list(getattr(head, "kpt_shape", []) or [])
        payload[f"{label}_nk"] = getattr(head, "nk", None)
        payload[f"{label}_branches"] = head_branch_channels(head)
        payload[f"{label}_activations"] = activation_counts(model)

        train_out = forward_head(model, device, training=True)
        eval_out = forward_head(model, device, training=False)
        payload[f"{label}_raw_train"] = describe(train_out)
        payload[f"{label}_raw_eval"] = describe(eval_out)
        if label == "teacher":
            teacher_raw = train_out
        elif label == "student_silu":
            student_raw = train_out

    # 通道对齐表：只有"关键点段"的长度不同，其余必须逐段相等
    def segments(branches: Dict[str, List[Optional[int]]], index: int) -> Dict[str, Optional[int]]:
        return {name: (values[index] if values else None) for name, values in branches.items()}

    teacher_branches = payload["teacher_branches"]
    student_branches = payload["student_silu_branches"]
    per_scale: List[Dict[str, Any]] = []
    for index in range(len(teacher_branches.get("cv2", []))):
        t_seg = segments(teacher_branches, index)
        s_seg = segments(student_branches, index)
        total_t = None
        total_s = None
        if all(t_seg.get(k) is not None for k in ("cv2", "cv3", "cv4")):
            total_t = sum(t_seg[k] for k in ("cv2", "cv3", "cv4"))
            total_s = sum(s_seg[k] for k in ("cv2", "cv3", "cv4"))
        per_scale.append({
            "scale": index,
            "teacher": t_seg,
            "student": s_seg,
            "teacher_total": total_t,
            "student_total": total_s,
            "box_match": t_seg.get("cv2") == s_seg.get("cv2"),
            "cls_match": t_seg.get("cv3") == s_seg.get("cv3"),
            "kpt_teacher_minus_student": (
                (t_seg.get("cv4") or 0) - (s_seg.get("cv4") or 0)
                if t_seg.get("cv4") is not None and s_seg.get("cv4") is not None else None
            ),
        })
    payload["channel_alignment_per_scale"] = per_scale

    # 蒸馏对齐表：teacher/student 的 raw dict 里哪些键能**逐元素**对齐
    payload["distill_alignment"] = _alignment_table(teacher_raw, student_raw)

    payload["conclusion"] = (
        "box/cls 逐尺度一致、只有 cv4 相差 3*(17-7)=30 通道 → 可按通道切片对齐"
        if all(item["box_match"] and item["cls_match"] for item in per_scale) and per_scale
        else "⚠️ box/cls 也存在不一致，蒸馏前必须先处理（见上表）"
    )
    return payload


# ===========================================================================
# ③ 关键点切片语义验证（正确切片 vs 故意错位切片）
# ===========================================================================
def _pick_verify_images(limit: int = 10) -> List[Path]:
    """挑一批"确定有人"的图：优先用标注数据集（有框说明有人），不足用 output3 补齐。

    为什么用一批而不是一张：单张图偶然性太大。实测第一张标注图上有 9 个人、目标都偏小，
    两种切片方式的关键点偏差都不小（111px vs 157px），差不开倍数，得不出结论。
    改成多图 + 置信度过滤 + 用框对角线归一化之后才稳定。

    ⚠️ output3 只取 300 帧之后：前 100 帧是量化校准集、300~319 帧是量化评测集，
    训练/验证都要避开，否则结论之间会互相污染。
    """
    candidates: List[Path] = []
    for split in ("train", "val"):
        folder = ANNOTATION_DATA / "images" / split
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.jpg")))
    frames = sorted(FRAMES_DIR.glob("*.jpg"))
    if len(frames) >= 320:
        candidates.extend(frames[300:320])
    return candidates[:limit]


def _pair_instances(reference_boxes, candidate_boxes,
                    threshold: float = 0.5) -> List[tuple]:
    """IoU 贪心配对（与 quant_accuracy.py 同口径：不按 x 排序配对，会错配两个人）。"""
    from train_pose_annotations import _iou

    pairs: List[tuple] = []
    used = set()
    for candidate_index, box in enumerate(candidate_boxes):
        best_index, best_iou = -1, 0.0
        for reference_index, other in enumerate(reference_boxes):
            if reference_index in used:
                continue
            score = _iou(box, other)
            if score > best_iou:
                best_iou, best_index = score, reference_index
        if best_index >= 0 and best_iou >= threshold:
            used.add(best_index)
            pairs.append((candidate_index, best_index, best_iou))
    return pairs


def _kpt_semantic_stats(teacher_result, student_result, kpt_count: int,
                        conf_min: float = 0.5, hit_limit: float = 0.10) -> Dict[str, Any]:
    """量化"student 的第 i 个点是否落在 teacher 第 i 个点的部位上"。

    三个关键设计（少了任何一个都会得出错误结论）：
      1. 只统计**两边都高置信**的点：低置信点的坐标本身就是噪声，
         把它们算进来会把真实偏差冲淡成一个没有意义的均值。
      2. 用**框对角线归一化**（误差 / 对角线），得到的比率与人在画面里的大小无关，
         否则小目标的一张图就能把平均值拉到几百像素。
      3. 统计**命中率**（归一化误差 < 0.10 视为"落在正确部位"），
         而不是只报平均值 —— 命中率对"映射错了"这种整体错位最敏感。
    """
    import numpy as np

    teacher_boxes = teacher_result.boxes.xyxy.cpu().numpy() if teacher_result.boxes is not None \
        else np.zeros((0, 4))
    student_boxes = student_result.boxes.xyxy.cpu().numpy() if student_result.boxes is not None \
        else np.zeros((0, 4))
    teacher_kpts = teacher_result.keypoints.data.cpu().numpy() if teacher_result.keypoints is not None \
        else np.zeros((0, 0, 3))
    student_kpts = student_result.keypoints.data.cpu().numpy() if student_result.keypoints is not None \
        else np.zeros((0, 0, 3))

    pairs = _pair_instances(teacher_boxes, student_boxes)
    point_errors: Dict[int, List[float]] = {index: [] for index in range(kpt_count)}
    # 框内相对位置：这是**不依赖 student 精度**的判据。
    # 前 7 个点是鼻/双眼/双耳/双肩（都在上半身），而错位切片取的是髋/膝/踝（下半身）。
    # 即使 student 迁移后有点飘，"点在框的上半部还是下半部"这个结论依然稳。
    point_layout: Dict[int, Dict[str, List[float]]] = {
        index: {"rel_y": [], "rel_x": []} for index in range(kpt_count)
    }
    high_conf_points = 0
    hits = 0

    for candidate_index, reference_index, _score in pairs:
        if reference_index >= len(teacher_kpts) or candidate_index >= len(student_kpts):
            continue
        if teacher_kpts.shape[1] < kpt_count or student_kpts.shape[1] < kpt_count:
            continue
        box = teacher_boxes[reference_index]
        diagonal = float(np.linalg.norm(box[2:] - box[:2]))
        if diagonal <= 0:
            continue
        student_box = student_boxes[candidate_index]
        box_w = float(student_box[2] - student_box[0])
        box_h = float(student_box[3] - student_box[1])
        for point in range(kpt_count):
            teacher_conf = float(teacher_kpts[reference_index][point][2])
            student_conf = float(student_kpts[candidate_index][point][2])
            if teacher_conf < conf_min or student_conf < conf_min:
                continue
            error = float(np.linalg.norm(
                teacher_kpts[reference_index][point][:2] - student_kpts[candidate_index][point][:2]))
            normalized = error / diagonal
            point_errors[point].append(normalized)
            high_conf_points += 1
            if normalized < hit_limit:
                hits += 1
            if box_w > 0 and box_h > 0:
                point_layout[point]["rel_y"].append(
                    float((student_kpts[candidate_index][point][1] - student_box[1]) / box_h))
                point_layout[point]["rel_x"].append(
                    float((student_kpts[candidate_index][point][0] - student_box[0]) / box_w))

    per_point = {
        KPT_NAMES_7[index] if index < len(KPT_NAMES_7) else str(index):
        (round(float(np.mean(values)), 4) if values else None)
        for index, values in point_errors.items()
    }
    layout = {}
    for index, values in point_layout.items():
        name = KPT_NAMES_7[index] if index < len(KPT_NAMES_7) else str(index)
        layout[name] = {
            "rel_y": round(float(np.mean(values["rel_y"])), 3) if values["rel_y"] else None,
            "rel_x": round(float(np.mean(values["rel_x"])), 3) if values["rel_x"] else None,
            "samples": len(values["rel_y"]),
        }
    mean_rel_y = [item["rel_y"] for item in layout.values() if item["rel_y"] is not None]
    return {
        "teacher_persons": int(len(teacher_boxes)),
        "student_persons": int(len(student_boxes)),
        "matched_instances": len(pairs),
        "high_conf_points": high_conf_points,
        "hits": hits,
        "hit_ratio": round(hits / high_conf_points, 4) if high_conf_points else None,
        "per_point_normalized_error": per_point,
        "point_layout_in_box": layout,
        "mean_rel_y": round(float(np.mean(mean_rel_y)), 3) if mean_rel_y else None,
        "conf_min": conf_min,
        "hit_limit": hit_limit,
    }


def _transfer_with_rows(target_model, source_state: Dict, row_indices: Sequence[int],
                        kpt_dims: int = 3) -> Dict[str, int]:
    """与 train_pose_annotations.transfer_weights 同构，但**关键点行可自定义**。

    存在的唯一目的：做"故意错位"的对照组，用来证明正确映射不是碰巧对上的。
    统计口径要如实：形状对不上的层（如 Pose 头中间层，宽度随 3K 变化）这里没有做
    "块拷贝热身"，所以单列 shape_mismatch，不能把它们混进"已迁移"里去。
    """
    import torch

    import train_pose_annotations as tpa

    stats = {"exact": 0, "kpt_slice": 0, "shape_mismatch": 0, "source_missing": 0}
    target_state = target_model.state_dict()
    with torch.no_grad():
        for name, target_tensor in target_state.items():
            source_tensor = source_state.get(name)
            if source_tensor is None:
                stats["source_missing"] += 1
                continue
            if source_tensor.shape == target_tensor.shape:
                target_tensor.copy_(source_tensor)
                stats["exact"] += 1
                continue
            if tpa._is_keypoint_output_layer(name) and source_tensor.dim() == target_tensor.dim():
                if target_tensor.dim() == 1:
                    target_tensor.copy_(source_tensor[list(row_indices)])
                else:
                    width = min(source_tensor.shape[1], target_tensor.shape[1])
                    sliced = source_tensor[list(row_indices)]
                    target_tensor[:, :width, ...] = sliced[:, :width, ...]
                stats["kpt_slice"] += 1
                continue
            stats["shape_mismatch"] += 1
    return stats


def probe_kpt(device: str, args) -> Dict[str, Any]:
    """③ 关键点切片的语义验证。

    做法：把 teacher 的关键点卷积核分别按"正确的行"和"故意错位的行"灌进 student，
    然后在同一批图上比"student 的第 i 个点是否落在 teacher 第 i 个点的部位"。
    正确切片应当明显更准 —— 这是"通道 0:21 = 前 7 个点"这个假设唯一的直接证据
    （行切片和通道索引是同一套语义，所以只靠张量比对是验证不了语义的）。
    """
    import train_pose_annotations as tpa

    payload: Dict[str, Any] = {}
    images = _pick_verify_images(limit=int(args.verify_images))
    payload["verify_images"] = [str(path) for path in images]

    teacher = load_teacher()
    source_state = teacher.model.state_dict()
    teacher_kpt_count = TEACHER_KPT_SHAPE[0]
    student_kpt_count = STUDENT_KPT_SHAPE[0]
    kpt_dims = TEACHER_KPT_SHAPE[1]

    kpt_layers = [name for name in source_state if tpa._is_keypoint_output_layer(name)]
    payload["keypoint_output_layers"] = kpt_layers
    payload["is_keypoint_layer_check"] = {
        "model.22.cv4.0.2.weight": tpa._is_keypoint_output_layer("model.22.cv4.0.2.weight"),
    }

    correct_rows: List[int] = []
    for index in range(student_kpt_count):
        correct_rows.extend(range(index * kpt_dims, (index + 1) * kpt_dims))
    wrong_rows: List[int] = []
    for index in range(teacher_kpt_count - student_kpt_count, teacher_kpt_count):
        wrong_rows.extend(range(index * kpt_dims, (index + 1) * kpt_dims))
    payload["correct_rows"] = correct_rows
    payload["wrong_rows"] = wrong_rows

    teacher_results = list(teacher.predict(
        [str(path) for path in images], imgsz=IMGSZ, conf=args.conf, iou=args.iou,
        device=device, verbose=False, stream=True,
    )) if images else []

    variants: Dict[str, Any] = {}
    for label, rows in (("correct_slice", correct_rows), ("wrong_slice", wrong_rows)):
        student = build_student(relu=False)
        stats = _transfer_with_rows(student.model, source_state, rows, kpt_dims)
        problems = tpa.verify_transfer(student.model, source_state)
        entry: Dict[str, Any] = {"transfer": stats, "verify_problems": len(problems),
                                 "activations": activation_counts(student.model)}
        if images:
            student_results = list(student.predict(
                [str(path) for path in images], imgsz=IMGSZ, conf=args.conf, iou=args.iou,
                device=device, verbose=False, stream=True,
            ))
            aggregate = {"teacher_persons": 0, "student_persons": 0, "matched_instances": 0,
                         "high_conf_points": 0, "hits": 0}
            per_point_accumulator: Dict[str, List[float]] = {}
            layout_accumulator: Dict[str, Dict[str, List[float]]] = {}
            for teacher_result, student_result in zip(teacher_results, student_results):
                one = _kpt_semantic_stats(teacher_result, student_result, student_kpt_count)
                for key in aggregate:
                    aggregate[key] += int(one.get(key) or 0)
                for point, value in (one.get("per_point_normalized_error") or {}).items():
                    if value is not None:
                        per_point_accumulator.setdefault(point, []).append(float(value))
                for point, layout in (one.get("point_layout_in_box") or {}).items():
                    bucket = layout_accumulator.setdefault(point, {"rel_y": [], "rel_x": []})
                    for axis in ("rel_y", "rel_x"):
                        if layout.get(axis) is not None:
                            bucket[axis].append(float(layout[axis]))
            high_conf = aggregate["high_conf_points"]
            layout_summary = {
                point: {
                    axis: round(sum(values) / len(values), 3)
                    for axis, values in bucket.items() if values
                }
                for point, bucket in layout_accumulator.items()
            }
            all_rel_y = [item["rel_y"] for item in layout_summary.values() if item.get("rel_y") is not None]
            entry["semantics"] = {
                **aggregate,
                "hit_ratio": round(aggregate["hits"] / high_conf, 4) if high_conf else None,
                "per_point_normalized_error": {
                    point: round(sum(values) / len(values), 4)
                    for point, values in per_point_accumulator.items() if values
                },
                "point_layout_in_box": layout_summary,
                "mean_rel_y": round(sum(all_rel_y) / len(all_rel_y), 3) if all_rel_y else None,
                "conf_min": 0.5,
                "hit_limit": 0.10,
            }
        variants[label] = entry
    payload["variants"] = variants

    correct = variants.get("correct_slice", {}).get("semantics") or {}
    wrong = variants.get("wrong_slice", {}).get("semantics") or {}
    correct_rel_y, wrong_rel_y = correct.get("mean_rel_y"), wrong.get("mean_rel_y")
    correct_hit, wrong_hit = correct.get("hit_ratio"), wrong.get("hit_ratio")

    if correct_rel_y is not None and wrong_rel_y is not None and correct_rel_y + 0.15 < wrong_rel_y:
        payload["conclusion"] = (
            f"✅ 切片语义正确：正确切片的 7 个点平均落在检测框内 y={correct_rel_y:.2f}"
            f"（上半身 = 鼻/眼/耳/肩），而故意错位的切片 y={wrong_rel_y:.2f}（下半身 = 髀/膝/踝）。"
            f"高置信点数 {correct.get('high_conf_points')} vs {wrong.get('high_conf_points')}、"
            f"命中率 {correct_hit} vs {wrong_hit}"
        )
    elif correct_hit is not None and wrong_hit is not None and correct_hit >= max(0.3, wrong_hit * 1.5):
        payload["conclusion"] = (
            f"✅ 切片语义正确（按命中率）：正确切片 {correct_hit:.1%} vs 错位 {wrong_hit:.1%}"
        )
    else:
        payload["conclusion"] = (
            f"⚠️ 区分度不足：框内相对 y（correct {correct_rel_y} / wrong {wrong_rel_y}）、"
            f"命中率（{correct_hit} / {wrong_hit}）。注意：student 迁移后本身就会飘，"
            "如果两个判据都区分不出来，先确认 student 是不是基本可用"
            "（用 --verify-images 换更清晰的图，或提高 imgsz）"
        )
    return payload


# ===========================================================================
# ④ 训练损失挂点（静态分析 ultralytics 源码）
# ===========================================================================
def _grep_source(path: Path, keywords: Sequence[str], limit: int = 40) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as error:  # pragma: no cover
        return [{"error": str(error)}]
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if any(keyword in stripped for keyword in keywords):
            hits.append({"line": index, "code": stripped})
            if len(hits) >= limit:
                break
    return hits


def probe_loss(device: str, args) -> Dict[str, Any]:
    import inspect

    import ultralytics
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.pose import PoseTrainer

    package_dir = Path(inspect.getsourcefile(ultralytics) or ultralytics.__file__).resolve().parent
    trainer_src = Path(inspect.getsourcefile(BaseTrainer) or "")

    payload: Dict[str, Any] = {
        "ultralytics_package": str(package_dir),
        "pose_trainer_source": str(inspect.getsourcefile(PoseTrainer)),
        "base_trainer_source": str(trainer_src),
    }

    # criterion 从哪来、什么时候被赋值；loss 在哪里被调用
    payload["base_trainer_criterion_lines"] = _grep_source(
        trainer_src, ("criterion", "on_train_start", "self.loss")
    )
    payload["pose_trainer_lines"] = _grep_source(
        Path(inspect.getsourcefile(PoseTrainer) or ""), ("criterion", "loss", "init_criterion")
    )

    # 运行时：加载权重后的模型上有没有 criterion
    teacher = load_teacher()
    model = teacher.model
    payload["model_has_criterion_attr"] = hasattr(model, "criterion")
    payload["model_criterion_type"] = type(getattr(model, "criterion", None)).__name__
    payload["model_init_criterion_type"] = type(model.init_criterion()).__name__
    payload["model_loss_is_callable"] = callable(getattr(model, "loss", None))

    # 注入点结论：criterion 可以在训练开始前替换（on_train_start 回调时 _setup_train 已完成）
    setup_line = None
    train_start_line = None
    for hit in payload["base_trainer_criterion_lines"]:
        code = hit.get("code", "")
        if setup_line is None and "_setup_train" in code:
            setup_line = hit["line"]
        if train_start_line is None and "on_train_start" in code:
            train_start_line = hit["line"]
    payload["_setup_train_call_line"] = setup_line
    payload["on_train_start_line"] = train_start_line
    payload["injection_plan"] = [
        "首选：自定义 Trainer 子类，重写 get_model/_setup_train，把 model.criterion 换成 KDPoseLoss",
        "次选：注册 on_train_start 回调，在回调里替换 trainer.model.criterion"
        "（需确认该回调触发时机晚于 criterion 的赋值）",
        "兜底：自写训练循环（只用 ultralytics 的 dataloader 与 augment）",
    ]
    return payload


# ===========================================================================
# ⑤ 中间层特征（为特征蒸馏铺路，本期默认不启用）
# ===========================================================================
def probe_feature(device: str, args) -> Dict[str, Any]:
    """特征蒸馏的可行性。

    原本打算注册 forward hook 去接 P3/P4/P5，实测发现 head 的 training
    输出 dict 里已经带了 `feats`（就是 head 的三个输入特征），
    所以这里改成**直接读**，少一层 hook 少一处出错的地方。
    但两件事仍要确认：通道数是否一致（决定要不要插 adapter）、
    以及 hook 方案作为兜底是否也可行。
    """
    payload: Dict[str, Any] = {}

    teacher_raw = forward_head(load_teacher().model, device, training=True)
    student_raw = forward_head(build_student(relu=False).model, device, training=True)
    payload["teacher_keys"] = sorted(teacher_raw.keys()) if isinstance(teacher_raw, dict) else None
    payload["student_keys"] = sorted(student_raw.keys()) if isinstance(student_raw, dict) else None

    teacher_feats = teacher_raw.get("feats") if isinstance(teacher_raw, dict) else None
    student_feats = student_raw.get("feats") if isinstance(student_raw, dict) else None
    payload["teacher_features_in_dict"] = [tuple(item.shape) for item in teacher_feats] if teacher_feats else None
    payload["student_features_in_dict"] = [tuple(item.shape) for item in student_feats] if student_feats else None

    match: Dict[str, bool] = {}
    if teacher_feats and student_feats and len(teacher_feats) == len(student_feats):
        for index, (a, b) in enumerate(zip(teacher_feats, student_feats)):
            match[f"level{index}"] = tuple(a.shape) == tuple(b.shape)
    payload["channel_match"] = match

    # 兜底方案同样验证一次：万一以后换成结构不同的 teacher，还能用 hook 取特征
    hook_store: List[tuple] = []
    model = build_student(relu=False).model
    head_f = list(getattr(model.model[-1], "f", []) or [15, 18, 21])
    handles = [model.model[index].register_forward_hook(
        lambda _m, _i, output: hook_store.append(tuple(output.shape)))
        for index in head_f if 0 <= index < len(model.model)]
    try:
        forward_head(model, device, training=True)
    finally:
        for handle in handles:
            handle.remove()
    payload["hook_head_input_indices"] = head_f
    payload["hook_captured_shapes"] = hook_store
    payload["hook_works"] = len(hook_store) == len(handles) and len(handles) > 0

    payload["conclusion"] = (
        "✅ 特征可直接从 head 输出 dict['feats'] 取，且 teacher/student 通道逐层一致"
        "（无需 adapter 投影层、无需 hook）"
        if match and all(match.values())
        else "⚠️ 通道不一致或 dict 里没有 feats：需要插 1x1 投影层，或改用 hook 方案（见 hook_* 字段）"
    )
    return payload


# ===========================================================================
# ⑥ teacher 体检（原 A1：teacher 配不配当老师）
# ===========================================================================
def _teacher_health(teacher, frames: List[Path], imgsz: int, device: str,
                    args) -> Dict[str, Any]:
    """在给定 imgsz 上体检 teacher 一次。

    为什么要多分辨率：线上 .env 用的是 YOLO_IMGSZ=1280，而模型对比类脚本习惯用 640。
    同一位 teacher，1280 下关键点会明显更准 —— 如果只测 640 就下结论"teacher 偏弱"，
    那是把**评测口径**当成了模型能力。
    """
    import numpy as np

    from detector import evaluate_sleeping_posture

    results = teacher.predict(
        [str(frame) for frame in frames],
        imgsz=imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False, stream=True,
    )

    per_frame: List[Dict[str, Any]] = []
    persons_total = 0
    kpt_conf_all: List[float] = []
    instances = 0
    visible7 = 0
    sleeping_flags = 0
    judged_instances = 0
    reasons: Dict[str, int] = {}

    for frame_path, result in zip(frames, results):
        height, width = result.orig_shape[:2]
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
        kpts = result.keypoints.data.cpu().numpy() if result.keypoints is not None else np.zeros((0, 0, 3))
        confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.zeros((0,))

        persons_total += int(len(boxes))
        frame_visible = 0
        for index in range(min(len(boxes), len(kpts))):
            normalized = np.array([
                [float(point[0]) / width, float(point[1]) / height, float(point[2])]
                for point in kpts[index]
            ])
            if normalized.shape[0] >= 7:
                instances += 1
                if int((normalized[:7, 2] > 0.30).sum()) == 7:
                    visible7 += 1
                    frame_visible += 1
                kpt_conf_all.extend(normalized[:7, 2].tolist())
                judged = evaluate_sleeping_posture(normalized.tolist())
                judged_instances += 1
                if judged[0]:
                    sleeping_flags += 1
                reasons[judged[1]] = reasons.get(judged[1], 0) + 1

        per_frame.append({
            "frame": frame_path.name,
            "persons": int(len(boxes)),
            "score_mean": round(float(confs.mean()), 3) if len(confs) else None,
            "score_min": round(float(confs.min()), 3) if len(confs) else None,
            "instances_with_7_visible_kpts": frame_visible,
        })

    conf_array = np.array(kpt_conf_all) if kpt_conf_all else np.zeros(0)
    return {
        "imgsz": imgsz,
        "frame_count": len(frames),
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "persons_total": persons_total,
        "persons_per_frame": round(persons_total / max(len(frames), 1), 2),
        "instances": instances,
        "instances_with_all_7_kpts_visible": visible7,
        "seven_kpt_visible_ratio": round(visible7 / instances, 3) if instances else None,
        "kpt_conf_mean": round(float(conf_array.mean()), 3) if conf_array.size else None,
        "kpt_conf_p10": round(float(np.percentile(conf_array, 10)), 3) if conf_array.size else None,
        "kpt_conf_below_0.3_ratio": (
            round(float((conf_array < 0.30).mean()), 3) if conf_array.size else None
        ),
        "sleeping_posture_flag_ratio": (
            round(sleeping_flags / judged_instances, 3) if judged_instances else None
        ),
        "judge_reasons": reasons,
        "per_frame": per_frame,
    }


def probe_teacher(device: str, args) -> Dict[str, Any]:
    """⑥ teacher 体检：student 的上限就是 teacher，先确认 teacher 值不值得学。"""
    start, end = args.frames
    frames = sorted(FRAMES_DIR.glob("*.jpg"))[start:end]
    if not frames:
        return {"_error": f"{FRAMES_DIR} 里没有帧（{start}:{end}）"}

    teacher = load_teacher()
    by_imgsz: Dict[str, Any] = {}
    for imgsz in args.teacher_imgsz:
        by_imgsz[str(imgsz)] = _teacher_health(teacher, frames, int(imgsz), device, args)

    # 主结论取最大分辨率那一档（最接近线上口径）
    primary_key = str(max(args.teacher_imgsz))
    primary = by_imgsz.get(primary_key, {})
    confident = primary.get("kpt_conf_mean") is not None and float(primary["kpt_conf_mean"]) > 0.5
    conclusion = (
        f"teacher 在 imgsz={primary_key} 上：每帧 {primary.get('persons_per_frame')} 人，"
        f"关键点置信均值 {primary.get('kpt_conf_mean')}，"
        f"7 点全可见实例占比 {primary.get('seven_kpt_visible_ratio')}"
        + ("；✅ 可用于蒸馏（低置信点需要在 KD 损失里做掩码加权）" if confident
           else "；⚠️ 关键点质量偏低，先确认分辨率/机位是否合适")
    )
    return {
        "frames": f"{start}:{end}",
        "by_imgsz": by_imgsz,
        "conclusion": conclusion,
        "note": "低置信关键点在蒸馏损失里必须按置信度加权/掩码，否则等于把噪声当老师教",
    }


# ===========================================================================
# 主流程
# ===========================================================================
SECTION_FUNCS: Dict[str, Callable[[str, argparse.Namespace], Dict[str, Any]]] = {
    "env": probe_env,
    "shapes": probe_shapes,
    "kpt": probe_kpt,
    "loss": probe_loss,
    "feature": probe_feature,
    "teacher": probe_teacher,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="B0 探针：知识蒸馏可行性诊断（只读）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--section", action="append", choices=ALL_SECTIONS, default=[],
                        help="只跑某几节（可重复）")
    parser.add_argument("--device", default="", help="留空=有 GPU 就用 GPU")
    parser.add_argument("--frames", default="300:320",
                        help="teacher 体检用的 output3 帧区间 start:end")
    parser.add_argument("--teacher-imgsz", default="640,1280",
                        help="teacher 体检分辨率，逗号分隔（线上 .env 用的是 1280）")
    parser.add_argument("--verify-images", type=int, default=10,
                        help="关键点语义验证用多少张图")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.70)
    return parser.parse_args()


def render_markdown(results: Dict[str, Any]) -> str:
    lines = ["# B0 探针报告（知识蒸馏可行性）", "",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- 设备：{results['env'].get('device')}"
             f"（torch {results['env'].get('torch')} / ultralytics {results['env'].get('ultralytics')}）",
             f"- teacher：`{results['env'].get('teacher')}`（存在 {results['env'].get('teacher_exists')}）",
             f"- student：`{results['env'].get('student_yaml')}`（存在 {results['env'].get('student_yaml_exists')}）",
             ""]
    titles = {
        "env": "① 环境", "shapes": "② head 输出与通道对齐",
        "kpt": "③ 关键点切片语义", "loss": "④ 训练损失挂点",
        "feature": "⑤ 中间层特征 hook", "teacher": "⑥ teacher 体检",
    }
    for name, payload in results["sections"].items():
        lines.append(f"## {titles.get(name, name)}")
        lines.append("")
        if payload.get("conclusion"):
            lines.append(f"**结论**：{payload['conclusion']}")
            lines.append("")
        if not payload.get("_ok", True):
            lines.append(f"❌ 失败：{payload.get('_error')}")
            lines.append("")
            continue
        lines.append(f"- 耗时 {payload.get('_seconds')} s")
        if name == "shapes":
            for item in payload.get("channel_alignment_per_scale", []):
                lines.append(
                    f"- 尺度 {item['scale']}：teacher {item['teacher']} 共 {item['teacher_total']} 通道 / "
                    f"student {item['student']} 共 {item['student_total']} 通道"
                )
            lines.append(f"- teacher raw(train)：`{payload.get('teacher_raw_train')}`")
            lines.append(f"- teacher raw(eval) ：`{payload.get('teacher_raw_eval')}`")
            lines.append(f"- student raw(train)：`{payload.get('student_silu_raw_train')}`")
            lines.append(f"- student raw(eval) ：`{payload.get('student_silu_raw_eval')}`")
            lines.append("")
            lines.append("| 蒸馏项 | teacher | student | 完全一致 | 处理方式 |")
            lines.append("|---|---|---|---|---|")
            for row in payload.get("distill_alignment", []):
                handling = "直接逐元素对齐" if row.get("identical") else (
                    f"切片 {row.get('row_slice')}" if row.get("row_slice") else "需要自定义对齐")
                lines.append(
                    f"| {row.get('key')} | `{row.get('teacher')}` | `{row.get('student')}` | "
                    f"{row.get('identical')} | {handling} |"
                )
            lines.append("")
            lines.append("- student 激活统计（ReLU 实例是共享的，已按 remove_duplicate=False 计数）：")
            lines.append(f"  - SiLU 版 {payload.get('student_silu_activations')}")
            lines.append(f"  - ReLU 版 {payload.get('student_relu_activations')}")
        elif name == "kpt":
            for label, entry in (payload.get("variants") or {}).items():
                semantics = entry.get("semantics") or {}
                lines.append(
                    f"- {label}：迁移 {entry.get('transfer')}，校验不一致层 "
                    f"{entry.get('verify_problems')}，teacher 检出 {semantics.get('teacher_persons')} / "
                    f"student 检出 {semantics.get('student_persons')}，配对 "
                    f"{semantics.get('matched_instances')}，高置信点 "
                    f"{semantics.get('high_conf_points')}，命中率 {semantics.get('hit_ratio')}，"
                    f"**框内平均相对 y={semantics.get('mean_rel_y')}**"
                )
                lines.append(f"  - 逐点框内相对位置：{semantics.get('point_layout_in_box')}")
                lines.append(f"  - 逐点归一化误差：{semantics.get('per_point_normalized_error')}")
            lines.append(f"- 关键点输出层：{payload.get('keypoint_output_layers')}")
            lines.append("- 判据说明：前 7 个点（鼻/眼/耳/肩）都在**上半身**，"
                         "错位切片取到的髀/膝/踝在**下半身**，所以框内相对 y 是可靠的语义判据")
        elif name == "teacher":
            for size_key, block in (payload.get("by_imgsz") or {}).items():
                lines.append(
                    f"- imgsz={size_key}：{block.get('frame_count')} 帧 / "
                    f"{block.get('persons_total')} 人（{block.get('persons_per_frame')}/帧），"
                    f"7 点全可见占比 {block.get('seven_kpt_visible_ratio')}，"
                    f"关键点置信均值 {block.get('kpt_conf_mean')}"
                    f"（p10 {block.get('kpt_conf_p10')}，<0.3 占 {block.get('kpt_conf_below_0.3_ratio')}），"
                    f"睡姿标记比例 {block.get('sleeping_posture_flag_ratio')}"
                )
                lines.append(f"  - 判定依据分布：{block.get('judge_reasons')}")
        elif name == "loss":
            lines.append(f"- pose_trainer：`{payload.get('pose_trainer_source')}`")
            lines.append(f"- base_trainer：`{payload.get('base_trainer_source')}`")
            lines.append(f"- 加载权重后 model.criterion 属性存在：{payload.get('model_has_criterion_attr')}"
                         f"（类型 {payload.get('model_criterion_type')}），"
                         f"init_criterion() 返回 {payload.get('model_init_criterion_type')}")
            lines.append("- 注入点候选：")
            for plan in payload.get("injection_plan", []):
                lines.append(f"  - {plan}")
        elif name == "feature":
            lines.append(f"- head 输出 dict 的键：teacher {payload.get('teacher_keys')} / "
                         f"student {payload.get('student_keys')}")
            lines.append(f"- teacher 特征（dict['feats']）：{payload.get('teacher_features_in_dict')}")
            lines.append(f"- student 特征（dict['feats']）：{payload.get('student_features_in_dict')}")
            lines.append(f"- 通道一致：{payload.get('channel_match')}")
            lines.append(f"- 兜底 hook 方案可用：{payload.get('hook_works')}"
                         f"（head 输入来自层 {payload.get('hook_head_input_indices')}，"
                         f"捕获到 {payload.get('hook_captured_shapes')}）")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    args.frames = tuple(int(part) for part in str(args.frames).split(":"))
    args.teacher_imgsz = [int(part) for part in str(args.teacher_imgsz).split(",") if part.strip()]

    device = pick_device(args.device)
    results: Dict[str, Any] = {"env": {}, "sections": {}}
    results["env"] = probe_env(device, args)

    sections = args.section or list(ALL_SECTIONS)
    for name in sections:
        print(f"\n{'=' * 72}\n[probe] {name}\n{'=' * 72}", flush=True)
        start = time.time()
        try:
            payload = SECTION_FUNCS[name](device, args)
            payload.setdefault("_ok", True)
        except Exception as error:  # 探针不允许因为某一节挂掉就整体退出
            payload = {"_ok": False, "_error": f"{type(error).__name__}: {error}"}
            traceback.print_exc()
        payload["_seconds"] = round(time.time() - start, 2)
        results["sections"][name] = payload
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str), flush=True)

    json_path = REPORTS_DIR / "b0_probe.json"
    md_path = REPORTS_DIR / "b0_probe.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(results), encoding="utf-8")

    print(f"\n{'=' * 72}")
    print(f"报告已写入：{json_path}")
    print(f"          {md_path}")
    failed = [name for name, payload in results["sections"].items() if not payload.get("_ok", True)]
    print(f"失败章节：{failed or '（无）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
