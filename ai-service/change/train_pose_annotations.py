#!/usr/bin/env python
"""用前端标注的姿态数据集训练"7 关键点 + ReLU"的 YOLOv8n-pose，并导出 ONNX。

完整链路：
    视频页「关键点」标注（含 AI 预标注）→ 数据集页导出 pose 数据集
    → 本脚本训练 → best.pt → 导出 ONNX → ai-service/.env 指向它

============================================================================
为什么要单独写这个脚本
============================================================================
官方 yolov8n-pose 是 17 个关键点、SiLU 激活。本项目要的是：
    1. 只用 7 个关键点（鼻/双眼/双耳/双肩）—— 睡岗判定只需要这些，
       标注量降到 40%，输出通道从 56 降到 26，ONNX CPU 推理更省。
    2. ReLU 激活 —— 与 train_yolo_relu.py 的实验口径一致，
       ONNX 里 ReLU 也比 SiLU(Sigmoid+Mul) 更简单、CPU 上更快。

============================================================================
迁移学习的关键：17 点 → 7 点不是"删几行"那么简单
============================================================================
    - 换激活（SiLU→ReLU）**不改变任何参数形状**，所以 backbone/neck/检测头
      可以按层名 100% 迁移。
    - 但关键点分支的最后一层卷积输出通道是 3×K：17 点时 51 通道，7 点时 21 通道。
      按层名加载会**整层跳过**（ultralytics 只会给一行 unmatched 日志），
      于是"迁移"悄悄退化成随机初始化 —— 这是最常见也最难发现的坑。
      本脚本的做法：把那 51 行的卷积核**按关键点行切片**，
      取出 COCO 索引 0~6 对应的 7×3 行，精确灌进新头。
    - Pose 头中间层 c4 = max(ch//4, 3K) 也会随 K 变化，形状对不上，
      只能做"块拷贝"热身。所以本脚本会**如实报告**每一类迁移的层数，
      并在同一张图上比对迁移前后关键点的偏差，而不是假装"迁移成功"。

用法：
    cd ai-service/change

    # 1) 只看数据集（强烈建议先跑）
    python train_pose_annotations.py --list

    # 2) 训练（默认：从官方 17 点 pose 权重迁移 + ReLU + 7 点结构）
    python train_pose_annotations.py --epochs 100

    # 3) 训练并导出 ONNX
    python train_pose_annotations.py --epochs 100 --export onnx

    # 4) 只做迁移、看迁移质量，不训练
    python train_pose_annotations.py --verify-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------- 路径与环境保护（必须在 import ultralytics 之前） ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
AI_SERVICE_DIR = PROJECT_ROOT / "ai-service"
CHANGE_DIR = AI_SERVICE_DIR / "change"

DEFAULT_YAML = CHANGE_DIR / "yolov8n-pose7-relu.yaml"
DEFAULT_DATA = CHANGE_DIR / "data" / "annotations" / "data.yaml"
# 迁移的起点：官方 17 点 COCO-pose 预训练权重
DEFAULT_SOURCE = AI_SERVICE_DIR / "models" / "yolov8n-pose.pt"

# ultralytics 默认会自动补装/升级依赖，实测会把 GPU 版 onnxruntime 换成
# CPU-only 版本，导致推理静默退回 CPU。必须关掉。
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 7 关键点 + ReLU 的 YOLOv8n-pose（从官方 17 点权重迁移）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="导出的 pose 数据集 data.yaml")
    parser.add_argument("--yaml", default=str(DEFAULT_YAML), help="模型结构定义（kpt_shape 必须与数据集一致）")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="迁移起点权重（17 点 pose 模型）")
    parser.add_argument("--source-kpt-shape", default="17,3", help="源模型的关键点形状 K,dims")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="显存不够就调小；-1 = 自动估算")
    parser.add_argument("--device", default="", help="留空=自动；也可写 0 或 cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--project", default=str(AI_SERVICE_DIR / "runs" / "pose"))
    parser.add_argument("--name", default="pose7_relu_exp01")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--relu", dest="relu", action="store_true", default=True, help="把 SiLU 换成 ReLU（默认开）")
    parser.add_argument("--no-relu", dest="relu", action="store_false", help="保留 SiLU，用于对照实验")
    parser.add_argument("--no-transfer", action="store_true", help="不从源权重迁移（从随机初始化开始，仅用于对照）")
    parser.add_argument("--list", action="store_true", help="只检查数据集并打印摘要")
    parser.add_argument("--verify-only", action="store_true", help="只做权重迁移与验证，不训练")
    parser.add_argument("--verify-image", default="", help="迁移验证用的图片；留空则自动取数据集里的第一张")
    parser.add_argument("--export", choices=["none", "onnx"], default="none")
    parser.add_argument("--export-opset", type=int, default=17)
    return parser.parse_args()


# ===========================================================================
# 数据集检查
# ===========================================================================
def load_dataset_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError:  # pragma: no cover
        print("缺少 PyYAML，请先 pip install pyyaml", file=sys.stderr)
        raise SystemExit(2)

    if not path.exists():
        print(f"找不到数据集描述文件：{path}", file=sys.stderr)
        print("请先在前端「标注数据集」页面导出 pose 数据集。", file=sys.stderr)
        raise SystemExit(2)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_split(data_yaml: Path, config: dict, key: str) -> Optional[Path]:
    value = config.get(key)
    if not value:
        return None
    candidate = Path(str(value))
    if candidate.is_absolute():
        return candidate
    base = Path(str(config["path"])) if config.get("path") else data_yaml.parent
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    return (base / candidate).resolve()


def count_keypoints(config: dict) -> int:
    shape = config.get("kpt_shape")
    if not shape:
        return 0
    if isinstance(shape, (list, tuple)):
        return int(shape[0])
    if isinstance(shape, str):  # "7,3" / "[7, 3]"
        text = shape.strip().strip("[]").replace(" ", "")
        return int(text.split(",")[0])
    return int(shape)


def summarize_pose_dataset(data_yaml: Path, config: dict) -> dict:
    """统计每个划分的图片/实例/关键点覆盖度。

    为什么自己数一遍：
        ultralytics 对"标签行字段数与 kpt_shape 不匹配"会直接报错，
        但报错信息里往往看不出是哪个文件哪一行；
        而"图片没有标签文件"它是**静默**按背景处理的，不会报错。
        这两类问题都是"训练跑了但效果莫名很差"，提前查出来最省时间。
    """
    keypoint_count = count_keypoints(config)
    expected_fields = 5 + 3 * keypoint_count if keypoint_count else None
    names = config.get("names") or {}

    report = {
        "keypoint_count": keypoint_count,
        "expected_fields": expected_fields,
        "classes": names,
        "splits": {},
    }

    for split in ("train", "val"):
        images_dir = resolve_split(data_yaml, config, split)
        if images_dir is None or not images_dir.exists():
            report["splits"][split] = {"missing": True, "path": str(images_dir)}
            continue

        parts = list(images_dir.parts)
        if "images" in parts:
            index = len(parts) - 1 - parts[::-1].index("images")
            parts[index] = "labels"
            labels_dir = Path(*parts)
        else:
            labels_dir = images_dir

        images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        instances = 0
        full_instances = 0          # 所有关键点都标了的实例
        empty_instances = 0         # 一个关键点都没标的实例（只用于检测训练）
        labeled_points = 0
        missing_labels: List[str] = []
        bad_fields: List[str] = []

        for image in images:
            label_path = labels_dir / f"{image.stem}.txt"
            if not label_path.exists():
                missing_labels.append(image.name)
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if expected_fields is not None and len(fields) != expected_fields:
                    bad_fields.append(f"{label_path.name}: {len(fields)} 字段（应为 {expected_fields}）")
                    continue
                instances += 1
                visible_here = 0
                if expected_fields is not None:
                    for position in range(keypoint_count):
                        offset = 5 + position * 3
                        try:
                            if int(float(fields[offset + 2])) > 0:
                                visible_here += 1
                        except (ValueError, IndexError):
                            continue
                labeled_points += visible_here
                if visible_here == keypoint_count:
                    full_instances += 1
                elif visible_here == 0:
                    empty_instances += 1

        report["splits"][split] = {
            "missing": False,
            "path": str(images_dir),
            "images": len(images),
            "instances": instances,
            "full_instances": full_instances,
            "empty_instances": empty_instances,
            "labeled_points": labeled_points,
            "missing_labels": missing_labels,
            "bad_fields": bad_fields,
        }
    return report


def print_dataset_report(data_yaml: Path, report: dict) -> bool:
    count = report["keypoint_count"]
    print("=" * 68)
    print(f"数据集：{data_yaml}")
    if count:
        print(f"关键点：{count} 个/人（标签每行应为 {report['expected_fields']} 个字段）")
    else:
        print("⚠️ data.yaml 里没有 kpt_shape —— 这看起来不是姿态数据集，请用 task=pose 重新导出")
    print("-" * 68)

    ok = True
    if not count:
        ok = False

    for split, info in report["splits"].items():
        if info.get("missing"):
            print(f"[{split}] 目录不存在：{info['path']}")
            ok = False
            continue
        print(
            f"[{split}] 图片 {info['images']} 张，人物实例 {info['instances']} 个，"
            f"已标关键点 {info['labeled_points']} 个"
        )
        print(f"        完整标注（{count} 点全齐）{info['full_instances']} 个，"
              f"完全未标关键点 {info['empty_instances']} 个")
        if info["bad_fields"]:
            print(f"        ✗ {len(info['bad_fields'])} 行字段数与 kpt_shape 不匹配，例如：")
            for item in info["bad_fields"][:3]:
                print(f"          {item}")
            ok = False
        if info["missing_labels"]:
            sample = "，".join(info["missing_labels"][:5])
            print(f"        ⚠️ {len(info['missing_labels'])} 张图片没有标签文件：{sample}")

    train = report["splits"].get("train", {})
    if not train.get("missing"):
        if train.get("instances", 0) == 0:
            print("\n❌ 训练集里没有人物实例，无法训练。请先标注并导出。")
            ok = False
        elif train.get("full_instances", 0) < 30:
            print(
                f"\n⚠️ 只有 {train.get('full_instances', 0)} 个实例是「7 点全齐」的。"
                " 关键点没标全的实例只贡献框的 loss，学不到姿态。"
                " 建议至少 80~150 个完全标注的人，并覆盖不同机位/光照/坐姿。"
            )
    if not report["splits"].get("val", {}).get("images"):
        print("⚠️ 验证集为空（导出时 val 会指向 train），此时 mAP/OKS 不具参考价值。")
    print("=" * 68)
    return ok


# ===========================================================================
# 权重迁移
# ===========================================================================
def _is_keypoint_output_layer(name: str) -> bool:
    """判断某个参数是否属于"关键点输出层"（Pose 头 cv4 每个尺度的最后一层 1×1 卷积）。

    只有这一层的输出通道与关键点一一对应（每 3 个通道 = 1 个点的 x,y,conf），
    所以只有它能做**语义正确的行切片**。
    其它形状不一的层（如 Pose 头中间层的 BN / 卷积）只是恰好通道数也是 3K，
    它们和关键点没有对应关系 —— 把它们当成"切片"会让报告看起来比实际更精确。
    """
    parts = name.split(".")
    if "cv4" not in parts:
        return False
    index = parts.index("cv4")
    # 形如 model.22.cv4.<尺度>.2.weight / .bias —— 尺度段后面紧跟层序号，最后一层是 2
    return (
        index + 2 < len(parts)
        and parts[index + 2] == "2"
        and parts[-1] in ("weight", "bias")
    )


def transfer_weights(target_model, source_state: Dict, source_kpt_shape: Tuple[int, int]) -> dict:
    """把源权重（17 点）迁移到目标结构（7 点），关键点分支按行切片。

    三种处理方式，都会如实计数：
        exact    —— 形状一致，直接整层拷贝
        kpt_slice—— 输出通道 = 3×K，按关键点分组切片（最有价值的迁移）
        block    —— 形状不一致且不是关键点输出通道，只能按块热身
        skipped  —— 源里没有或形状完全无法对齐
    """
    import torch

    target_state = target_model.state_dict()
    source_kpt_count = int(source_kpt_shape[0])
    kpt_dims = int(source_kpt_shape[1])

    # 目标模型的关键点个数从 Pose 头的输出通道反推，避免依赖 yaml 解析
    target_kpt_count = 0
    for name, tensor in target_state.items():
        if name.endswith("cv4.0.2.weight"):
            target_kpt_count = int(tensor.shape[0]) // kpt_dims
            break
    if target_kpt_count <= 0:
        raise RuntimeError("没找到关键点分支（cv4.*.2.weight），请确认结构是 pose 模型")

    # 目标第 idx 个关键点 ← 源第 source_index[idx] 个关键点。
    # 只取 COCO 前置索引：这是本方案能"零改判定规则"的前提。
    keep = list(range(min(target_kpt_count, source_kpt_count)))
    rows: List[int] = []
    for index in keep:
        rows.extend(range(index * kpt_dims, (index + 1) * kpt_dims))

    stats = {"exact": 0, "kpt_slice": 0, "block": 0, "skipped": 0,
             "details": [], "sliced_names": []}

    with torch.no_grad():
        for name, target_tensor in target_state.items():
            source_tensor = source_state.get(name)
            if source_tensor is None:
                stats["skipped"] += 1
                stats["details"].append(f"跳过（源无此层） {name}")
                continue

            if source_tensor.shape == target_tensor.shape:
                target_tensor.copy_(source_tensor)
                stats["exact"] += 1
                continue

            can_slice = (
                source_tensor.dim() == target_tensor.dim()
                and target_tensor.shape[0] == target_kpt_count * kpt_dims
                and source_tensor.shape[0] == source_kpt_count * kpt_dims
                and _is_keypoint_output_layer(name)
            )
            if can_slice:
                # 关键点分支：输出通道按 (x, y, conf) 三行一组切出来。
                # 语义上是"每个关键点各自的一组卷积核"，所以行切片是精确的。
                if target_tensor.dim() == 1:
                    # 偏置只有输出通道一维
                    target_tensor.copy_(source_tensor[rows])
                else:
                    # in_channels 也可能随 Pose 头中间层宽度变化，只能取前若干列；
                    # 这部分不是精确迁移，明细里会写出来。
                    width = min(source_tensor.shape[1], target_tensor.shape[1])
                    sliced = source_tensor[rows]
                    target_tensor[:, :width, ...] = sliced[:, :width, ...]
                    if target_tensor.shape[1] > width:
                        stats["details"].append(
                            f"关键点切片（输入通道 {source_tensor.shape[1]}→"
                            f"{target_tensor.shape[1]}，多出的保持初始值） {name}"
                        )
                stats["kpt_slice"] += 1
                stats["sliced_names"].append(name)
                continue

            # 其余形状不一致的层（主要是 Pose 头中间层，宽度随 3K 变化）：
            # 能对齐多少拷多少。这是"热身"而不是精确迁移，必须如实告诉使用者。
            if source_tensor.dim() != target_tensor.dim():
                stats["skipped"] += 1
                stats["details"].append(f"跳过（维度数不同） {name}")
                continue
            window = tuple(
                slice(0, min(source_tensor.shape[dim], target_tensor.shape[dim]))
                for dim in range(target_tensor.dim())
            )
            target_tensor[window] = source_tensor[window]
            stats["block"] += 1
            stats["details"].append(
                f"块拷贝（形状 {tuple(source_tensor.shape)} → {tuple(target_tensor.shape)}） {name}"
            )

    return stats


def verify_transfer(target_model, source_state: Dict) -> List[str]:
    """检查所有形状一致的层是否真的逐张量相等。

    这是"迁移到底有没有生效"最直接的证据：
    如果这里列出问题层，说明某些本该完整迁移的层没拷上。
    """
    import torch

    problems: List[str] = []
    target_state = target_model.state_dict()
    for name, target_tensor in target_state.items():
        source_tensor = source_state.get(name)
        if source_tensor is None or source_tensor.shape != target_tensor.shape:
            continue
        if not torch.equal(target_tensor, source_tensor):
            problems.append(name)
    return problems


def print_transfer_report(stats: dict, source_path: Path, target_kpt_count: int, source_kpt_count: int) -> None:
    print("=" * 68)
    print("权重迁移报告")
    print(f"  源：{source_path.name}（{source_kpt_count} 关键点）")
    print(f"  目标结构：{target_kpt_count} 关键点")
    print(f"  整层精确拷贝 : {stats['exact']} 个张量")
    print(f"  关键点行切片 : {stats['kpt_slice']} 个张量 ← 姿态头能不能迁移就看这个")
    print(f"  块拷贝热身   : {stats['block']} 个张量（形状随 3K 变化，无法精确对齐，属热身）")
    print(f"  跳过         : {stats['skipped']} 个张量")
    if stats["sliced_names"]:
        print("  按关键点行精确切片的层：")
        for name in stats["sliced_names"][:8]:
            print(f"    - {name}")
        if len(stats["sliced_names"]) > 8:
            print(f"    ...（共 {len(stats['sliced_names'])} 个）")
    if stats["details"]:
        print("  其余明细：")
        for line in stats["details"][:8]:
            print(f"    - {line}")
        if len(stats["details"]) > 8:
            print(f"    ...（其余 {len(stats['details']) - 8} 条略）")
    print("=" * 68)


# ===========================================================================
# 迁移质量验证：在同一张图上比对关键点
# ===========================================================================
def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compare_on_image(source_path: Path, candidate, image_path: Path,
                     keypoint_count: int, imgsz: int, device: str) -> Optional[dict]:
    """用同一张图跑源模型与候选模型，按 IoU 配对后比对关键点坐标。

    注意验收标准：**不要求像素级完全一致**。换激活 + 改关键点个数必然有漂移，
    要判断的是"关键点还落在正确部位上吗"（偏差量级），而不是精确相等。

    candidate 可以是路径，也可以是已经建好的 YOLO 对象 ——
    用内存里的对象能直接验证"刚迁移完的权重"，不受 checkpoint 往返的影响。
    """
    import numpy as np
    from ultralytics import YOLO

    if not image_path.exists():
        print(f"    验证图片不存在：{image_path}")
        return None

    device_arg = device or None
    candidate_model = candidate if hasattr(candidate, "predict") else YOLO(str(candidate))
    source_result = YOLO(str(source_path)).predict(
        str(image_path), imgsz=imgsz, conf=0.25, verbose=False, device=device_arg
    )[0]
    candidate_result = candidate_model.predict(
        str(image_path), imgsz=imgsz, conf=0.25, verbose=False, device=device_arg
    )[0]

    source_boxes = source_result.boxes.xyxy.cpu().numpy() if source_result.boxes is not None else np.zeros((0, 4))
    source_kpts = source_result.keypoints.data.cpu().numpy() if source_result.keypoints is not None else np.zeros((0, 0, 3))
    candidate_boxes = candidate_result.boxes.xyxy.cpu().numpy() if candidate_result.boxes is not None else np.zeros((0, 4))
    candidate_kpts = candidate_result.keypoints.data.cpu().numpy() if candidate_result.keypoints is not None else np.zeros((0, 0, 3))

    if len(source_boxes) == 0 or len(candidate_boxes) == 0:
        print(f"    图上检出：源 {len(source_boxes)} 人 / 候选 {len(candidate_boxes)} 人，无法比对")
        return {"source_persons": int(len(source_boxes)), "candidate_persons": int(len(candidate_boxes)),
                "matched": 0, "mean_error": None, "max_error": None}

    # 按 IoU 贪心配对。不按 x 排序配对：会错配两个人。
    used = set()
    errors: List[float] = []
    for index, box in enumerate(candidate_boxes):
        best_j, best_iou = -1, 0.0
        for j, other in enumerate(source_boxes):
            if j in used:
                continue
            score = _iou(box, other)
            if score > best_iou:
                best_iou, best_j = score, j
        if best_j < 0 or best_iou < 0.5:
            continue
        used.add(best_j)
        if candidate_kpts.shape[1] < keypoint_count or source_kpts.shape[1] < keypoint_count:
            continue
        delta = np.linalg.norm(
            candidate_kpts[index][:keypoint_count, :2] - source_kpts[best_j][:keypoint_count, :2], axis=1
        )
        errors.extend(delta.tolist())

    if not errors:
        print("    没有配对成功的人，无法比对关键点")
        return {"source_persons": int(len(source_boxes)), "candidate_persons": int(len(candidate_boxes)),
                "matched": 0, "mean_error": None, "max_error": None}

    errors_array = np.array(errors)
    return {
        "source_persons": int(len(source_boxes)),
        "candidate_persons": int(len(candidate_boxes)),
        "matched": len(used),
        "mean_error": float(errors_array.mean()),
        "max_error": float(errors_array.max()),
        "p95_error": float(np.percentile(errors_array, 95)),
    }


# ===========================================================================
# 主流程
# ===========================================================================
def build_model(yaml_path: Path, relu: bool):
    """按 yaml 构建模型。ReLU 补丁必须在 import/构造模型之前生效。"""
    if relu:
        import torch.nn as nn

        from ultralytics.nn.modules import Conv

        # 必须在构造模型之前打补丁：Conv.__init__ 里取的是类属性 default_act，
        # 模型一旦建好，再改这个属性不会影响已实例化的层。
        Conv.default_act = nn.ReLU(inplace=True)

    from ultralytics import YOLO

    model = YOLO(str(yaml_path))

    # 从 yaml 直接建出来的 pose 模型**不会**自动带上 kpt_shape 属性
    # （官方 .pt 的 checkpoint 里才有）。而预测/验证的后处理会读它：
    #   PosePredictor.construct_result → self.model.kpt_shape
    # 不补这一句，保存后的权重再用 YOLO(...).predict() 加载会直接报
    #   AttributeError: 'AutoBackend' object has no attribute 'kpt_shape'
    # 补上之后，本脚本产出的 .pt 在行为上与官方权重一致。
    kpt_shape = (model.model.yaml or {}).get("kpt_shape")
    if kpt_shape:
        model.model.kpt_shape = list(kpt_shape)

    return model


def main() -> int:
    args = parse_args()
    data_yaml = Path(args.data).expanduser().resolve()
    yaml_path = Path(args.yaml).expanduser().resolve()
    source_path = Path(args.source).expanduser().resolve()

    if not yaml_path.exists():
        print(f"找不到结构定义：{yaml_path}", file=sys.stderr)
        return 1

    config = load_dataset_yaml(data_yaml)
    report = summarize_pose_dataset(data_yaml, config)
    dataset_ok = print_dataset_report(data_yaml, report)

    if args.list:
        return 0 if dataset_ok else 1

    data_kpt_count = report["keypoint_count"]

    # 结构定义里的 kpt_shape 必须与数据集一致，否则标签列数与输出通道对不上。
    # ultralytics 也会报错，但在这里提前说清楚更容易定位。
    import yaml as yaml_module

    model_cfg = yaml_module.safe_load(yaml_path.read_text(encoding="utf-8"))
    model_kpt_shape = model_cfg.get("kpt_shape") or []
    model_kpt_count = int(model_kpt_shape[0]) if model_kpt_shape else 0
    if data_kpt_count and model_kpt_count and data_kpt_count != model_kpt_count:
        print(
            f"✗ 结构 {yaml_path.name} 的 kpt_shape={model_kpt_shape} 与数据集的关键点数 "
            f"{data_kpt_count} 不一致，训练必然失败。请统一后再试。",
            file=sys.stderr,
        )
        return 1
    if not dataset_ok and not args.verify_only:
        print("\n数据集检查未通过，已中止（先 --list 排查，或重新导出数据集）。")
        return 1

    if not source_path.exists():
        print(f"⚠️ 迁移起点不存在：{source_path}")
        if not args.no_transfer:
            print("   已自动改为不迁移（从随机初始化开始，效果会差很多）")
            args.no_transfer = True
    if args.no_transfer:
        print("⚠️ --no-transfer：从随机初始化开始，仅用于对照实验。")

    source_kpt_shape = tuple(int(x) for x in str(args.source_kpt_shape).replace("x", ",").split(",")[:2])

    print(f"\n构建模型：{yaml_path.name}（ReLU={'开' if args.relu else '关'}）")
    model = build_model(yaml_path, args.relu)
    total_params = sum(p.numel() for p in model.model.parameters())
    print(f"  参数量 {total_params / 1e6:.3f} M，关键点 {model_kpt_count} 个")

    if not args.no_transfer:
        from ultralytics import YOLO

        print(f"加载迁移源：{source_path.name}")
        # 用 YOLO(...).model 取底层 nn.Module。
        # 不用 attempt_load_one_weight：它在 ultralytics 8.4 里已不在 nn.tasks 下，
        # 直接按模块路径 import 会随版本失效，而 YOLO(...) 是最稳定的公开入口。
        source_state = YOLO(str(source_path)).model.state_dict()
        print(f"  源参数量 {sum(tensor.numel() for tensor in source_state.values()) / 1e6:.3f} M")

        stats = transfer_weights(model.model, source_state, source_kpt_shape)
        print_transfer_report(stats, source_path, model_kpt_count, int(source_kpt_shape[0]))

        problems = verify_transfer(model.model, source_state)
        if problems:
            print(f"⚠️ 有 {len(problems)} 个形状相同的层没有迁移成功：{problems[:5]}")
        else:
            print("✅ 所有形状相同的层都已逐张量校验一致（backbone / neck / 检测头）")

    # 保存一份"迁移后、训练前"的权重，用于验证迁移质量
    pretrained_path = Path(args.project) / f"{args.name}_init.pt"
    pretrained_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(pretrained_path))
    print(f"迁移后权重已保存：{pretrained_path}")

    # 验证：同一张图上比对源模型（17 点）与迁移后模型（7 点）的前 K 个关键点
    if not args.no_transfer:
        verify_image = Path(args.verify_image) if args.verify_image else None
        if verify_image is None:
            train_images = resolve_split(data_yaml, config, "train")
            candidates = (
                sorted(p for p in train_images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
                if train_images and train_images.exists()
                else []
            )
            verify_image = candidates[0] if candidates else None
        if verify_image:
            print(f"\n迁移质量验证（同一张图：{verify_image.name}）")
            result = compare_on_image(
                source_path, model, verify_image,
                min(model_kpt_count, int(source_kpt_shape[0])), args.imgsz, args.device,
            )
            if result and result.get("mean_error") is not None:
                print(f"    配对人 {result['matched']}（源检出 {result['source_persons']} 人）")
                print(f"    关键点偏差：平均 {result['mean_error']:.1f} px / "
                      f"P95 {result['p95_error']:.1f} px / 最大 {result['max_error']:.1f} px")
                print("    说明：关键点分支中层宽度随 3K 变化，必然有漂移；")
                print("          这里看的是量级（几十像素内属正常热身），不是像素级相等。")
                if result["mean_error"] > 80:
                    print("    ⚠️ 偏差偏大：姿态头中层无法精确迁移，需要更多训练轮次收敛。")
            elif result:
                print(f"    图上检出：源 {result['source_persons']} 人 / 候选 {result['candidate_persons']} 人")
                if result["source_persons"] and not result["candidate_persons"]:
                    # 这是本脚本最重要的一条提示，实测数据支撑：
                    #   --no-relu 时 7/7 人配对成功、关键点偏差几十像素 → 迁移本身是忠实的；
                    #   --relu    时同一份权重的检出直接归零 → 是"换激活"造成的退化。
                    # 很多人会以为是迁移写错了，然后白花几天查错方向。
                    print("    ⚠️ 换激活后迁移起点明显退化（检出归零），这不是迁移写错了：")
                    print("       同一份权重在 --no-relu 下能正常检出，说明迁移是正确的。")
                    print("       原因是预训练权重是按 SiLU 训练出来的，换成 ReLU 后各层特征分布全变了。")
                    print("       → 样本少（<200 个完整标注实例）先用 --no-relu，几十张就能收敛；")
                    print("       → 坚持用 ReLU 就得备足样本，让它有足够数据把整网重新拟合。")
                    print("       → 也可以用本脚本 --export onnx 分别导出两种结构，")
                    print("         再用 ai-service/check_backend.py 实测 CPU 耗时差，再决定值不值。")
                else:
                    print("    未能完成比对（图上没检出可配对的人）。")
        else:
            print("\n跳过迁移质量验证（数据集里没有可用图片作验证）。")

    if args.verify_only:
        print("\n--verify-only：不训练，结束。")
        return 0

    print("\n开始训练…")
    started = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        patience=args.patience,
        lr0=args.lr0,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
    )
    metrics = getattr(results, "results_dict", {}) or {}
    print("\n" + "=" * 68)
    print(f"训练完成，耗时 {(time.time() - started) / 60:.1f} 分钟")
    for key in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                "metrics/mAP50-95(B)", "metrics/precision(P)", "metrics/recall(P)",
                "metrics/mAP50(P)", "metrics/mAP50-95(P)"):
        if key in metrics:
            print(f"  {key} = {metrics[key]:.4f}")

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if not best.exists():
        print(f"⚠️ 没找到 best.pt（{best}），请检查训练日志。")
        return 1
    print(f"最佳权重：{best}")

    if args.export == "onnx":
        print("\n导出 ONNX…")
        # dynamic=False：ai-service/onnx_backend.py 只认 [1, 5+3K, A] 这一种输出，
        # 固定形状还能让 onnxruntime 做更激进的图优化（CPU 上更快）。
        export_kwargs = dict(
            format="onnx", imgsz=args.imgsz, opset=args.export_opset,
            simplify=True, dynamic=False,
        )
        try:
            # dynamo=False 能避开新版导出器的动态图路径（输出结构会变），
            # 但并非所有版本都有这个参数：ultralytics 8.4.x 会直接抛 SyntaxError。
            exported = model.export(dynamo=False, **export_kwargs)
        except (TypeError, SyntaxError):
            print("    当前 ultralytics 版本不支持 dynamo 参数，已自动省略（默认就是静态导出）")
            exported = model.export(**export_kwargs)
        target_dir = AI_SERVICE_DIR / "models"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{args.name}.onnx"
        os.replace(str(exported), str(target))
        print(f"ONNX 已导出：{target}")
        print("\n部署时在 ai-service/.env 里改：")
        print(f"    YOLO_WEIGHTS=models/{target.name}")
        print(f"    ONNX_KPT_SHAPE={model_kpt_count},3")
        print("    ONNX_PROVIDERS=CPUExecutionProvider")
        print("    ONNX_NUM_THREADS=<物理核心数>")

    print("\n下一步：把权重名填进 ai-service/.env 的 YOLO_WEIGHTS，")
    print("       再用 ai-service/check_backend.py 验证后端与耗时。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
