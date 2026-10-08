#!/usr/bin/env python
"""生成 KD 训练数据集：output3 无标注帧的 **框级伪标签** + 22 张真标注图。

============================================================================
为什么需要这一步（一个绕不开的工程细节）
============================================================================
KD 不需要"标注"，但**损失函数需要一个分工**：
    - teacher 的软标签 → 蒸馏损失（关键点知识全在这里）
    - 谁来决定"哪些锚点是前景" → assigner 需要目标框

如果无标注图直接以"空标签"进数据集，ultralytics 会把它当**负样本**，
于是分类损失会拼命教模型"这张图里没有人"——而 teacher 明明检出了 10 个人。
这会把 recall 直接压死。

所以：**用 teacher 的框当伪标签**（只写框，关键点一律写 `0 0 0`）：
    - 框/分类损失：有真人标注的图用真框，无标注图用 teacher 的伪框 → assigner 正常工作
    - 关键点损失：7 个点全是 `0 0 0`（v=0 表示"未标注"）→ ultralytics 会自动 mask 掉，
      **关键点监督 100% 来自蒸馏**，这正是我们想验证的东西

写标签时必须写满 26 个字段（5 框 + 7×3 点）：pose 数据集的行格式是固定的，
只写 5 个字段 ultralytics 会直接报字段数不匹配。

============================================================================
用法
============================================================================
    cd ai-service
    python change/kd/kd_dataset.py --list        # 只看会生成什么
    python change/kd/kd_dataset.py               # 生成到 change/data/kd_pseudo/

产物：
    change/data/kd_pseudo/images/train/*.jpg     软链（不复制，省 ~120MB）
    change/data/kd_pseudo/labels/train/*.txt     26 字段，框来自 teacher，点为 0 0 0
    change/data/kd_pseudo/data.yaml
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

KD_DIR = Path(__file__).resolve().parent
if str(KD_DIR) not in sys.path:
    sys.path.insert(0, str(KD_DIR))

import kd_config as cfg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 KD 训练数据集（teacher 伪框 + 真标注）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", default=str(cfg.PSEUDO_DIR), help="输出目录")
    parser.add_argument("--teacher", default=str(cfg.TEACHER_DEFAULT))
    parser.add_argument("--frames-start", type=int, default=cfg.KD_FRAME_RANGE[0])
    parser.add_argument("--frames-end", type=int, default=cfg.KD_FRAME_RANGE[1])
    parser.add_argument("--limit", type=int, default=0, help="最多用多少帧（0 = 全部）")
    parser.add_argument("--conf", type=float, default=0.35, help="伪标签的分数阈值")
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=640, help="生成伪标签时的分辨率")
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-gt", action="store_true", help="不加入 22 张真标注图（只用无标注帧）")
    parser.add_argument("--list", action="store_true", help="只打印计划，不生成")
    return parser.parse_args()


def frame_paths(start: int, end: int, limit: int = 0) -> List[Path]:
    frames = sorted(path for path in cfg.FRAMES_DIR.glob("*") if path.suffix.lower() in cfg.IMAGE_SUFFIXES)
    selected = frames[start:end]
    return selected[:limit] if limit else selected


def make_label_line(box_xyxy: Tuple[float, float, float, float], width: int, height: int,
                    kpt_count: int) -> str:
    """一行 YOLO-pose 标签：cls cx cy w h + K×(x y v)。

    关键点固定写 `0 0 0`（v=0 = 未标注）：ultralytics 里 `kpt_mask = gt_kpt[...,2] != 0`，
    v=0 的点不会参与关键点损失 —— 于是关键点监督完全来自蒸馏损失。
    """
    x1, y1, x2, y2 = box_xyxy
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    box_w = (x2 - x1) / width
    box_h = (y2 - y1) / height
    parts = [f"0 {cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}"]
    parts.extend(["0.000000 0.000000 0"] * kpt_count)
    return " ".join(parts)


def link_or_copy(source: Path, target: Path) -> str:
    """优先软链（省磁盘），失败则复制。

    为什么要软链：output3 有 485 帧 × ~250KB ≈ 120MB，而这些只是训练用的中间数据，
    复制一份纯属浪费；但软链在某些文件系统/网络盘上会失败，所以要有回退。
    """
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(source.resolve(), target)
        return "symlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def collect_gt_pairs(gt_images_dir: Path) -> Dict[str, List[Path]]:
    """收集真标注图（有标签文件的才算，标签为空也是合法负样本）。"""
    pairs: Dict[str, List[Path]] = {"train": [], "val": []}
    for split in ("train", "val"):
        folder = gt_images_dir / split
        if not folder.is_dir():
            continue
        pairs[split] = sorted(path for path in folder.glob("*") if path.suffix.lower() in cfg.IMAGE_SUFFIXES)
    return pairs


def gt_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    frames = frame_paths(args.frames_start, args.frames_end, args.limit)
    gt_pairs = collect_gt_pairs(cfg.GT_IMAGES_DIR)

    print("=" * 72)
    print("KD 训练数据集生成计划")
    print(f"  无标注帧：output3[{args.frames_start}:{args.frames_end}] → {len(frames)} 帧"
          f"（伪标签分辨率 {args.imgsz}，conf {args.conf}）")
    if not args.no_gt:
        for split, items in gt_pairs.items():
            print(f"  真标注图：{split} {len(items)} 张")
    print(f"  输出：{out_dir}")
    print("=" * 72)

    if args.list:
        for path in frames[:5]:
            print(f"  - {path.name}")
        if len(frames) > 5:
            print(f"  ...（共 {len(frames)}）")
        return 0

    # ---------------- 目录 ----------------
    train_images = out_dir / "images" / "train"
    train_labels = out_dir / "labels" / "train"
    val_images = out_dir / "images" / "val"
    val_labels = out_dir / "labels" / "val"
    for folder in (train_images, train_labels, val_images, val_labels):
        folder.mkdir(parents=True, exist_ok=True)

    # ---------------- teacher 生成伪框 ----------------
    from ultralytics import YOLO

    teacher = YOLO(args.teacher)
    stats: Dict[str, object] = {"frames": 0, "instances": 0, "empty_frames": 0,
                                "link_mode": set(), "seen": 0}

    if frames:
        results = teacher.predict([str(path) for path in frames], imgsz=args.imgsz, conf=args.conf,
                                  iou=args.iou, device=args.device, verbose=False, stream=True)
        for frame_path, result in zip(frames, results):
            stats["seen"] = int(stats["seen"]) + 1
            height, width = result.orig_shape[:2]
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
            lines = [make_label_line(tuple(float(v) for v in box), width, height, cfg.KPT_SHAPE[0])
                     for box in boxes]
            if not lines:
                stats["empty_frames"] = int(stats["empty_frames"]) + 1
                # 一帧都没检出：不写进训练集（写个空标签就等于告诉模型"这里没人"）
                continue
            stats["frames"] = int(stats["frames"]) + 1
            stats["instances"] = int(stats["instances"]) + len(lines)
            target_image = train_images / frame_path.name
            stats["link_mode"].add(link_or_copy(frame_path, target_image))  # type: ignore[union-attr]
            (train_labels / f"{frame_path.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- 真标注图 ----------------
    gt_stats: Dict[str, int] = {}
    if not args.no_gt:
        for split, items in gt_pairs.items():
            target_images = train_images if split == "train" else val_images
            target_labels = train_labels if split == "train" else val_labels
            copied = 0
            for image_path in items:
                label_path = gt_label_path(image_path)
                if not label_path.exists():
                    continue
                link_or_copy(image_path, target_images / image_path.name)
                shutil.copy2(label_path, target_labels / f"{image_path.stem}.txt")
                copied += 1
            gt_stats[split] = copied

    # ---------------- data.yaml ----------------
    data_yaml = out_dir / "data.yaml"
    names_block = "\n".join(f"  {index}: {name}" for index, name in cfg.CLASS_NAMES.items())
    data_yaml.write_text(
        "# 由 change/kd/kd_dataset.py 生成（KD 训练用）\n"
        "# 框：无标注帧来自 teacher 伪标签；关键点一律 0 0 0（未标注）→ 关键点监督只来自蒸馏\n"
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"kpt_shape: [{cfg.KPT_SHAPE[0]}, {cfg.KPT_SHAPE[1]}]\n"
        f"flip_idx: {cfg.FLIP_IDX}\n"
        "nc: 1\n"
        "names:\n"
        f"{names_block}\n",
        encoding="utf-8",
    )

    train_count = len(list(train_images.glob("*")))
    val_count = len(list(val_images.glob("*")))
    print("\n" + "=" * 72)
    print(f"✅ 数据集已生成：{data_yaml}")
    print(f"   训练图 {train_count} 张（其中无标注帧 {stats['frames']} 张、"
          f"伪实例 {stats['instances']} 个；真标注 {gt_stats.get('train', 0)} 张）")
    print(f"   验证图 {val_count} 张（真标注 {gt_stats.get('val', 0)} 张）")
    print(f"   整帧无检出的帧（已跳过，避免教模型'这里没人'）：{stats['empty_frames']}")
    print(f"   图片落地方式：{sorted(stats['link_mode']) or '（无）'}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
