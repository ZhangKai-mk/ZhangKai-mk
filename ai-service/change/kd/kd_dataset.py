"""知识蒸馏实验台 —— 数据配方：少量真框（GT） + 大量无标注帧。

============================================================================
为什么要有这个文件
============================================================================
蒸馏的数据需求与常规训练**完全不同**：
  · 常规训练需要"每张图都有标签"；
  · 蒸馏只需要"每张图都能过一遍 teacher"，标签可有可无。

本项目手上正好是这种结构：
  · 22 张有框标注（但**关键点一个都没标**）—— 只够供 box/cls 两路；
  · output3 有 485 帧无标注监控画面 —— 关键点监督 100% 靠 teacher 给。

如果把这两类图混在一个 batch 里直接丢给 ultralytics，会出一个很隐蔽的问题：
v8 的损失把"没有目标的图"当作**背景负样本**（把该处的分类分数往 0 压），
而 teacher 在那些帧上明明检出了人 —— 等于让学生同时听两个互相矛盾的老师。
所以本文件的核心设计是：

    **让每个 batch 内部同质**：要么整批都是有 GT 的图，要么整批都是无标注帧。
    有 GT 的批：GT 损失 + 蒸馏损失都算；
    无标注的批：只算蒸馏损失（GT 项直接跳过）。

============================================================================
实现方式（为什么不自己写 Dataset）
============================================================================
自己写 Dataset 就要连带接管增强、mosaic、letterbox、collate —— 那是 ultralytics
最不该被复制的一部分（口径一旦不一致，"和官方训练可比"这个前提就没了）。
所以这里的做法是：

    生成一份"软链接视图"  change/data/kd_mixed/
        images/train/gt_00000.jpg -> 真图（有标签）
        labels/train/gt_00000.txt -> 真标签（软链接）
        images/train/ul_00000.jpg -> output3 某一帧
        labels/train/ul_00000.txt -> **空文件**（占位，见下方说明）
    然后完全交给 ultralytics 的标准管线，只在 batch 采样上做手脚。

⚠️ 空标签文件是**有意的占位**，不是"把无标注帧当负样本"：
   batch 同质化保证了这些样本永远不会进入 GT 损失那一支（见 KD_PREFIX 与
   kd_losses.KDPoseLoss 的 `has_gt` 判断）。留空文件只是为了让 ultralytics
   的"图片-标签配对检查"通过（缺失标签文件它会静默当背景处理，反而更难排查）。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from kd_config import (AI_SERVICE_DIR, CHANGE_DIR, MIXED_DATA_DIR, PROJECT_ROOT,
                       DatasetSpec)

# 文件名前缀：GT 图用 gt_，无标注图用 ul_。
# 这两个前缀同时承担三个职责（都是有意的）：
#   ① 排序后 GT 一定排在前面（g < u），采样器可以按索引区间切分；
#   ② 训练日志/报错里一眼能看出这张图属于哪一类；
#   ③ 训练时判断"这个 batch 有没有真标签"（见 kd_losses）。
GT_PREFIX = "gt_"
UL_PREFIX = "ul_"

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ===========================================================================
# 图片清单
# ===========================================================================
def load_gt_images(data_yaml: Path) -> Tuple[List[Path], List[Path]]:
    """读 YOLO 数据集里的 train / val 图片清单。

    复用 train_pose_annotations 的解析（`path`/`train`/`val` 三者的相对路径规则
    容易写错，不能在这里重新实现一遍）。
    """
    import train_pose_annotations as tpa

    config = tpa.load_dataset_yaml(data_yaml)
    train_dir = tpa.resolve_split(data_yaml, config, "train")
    val_dir = tpa.resolve_split(data_yaml, config, "val")

    def collect(folder: Optional[Path]) -> List[Path]:
        if folder is None or not folder.exists():
            return []
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

    return collect(train_dir), collect(val_dir)


def collect_unlabeled_images(spec: DatasetSpec) -> List[Path]:
    """按帧号区间收集无标注帧。

    ⚠️ 区间必须避开量化实验用过的两段（前 100 帧是 calib.npz 校准集、
    300~319 是量化精度评测集）。混进去会让人误以为"蒸馏提升了精度"，
    实际是训练见过的图在评测里重复出现。默认区间 320~485 就是为这个留的。
    """
    start, end = spec.frame_range
    images: List[Path] = []
    for directory in spec.unlabeled_dirs:
        folder = Path(directory)
        if not folder.is_absolute():
            folder = PROJECT_ROOT / directory
        if not folder.is_dir():
            print(f"  ⚠️ 无标注帧目录不存在，已跳过：{folder}")
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            # 帧名形如 frame_00320.jpg —— 按数字区间筛，避免把别的命名混进来
            digits = "".join(ch for ch in path.stem if ch.isdigit())
            if not digits:
                continue
            index = int(digits)
            if start <= index < end:
                images.append(path)
    return images


# ===========================================================================
# 生成软链接数据集
# ===========================================================================
def _link_or_copy(source: Path, target: Path) -> None:
    """优先软链接（省磁盘、秒级完成），失败（跨设备/权限）时退化为复制。"""
    import shutil

    if target.exists() or target.is_symlink():
        return
    try:
        target.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, target)


def build_mixed_dataset(spec: DatasetSpec, *, force: bool = False,
                        verbose: bool = True) -> Dict[str, object]:
    """把 GT 图 + 无标注帧组织成一份 ultralytics 能直接吃的数据集。

    产物：
        change/data/kd_mixed/data.yaml
        change/data/kd_mixed/images|labels/train/{gt_,ul_}*
        change/data/kd_mixed/images|labels/val/*        （就是原数据集的 val）
    """
    import yaml

    data_yaml = spec.resolve_data_yaml()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"找不到 GT 数据集：{data_yaml}")

    train_images, val_images = load_gt_images(data_yaml)
    unlabeled = collect_unlabeled_images(spec)
    if not train_images:
        raise RuntimeError(f"{data_yaml} 里没有训练图片，先在前端导出数据集")
    if spec.gt_ratio > 0 and not unlabeled:
        print("  ⚠️ 一份无标注帧都没有：退化成「只用 GT 训练」，蒸馏的作用会大打折扣")

    train_images_dir = MIXED_DATA_DIR / "images" / "train"
    train_labels_dir = MIXED_DATA_DIR / "labels" / "train"
    val_images_dir = MIXED_DATA_DIR / "images" / "val"
    val_labels_dir = MIXED_DATA_DIR / "labels" / "val"
    for folder in (train_images_dir, train_labels_dir, val_images_dir, val_labels_dir):
        folder.mkdir(parents=True, exist_ok=True)

    def label_of(image: Path) -> Path:
        """图片路径 → 对应的标签路径（把路径里的 images 换成 labels）。"""
        parts = list(image.parts)
        if "images" in parts:
            parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
            return Path(*parts).with_suffix(".txt")
        return image.with_suffix(".txt")

    stats = {"gt": 0, "unlabeled": 0, "gt_missing_labels": 0, "val": 0}
    gt_records: List[Tuple[str, Path, Optional[Path]]] = []

    for index, image in enumerate(train_images):
        name = f"{GT_PREFIX}{index:05d}{image.suffix.lower()}"
        label = label_of(image)
        _link_or_copy(image, train_images_dir / name)
        if label.is_file():
            _link_or_copy(label, train_labels_dir / f"{GT_PREFIX}{index:05d}.txt")
        else:
            # 缺标签文件时补一个空的：ultralytics 对"缺文件"是静默按背景处理的，
            # 会让人以为样本没问题。补空文件并在报告里点名，才能发现真问题。
            (train_labels_dir / f"{GT_PREFIX}{index:05d}.txt").write_text("", encoding="utf-8")
            stats["gt_missing_labels"] += 1
        gt_records.append((f"{GT_PREFIX}{index:05d}", image, label if label.is_file() else None))
        stats["gt"] += 1

    for index, image in enumerate(unlabeled):
        name = f"{UL_PREFIX}{index:05d}{image.suffix.lower()}"
        _link_or_copy(image, train_images_dir / name)
        # 空标签 = 占位（该样本永远不会进 GT 损失那一支，理由见文件头注释）
        (train_labels_dir / f"{UL_PREFIX}{index:05d}.txt").write_text("", encoding="utf-8")
        stats["unlabeled"] += 1

    for index, image in enumerate(val_images):
        name = f"{index:05d}{image.suffix.lower()}"
        label = label_of(image)
        _link_or_copy(image, val_images_dir / name)
        if label.is_file():
            _link_or_copy(label, val_labels_dir / f"{index:05d}.txt")
        else:
            (val_labels_dir / f"{index:05d}.txt").write_text("", encoding="utf-8")
        stats["val"] += 1

    # 数据集描述文件：kpt_shape / flip_idx 直接抄原数据集的
    original = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    config = {
        "path": str(MIXED_DATA_DIR),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": original.get("kpt_shape", [7, 3]),
        "flip_idx": original.get("flip_idx", [0, 2, 1, 4, 3, 6, 5]),
        "nc": original.get("nc", 1),
        "names": original.get("names", {0: "person"}),
    }
    (MIXED_DATA_DIR / "data.yaml").write_text(
        "# 由 kd/kd_dataset.py 生成：GT 图（gt_*）+ 无标注帧（ul_*）\n"
        "# ⚠️ 这是一份软链接视图；GT 或帧区间变了要重新生成（--rebuild-data）。\n"
        + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    stats["gt_count"] = stats["gt"]
    stats["unlabeled_count"] = stats["unlabeled"]
    stats["data_yaml"] = str(MIXED_DATA_DIR / "data.yaml")
    stats["gt_prefix_count"] = stats["gt"]

    if verbose:
        print("=" * 68)
        print("混合数据集已生成")
        print(f"  目录    ：{MIXED_DATA_DIR}")
        print(f"  训练图  ：GT {stats['gt']} 张（标签缺失 {stats['gt_missing_labels']} 张）"
              f" + 无标注 {stats['unlabeled']} 帧")
        print(f"  验证图  ：{stats['val']} 张（沿用原数据集的 val）")
        print(f"  GT 比例 ：{spec.gt_ratio}（按 batch 控制，见 kd_dataset 文件头说明）")
        print("=" * 68)

    return stats


# ===========================================================================
# 同质 batch 采样
# ===========================================================================
class HomogeneousBatchSampler:
    """每个 batch 要么全是有 GT 的图，要么全是无标注帧。

    为什么不用普通随机采样：见文件头注释（会让"无标注帧"被当作背景负样本，
    与蒸馏目标直接冲突）。

    为什么可以靠"索引区间"判断类别：
        ultralytics 的 YOLODataset 按文件名排序加载，而我们把 GT 图命名为
        `gt_*`、无标注帧命名为 `ul_*`（'g' < 'u'），所以 GT 一定占前 n_gt 个索引。
        ⚠️ 这个假设在 train_kd.py 里会被**显式校验**（读 dataset.im_files 逐条比对），
        校验不过就直接报错 —— 不能让它静默错下去。
    """

    def __init__(self, n_gt: int, n_unlabeled: int, batch_size: int, gt_ratio: float,
                 seed: int = 0, drop_last: bool = False) -> None:
        self.n_gt = int(n_gt)
        self.n_unlabeled = int(n_unlabeled)
        self.batch_size = max(1, int(batch_size))
        self.gt_ratio = float(gt_ratio)
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        self.epoch += 1     # 每轮采样顺序不同（否则每个 epoch 的 batch 完全一样）
        rng = random.Random(self.seed * 100003 + self.epoch)
        gt_indices = list(range(self.n_gt))
        unlabeled_indices = list(range(self.n_gt, self.n_gt + self.n_unlabeled))
        rng.shuffle(gt_indices)
        rng.shuffle(unlabeled_indices)

        batches: List[List[int]] = []
        if self.gt_ratio > 0 and self.n_gt > 0 and self.n_unlabeled > 0:
            # 交替产出：按比例决定 GT 批与无标注批的个数
            ratio = min(max(self.gt_ratio, 0.0), 1.0)
            total = int((self.n_gt + self.n_unlabeled) / self.batch_size)
            n_gt_batches = max(1, int(round(total * ratio)))
            n_ul_batches = max(0, total - n_gt_batches)
            gt_pool = list(gt_indices)
            ul_pool = list(unlabeled_indices)
            for _ in range(n_gt_batches):
                take = self._take(gt_pool, gt_indices, rng)
                batches.append(take)
            for _ in range(n_ul_batches):
                take = self._take(ul_pool, unlabeled_indices, rng)
                batches.append(take)
        elif self.n_gt > 0 and (self.gt_ratio <= 0 or self.n_unlabeled == 0):
            # 只用 GT（纯监督训练，作为蒸馏的对照下界）
            pool = list(gt_indices)
            while len(pool) >= self.batch_size:
                batches.append(pool[: self.batch_size])
                pool = pool[self.batch_size:]
            if pool and not self.drop_last:
                batches.append(pool)
        else:
            pool = list(unlabeled_indices)
            while len(pool) >= self.batch_size:
                batches.append(pool[: self.batch_size])
                pool = pool[self.batch_size:]
            if pool and not self.drop_last:
                batches.append(pool)

        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def _take(self, pool: List[int], source: Sequence[int], rng: random.Random) -> List[int]:
        """从 pool 里取一个 batch；pool 空了就重新洗一遍（小数据集必然循环）。"""
        if len(pool) < self.batch_size:
            extra = list(source)
            rng.shuffle(extra)
            pool.extend(extra)
        take = pool[: self.batch_size]
        del pool[: self.batch_size]
        return take

    def __len__(self) -> int:
        total = self.n_gt + self.n_unlabeled
        return max(1, total // max(1, self.batch_size))
