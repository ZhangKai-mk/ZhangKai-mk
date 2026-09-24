#!/usr/bin/env python
"""知识蒸馏实验台 —— 在线蒸馏训练（路线 B）。

============================================================================
它做什么
============================================================================
    teacher（17 点，冻结）  ──┐
                              ├─ 同一张增强后的图 → 各自的 head raw 输出 → 三路蒸馏损失
    student（7 点，待训）    ──┘
                              └─ 有真标签的批另外算官方 GT 损失

与"伪标签"路线的区别：这里是**真软标签**（对齐 teacher 的分布本身，
不是把它的输出阈值化成确定标签），并且 student 与 teacher 看到的是
同一张经过相同增强的图，锚点天然一一对应。

============================================================================
两处注入点（都是 B0 探针在 ultralytics 8.4.147 上实测出来的）
============================================================================
① 损失函数
   `BaseModel.loss()` 里是**惰性创建** criterion 的：
       if getattr(self, "criterion", None) is None: self.criterion = self.init_criterion()
   所以只要在第一次前向之前把 `model.criterion` 换成我们的 KDPoseLoss，
   ultralytics 自己不会覆盖它，也不需要猴子补丁。
   注入时机：自定义 Trainer 的 `_setup_train()` 末尾（此时 optimizer 已建好、
   模型已在设备上，但训练循环还没开始）。

② batch 采样
   为了让"无标注帧"永远不进 GT 损失（否则被当背景负样本，反向拉平蒸馏），
   必须让每个 batch 内部同质。做法是在 `_setup_train()` 里替换
   `train_loader.batch_sampler`，并**校验** dataset.im_files 的前 n_gt 个
   确实都是 `gt_` 前缀（不校验就可能静默用错了区间）。

⚠️ 迁移初始化必须在 `super()._setup_train()` **之前**做：
   那一步会建 optimizer，之后改权重虽然也能跑（参数对象是同一个），
   但第一轮的更新会基于被覆盖前后的混合状态，不利于复现。

用法：
    cd ai-service/change
    python kd/train_kd.py --list
    python kd/train_kd.py --experiment G2_relu_random --epochs 2 --imgsz 320   # 冒烟
    python kd/train_kd.py --experiment G3_relu_transfer --export onnx
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# ---- 环境保护与路径（必须在 import ultralytics 之前）----
os.environ.setdefault("YOLO_AUTOINSTALL", "false")   # 否则会把 GPU 版 onnxruntime 换成 CPU 版

KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
for _path in (KD_DIR, CHANGE_DIR, AI_SERVICE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import kd_config  # noqa: E402  (路径插好之后才能 import)


# ===========================================================================
# 自定义 Trainer
# ===========================================================================
def _make_trainer_class():
    """延迟导入 ultralytics，避免脚本一启动就触发它的一堆检查。"""
    from ultralytics.models.yolo.pose import PoseTrainer

    from kd_dataset import GT_PREFIX, HomogeneousBatchSampler
    from kd_losses import KDPoseLoss

    class KDPoseTrainer(PoseTrainer):
        """把蒸馏损失与同质采样挂进官方训练循环。

        用类属性传配置（而不是塞进 args）：ultralytics 会校验未知参数并直接报错，
        往 overrides 里塞自定义键是行不通的。
        """

        experiment = None       # ExperimentSpec
        dataset_spec = None     # DatasetSpec
        distill_spec = None     # DistillSpec
        student_spec = None     # StudentSpec
        teacher_spec = None     # TeacherSpec
        mixed_stats: Dict = {}

        # ------------------------------------------------------------------
        def get_model(self, cfg=None, weights=None, verbose=True):
            """建好 student 后**立刻**做初始化配方。

            为什么挂在这里而不是 `_setup_train` 里：
              ① ultralytics 是**在 `_setup_train` 内部**才建模型的（进入该方法时
                 `self.model` 还是 yaml 路径字符串 —— 本文件第一版就踩了这个坑，
                 报 `'str' object has no attribute 'parameters'`）；
              ② 而 `_setup_train` 紧接着就会建 optimizer，迁移必须排在它前面。
            挂在 `get_model` 里两个条件同时满足。
            """
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            self._apply_init_transfer(model)
            return model

        # ------------------------------------------------------------------
        def _setup_train(self, *args, **kwargs):
            super()._setup_train(*args, **kwargs)
            self._prepare_teacher()
            self._install_kd_criterion()

        # ------------------------------------------------------------------
        def _prepare_teacher(self):
            """加载并冻结 teacher（保留它自己的 17 点结构，不能用 student 的 yaml）。"""
            from ultralytics import YOLO

            teacher_path = self.teacher_spec.resolve()
            if not teacher_path.is_file():
                raise FileNotFoundError(f"teacher 权重不存在：{teacher_path}")
            teacher = YOLO(str(teacher_path)).model
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad = False
            device = getattr(self, "device", None) or next(self.model.parameters()).device
            self.teacher_model = teacher.to(device)
            print(f"[KD] teacher：{teacher_path.name}"
                  f"（{self.teacher_spec.kpt_shape[0]} 关键点，已冻结并放在 {device}）")

        # ------------------------------------------------------------------
        def _apply_init_transfer(self, model):
            """按 student 的配方做初始化（随机 / 从 teacher 迁移）。"""
            spec = self.student_spec
            if spec.init_transfer == "none":
                print("[KD] student 初始化：随机（对照组的起点）")
                return

            init_path = spec.resolve_init()
            if init_path is None or not init_path.is_file():
                raise FileNotFoundError(f"迁移起点不存在：{spec.init_from}")

            import train_pose_annotations as tpa
            from ultralytics import YOLO

            source_state = YOLO(str(init_path)).model.state_dict()
            stats = tpa.transfer_weights(model, source_state, self.teacher_spec.kpt_shape)
            problems = tpa.verify_transfer(model, source_state)
            print(f"[KD] student 初始化：从 {init_path.name} 迁移 → "
                  f"整层 {stats['exact']} / 关键点行切片 {stats['kpt_slice']} / "
                  f"块拷贝 {stats['block']} / 跳过 {stats['skipped']}")
            if problems:
                print(f"[KD] ⚠️ 有 {len(problems)} 个形状相同的层没有对齐：{problems[:3]}")
            print("[KD] ⚠️ 已知事实：ReLU student 走这条迁移会打坏起点（检出 0 人）——"
                  "蒸馏能不能救回来正是本实验要回答的")

        # ------------------------------------------------------------------
        def _install_kd_criterion(self):
            """注入 KDPoseLoss（criterion 是惰性创建的，这里设了就生效）。"""
            from kd_losses import KDPoseLoss

            criterion = KDPoseLoss(self.model, self.teacher_model, self.distill_spec)
            self.model.criterion = criterion
            print(f"[KD] 蒸馏损失已注入：T={self.distill_spec.temperature}，"
                  f"box={self.distill_spec.box_weight} cls={self.distill_spec.cls_weight} "
                  f"kpt={self.distill_spec.kpt_weight} feat={self.distill_spec.feat_weight}，"
                  f"kpt_conf_min={self.distill_spec.kpt_conf_min}，"
                  f"gt_weight={self.distill_spec.gt_weight}"
                  f"（student 关键点通道 {criterion.student_kpt_channels}）")

        # ------------------------------------------------------------------
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            """用同质批采样器**重建**训练 dataloader。

            ⚠️ 为什么不能在 `_setup_train()` 之后替换采样器（第一版就是这么写的，实测失败）：
              · ultralytics 训练用的是 `InfiniteDataLoader`，它在 `__init__` 里就做了
                `object.__setattr__(self, "batch_sampler", _RepeatSampler(...))`
                紧接着 `self.iterator = super().__iter__()` —— **构造完就已经开始取数据了**；
              · 它内部是 `while True: yield from iter(self.sampler)`，
                当前这轮 BatchSampler（182 张 / batch 4 ≈ 45 批）不耗尽就不会重新读 sampler。
                结果是：整个第一个 epoch 仍在用官方随机采样（实测报错信息里能看到
                同一个 batch 混着 1 张 GT + 3 张无标注帧）。
            所以必须在这里自己造 loader，让 `_RepeatSampler` 从第一帧开始就包着我们的采样器。
            """
            from pathlib import Path

            loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode != "train" or rank not in (-1, 0):
                return loader

            dataset = getattr(loader, "dataset", None)
            im_files = list(getattr(dataset, "im_files", []) or [])
            if not im_files:
                return loader

            names = [Path(str(item)).name for item in im_files]
            n_gt = sum(1 for name in names if name.startswith(GT_PREFIX))
            n_ul = len(names) - n_gt
            # 关键校验：GT 必须集中在前面，采样器才能用"索引区间"区分两类样本
            if n_gt and any(not name.startswith(GT_PREFIX) for name in names[:n_gt]):
                raise RuntimeError(
                    "数据集顺序与假设不符：GT 图不在前 n_gt 个位置。"
                    f"前 5 个文件是 {names[:5]}。请用 --rebuild-data 重新生成混合数据集"
                )

            sampler = HomogeneousBatchSampler(
                n_gt=n_gt, n_unlabeled=n_ul, batch_size=int(batch_size),
                gt_ratio=self.dataset_spec.gt_ratio, seed=int(self.args.seed),
            )
            from ultralytics.data.build import InfiniteDataLoader

            num_workers = int(getattr(loader, "num_workers", 0) or 0)
            rebuilt = InfiniteDataLoader(
                dataset=dataset,
                batch_sampler=sampler,          # 传了 batch_sampler 就不能再传 batch_size/shuffle
                num_workers=num_workers,
                collate_fn=loader.collate_fn,
                pin_memory=bool(getattr(loader, "pin_memory", False)),
                drop_last=False,
                worker_init_fn=getattr(loader, "worker_init_fn", None),
                persistent_workers=bool(getattr(loader, "persistent_workers", False)) and num_workers > 0,
                prefetch_factor=getattr(loader, "prefetch_factor", None) if num_workers > 0 else None,
                timeout=float(getattr(loader, "timeout", 0) or 0),
            )
            print(f"[KD] 同质批采样：GT {n_gt} 张 / 无标注 {n_ul} 帧，batch={batch_size}，"
                  f"GT 批次占比 {self.dataset_spec.gt_ratio}"
                  f"（重建 dataloader，从第一帧起生效）")

            # ⚠️ 传了 batch_sampler 之后，DataLoader 的 batch_size 会是 None，
            # 而 ultralytics 的 `_build_train_pipeline()` 会读
            #     len(self.train_loader.sampler) % self.train_loader.batch_size
            # 直接报 `unsupported operand type(s) for %: 'int' and 'NoneType'`。
            # 这两个属性只是被它用来算"最后一个不完整 batch 怎么处理"，
            # 补上不影响真实迭代顺序（真实顺序由 batch_sampler 决定）。
            # ⚠️ 必须用 object.__setattr__ 绕过 DataLoader.__setattr__ 的保护：
            # 它会拦 batch_size / sampler / drop_last 并抛 ValueError
            # （"batch_size attribute should not be set after ... is initialized"）。
            object.__setattr__(rebuilt, "batch_size", int(batch_size))
            object.__setattr__(rebuilt, "sampler", sampler)
            return rebuilt

    return KDPoseTrainer


# ===========================================================================
# 构建 student
# ===========================================================================
def build_student(model_ref: str, spec, *, verbose: bool = True):
    """按配方建模型（激活补丁必须在建模型之前生效）。"""
    import torch.nn as nn

    from ultralytics import YOLO
    from ultralytics.nn.modules import Conv

    if spec.relu:
        # 必须在实例化之前打补丁：Conv.__init__ 读的是**类属性** default_act，
        # 模型建好之后再改，已有的层不会变。
        Conv.default_act = nn.ReLU(inplace=True)

    model = YOLO(model_ref)
    kpt_shape = (model.model.yaml or {}).get("kpt_shape")
    if kpt_shape:
        model.model.kpt_shape = list(kpt_shape)
    if verbose:
        activations = {
            "ReLU": sum(1 for _n, m in model.model.named_modules(remove_duplicate=False)
                        if isinstance(m, nn.ReLU)),
            "SiLU": sum(1 for _n, m in model.model.named_modules(remove_duplicate=False)
                        if isinstance(m, nn.SiLU)),
        }
        params = sum(p.numel() for p in model.model.parameters())
        print(f"[KD] student：{model_ref}，kpt_shape={kpt_shape}，"
              f"激活 {activations}，参数量 {params / 1e6:.3f} M")
    return model


# ===========================================================================
# 命令行
# ===========================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="知识蒸馏训练（在线响应蒸馏）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--experiment", default="", help="实验名（见 --list）")
    parser.add_argument("--list", action="store_true", help="列出所有实验")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖注册表里的轮数")
    parser.add_argument("--imgsz", type=int, default=0, help="覆盖注册表里的分辨率")
    parser.add_argument("--batch", type=int, default=0, help="覆盖注册表里的 batch")
    parser.add_argument("--device", default="", help="留空=有 GPU 就用 GPU")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--name", default="", help="训练产物目录名（默认=实验名）")
    parser.add_argument("--rebuild-data", action="store_true", help="强制重建混合数据集")
    parser.add_argument("--export", choices=["none", "onnx"], default="none")
    parser.add_argument("--export-imgsz", type=int, default=640)
    parser.add_argument("--export-opset", type=int, default=17)
    # ---- 蒸馏超参覆盖（扫描用；不改注册表就能试不同配方）----
    # 实测教训：默认权重（box=1/cls=1/kpt=2）下 KD 项是 GT 项的 ~8 倍，
    # 学生会被拽去拟合 teacher 的 raw 分布，连"检测到人"都学不会（配对率归零）。
    # 所以扫权重是必要步骤，而不是调优锦上添花。
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--box-weight", type=float, default=None)
    parser.add_argument("--cls-weight", type=float, default=None)
    parser.add_argument("--kpt-weight", type=float, default=None)
    parser.add_argument("--feat-weight", type=float, default=None)
    parser.add_argument("--kpt-conf-min", type=float, default=None)
    parser.add_argument("--gt-weight", type=float, default=None)
    return parser.parse_args()


def apply_distill_overrides(spec, args):
    """把命令行上的蒸馏超参覆盖到 DistillSpec（不动注册表）。"""
    import dataclasses

    changes = {}
    for field_name, attribute in (("temperature", "temperature"),
                                  ("box_weight", "box_weight"),
                                  ("cls_weight", "cls_weight"),
                                  ("kpt_weight", "kpt_weight"),
                                  ("feat_weight", "feat_weight"),
                                  ("kpt_conf_min", "kpt_conf_min"),
                                  ("gt_weight", "gt_weight")):
        value = getattr(args, attribute, None)
        if value is not None:
            changes[field_name] = value
    if not changes:
        return spec
    overridden = dataclasses.replace(spec, **changes, name=f"{spec.name}+override")
    print(f"[KD] 蒸馏超参被命令行覆盖：{changes}")
    return overridden


def print_experiments() -> None:
    print("可用实验：")
    for spec in kd_config.list_experiments():
        print(f"\n  {spec.name}")
        for line in kd_config.describe_experiment(spec):
            print(f"      {line}")
    print("\n提示：先用小参数冒烟（--epochs 2 --imgsz 320 --batch 4），跑通再上正式配置。")


# ===========================================================================
# 主流程
# ===========================================================================
def main() -> int:
    args = parse_args()
    if args.list or not args.experiment:
        print_experiments()
        return 0

    spec = kd_config.get_experiment(args.experiment)
    student_spec = kd_config.get_student(spec.student)
    teacher_spec = kd_config.get_teacher(spec.teacher)
    dataset_spec = kd_config.get_dataset(spec.dataset)
    distill_spec = kd_config.get_distill(spec.distill)
    distill_spec = apply_distill_overrides(distill_spec, args)

    from kd_dataset import build_mixed_dataset

    print("=" * 72)
    for line in kd_config.describe_experiment(spec):
        print(f"  {line}")
    print("=" * 72)

    # ---- 1) 准备混合数据集（软链接视图，幂等）----
    print("\n[1/4] 准备数据…")
    stats = build_mixed_dataset(dataset_spec, force=args.rebuild_data)

    # ---- 2) 建 student ----
    print("\n[2/4] 构建 student…")
    student_yaml = student_spec.resolve_yaml()
    if not student_yaml.is_file():
        # pose7_silu_random 指向的 yaml 可能不存在（同一份 yaml 不打补丁就是 SiLU 版）
        fallback = CHANGE_DIR / kd_config.STRUCT_DEFAULT_YAML
        print(f"  ℹ️ {student_yaml.name} 不存在，回退到 {fallback.name}"
              f"（ReLU 是靠补丁打的，同一份结构不打补丁即为 SiLU 版）")
        student_yaml = fallback
    model = build_student(str(student_yaml), student_spec)

    # ---- 3) 训练（注入蒸馏损失 + 同质采样）----
    trainer_class = _make_trainer_class()
    trainer_class.experiment = spec
    trainer_class.dataset_spec = dataset_spec
    trainer_class.distill_spec = distill_spec
    trainer_spec_student = student_spec
    trainer_class.student_spec = trainer_spec_student
    trainer_class.teacher_spec = teacher_spec
    trainer_class.mixed_stats = stats

    epochs = args.epochs or spec.epochs
    imgsz = args.imgsz or spec.image_size
    batch = args.batch or spec.batch
    name = args.name or spec.name
    print(f"\n[3/4] 开始训练：epochs={epochs} imgsz={imgsz} batch={batch} "
          f"lr0={spec.lr0} device={args.device or 'auto'}")

    started = time.time()
    model.train(
        data=stats["data_yaml"],
        trainer=trainer_class,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=spec.lr0,
        seed=spec.seed if args.seed < 0 else args.seed,
        device=args.device or None,
        workers=args.workers,
        project=str(kd_config.RUNS_DIR),
        name=name,
        exist_ok=True,
        plots=False,
        val=True,
        # ⚠️ amp=False 有两个理由（都实测过）：
        #   ① 离线时 ultralytics 会尝试下载 yolo26n.pt 做 AMP 检查，
        #      失败前要浪费 3×30 秒（本机 github 不可达）；
        #   ② 蒸馏的 KL/MSE 项在 fp16 下更容易出现尺度问题。
        amp=False,
    )
    elapsed = (time.time() - started) / 60
    print(f"\n[KD] 训练结束，用时 {elapsed:.1f} 分钟")

    best = Path(str(kd_config.RUNS_DIR)) / name / "weights" / "best.pt"
    if not best.is_file():
        print(f"⚠️ 没找到 best.pt（{best}）")
        return 1
    print(f"[KD] 最佳权重：{best}")

    # ---- 4) 导出 ONNX（可选）----
    if args.export == "onnx":
        print("\n[4/4] 导出 ONNX…")
        from ultralytics import YOLO

        best_model = YOLO(str(best))
        export_kwargs = dict(format="onnx", imgsz=args.export_imgsz, opset=args.export_opset,
                             simplify=True, dynamic=False)
        try:
            exported = best_model.export(dynamo=False, **export_kwargs)
        except (TypeError, SyntaxError):
            exported = best_model.export(**export_kwargs)
        kd_config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        target = kd_config.EXPORT_DIR / f"{name}.onnx"
        shutil.move(str(exported), str(target))
        print(f"[KD] ONNX 已导出：{target}")
        print("部署时在 ai-service/.env 里改：")
        print(f"    YOLO_WEIGHTS=models/{target.name}")
        print(f"    ONNX_KPT_SHAPE={student_spec.kpt_shape[0]},3")
        print("    ONNX_PROVIDERS=CPUExecutionProvider")
    else:
        print("\n[4/4] 跳过导出（需要时加 --export onnx）")

    print("\n下一步：")
    print(f"    python kd/kd_eval.py --student {best} --teacher {teacher_spec.resolve()} "
          f"--label {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
