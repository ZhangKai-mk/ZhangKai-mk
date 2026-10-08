#!/usr/bin/env python
"""在线知识蒸馏训练：17 点 teacher → 7 点 student。

============================================================================
一次训练里发生了什么
============================================================================
                          ┌─────────────── 同一张增强后的图 ───────────────┐
                          ↓                                              ↓
                    teacher (17点, 冻结)                          student (7点, 训练中)
                    boxes/scores/kpts/feats                       boxes/scores/kpts/feats
                          ↓                                              ↓
                    ┌─────┴─────────── KDPoseLoss ───────────────────────┴─────┐
                    │  kd_box (DFL 分布 KL) + kd_cls (软标签 BCE)              │
                    │  kd_kpt (前 7 个点：加权 L1 + 置信度 BCE)   [kd_feat 可选] │
                    │  + v8PoseLoss 的 GT 项（框来自真标注/teacher 伪标签）      │
                    └──────────────────────────────────────────────────────────┘

为什么关键点监督只能靠蒸馏：数据集里 7 个点全是 `0 0 0`（v=0 = 未标注），
ultralytics 会把它们全部 mask 掉（`kpt_mask = gt_kpt[...,2] != 0`），
所以 `pose_loss` 恒为 0 —— 这既是现状（真人关键点标注为 0 个），也正是本方案的意义。

============================================================================
用法
============================================================================
    cd ai-service

    # 0) 先看有哪些实验
    python change/kd/train_kd.py --list

    # 1) 准备 KD 训练数据集（teacher 伪框 + 真标注；关键点写 0 0 0）
    python change/kd/kd_dataset.py

    # 2) 训练一组（推荐先跑 G2：随机初始化 + 仅蒸馏，最能说明"蒸馏本身有效"）
    python change/kd/train_kd.py --experiment G2_relu_random_kd

    # 3) 训练完导出 ONNX（--export onnx）
    python change/kd/train_kd.py --experiment G3_relu_transfer_kd --export onnx

产物：
    ai-service/runs/kd/<实验名>/weights/best.pt
    ai-service/runs/kd/<实验名>/kd_meta.json     本条实验的完整配置与指标（供汇总脚本读）
    ai-service/models/<实验名>.onnx              导出时才有
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
for _path in (KD_DIR, CHANGE_DIR, AI_SERVICE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import kd_config as cfg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在线知识蒸馏训练（17点 teacher → 7点 student）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--experiment", help="实验名（见 --list）")
    parser.add_argument("--list", action="store_true", help="列出所有实验")
    parser.add_argument("--data", default="", help="数据集 data.yaml（默认用 kd_dataset.py 生成的）")
    parser.add_argument("--teacher", default=str(cfg.TEACHER_DEFAULT))
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0, help="0 最稳（数据量小，多进程没收益）")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖注册表里的轮数")
    parser.add_argument("--imgsz", type=int, default=0, help="覆盖注册表里的分辨率")
    parser.add_argument("--batch", type=int, default=0, help="覆盖注册表里的 batch")
    parser.add_argument("--lr0", type=float, default=0.0, help="覆盖注册表里的学习率")
    parser.add_argument("--name", default="", help="覆盖运行目录名（默认等于实验名）")
    parser.add_argument("--export", choices=["none", "onnx"], default="none")
    parser.add_argument("--export-opset", type=int, default=17)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟模式：1 epoch + imgsz 320 + batch 4（只为验证能跑通）")
    return parser.parse_args()


# ===========================================================================
# student 构建
# ===========================================================================
def build_student(experiment: cfg.KDExperiment):
    """建 7 点 student。

    ⚠️ 激活函数**不在 yaml 里**，由 `Conv.default_act` 这个类属性决定，
    所以换激活必须在建模型之前打补丁（模型一旦实例化，再改就不影响已建好的层）。

    ⚠️ 必须**两个分支都显式设置**，不能只处理 ReLU：
    `Conv.default_act` 是进程级全局状态。如果先建了一个 ReLU 模型、后面不显式改回
    SiLU，那么后面所有"SiLU 组"其实都被建成了 ReLU —— 现象是几组实验的数字
    一模一样（本目录第一版就踩了这个坑：三个不同配置的组全部检出 0）。
    """
    import torch.nn as nn

    from ultralytics import YOLO
    from ultralytics.nn.modules import Conv

    Conv.default_act = nn.ReLU(inplace=True) if experiment.activation == "relu" else nn.SiLU(inplace=True)

    model = YOLO(str(experiment.student_yaml()))
    kpt_shape = (model.model.yaml or {}).get("kpt_shape")
    if kpt_shape:
        # 从 yaml 建出来的 pose 模型不会自带 kpt_shape 属性，而预测/验证的后处理要读它
        model.model.kpt_shape = list(kpt_shape)
    return model


def activation_counts(model) -> Dict[str, int]:
    """统计激活个数。用 remove_duplicate=False：ReLU 是同一个实例被所有层共享的。"""
    import torch.nn as nn

    return {
        "ReLU": sum(1 for _n, m in model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.ReLU)),
        "SiLU": sum(1 for _n, m in model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.SiLU)),
    }


def transfer_into_student(student, teacher_weights: Path) -> Dict:
    """把 17 点 teacher 的权重迁移进 7 点 student。

    直接复用 `train_pose_annotations.transfer_weights`（同一套关键点行切片逻辑），
    不另写一份 —— 否则"迁移"和"蒸馏"两处的语义可能悄悄不一致。
    """
    import train_pose_annotations as tpa
    from ultralytics import YOLO

    teacher_state = YOLO(str(teacher_weights)).model.state_dict()
    stats = tpa.transfer_weights(student.model, teacher_state, (17, 3))
    problems = tpa.verify_transfer(student.model, teacher_state)
    stats["verify_problems"] = len(problems)
    stats.pop("details", None)          # 明细太长，不进 meta
    stats.pop("sliced_names", None)
    return stats


# ===========================================================================
# 蒸馏注入
# ===========================================================================
def make_injector(teacher_weights: Path, hyper: cfg.KDHyper):
    """构造 on_train_start 回调：在训练循环开始前把 criterion 换成 KDPoseLoss。

    为什么挂在这里而不是子类化 Trainer：
      ultralytics 的 criterion 是**惰性创建**的（`BaseModel.loss` 里
      `if getattr(self, "criterion", None) is None: self.criterion = self.init_criterion()`），
      而且 `_setup_train` 不会主动覆盖已有 criterion。
      所以只要在第一次前向之前把它设置好，ultralytics 就会用我们的实现，
      既不用改它的训练循环，也不用担心版本升级把子类搞坏。
      （`on_train_start` 在 `_setup_train` 之后、训练循环之前触发，时机正好。）
    """
    from ultralytics.utils.torch_utils import unwrap_model

    from kd_losses import KDPoseLoss, build_teacher

    def inject(trainer) -> None:
        model = unwrap_model(trainer.model)
        device = next(model.parameters()).device
        teacher = build_teacher(str(teacher_weights), device)
        model.criterion = KDPoseLoss(model, teacher, hyper)
        print(f"[kd] 已注入 KDPoseLoss（teacher={Path(teacher_weights).name}，"
              f"{hyper.describe()}）")

    return inject


def read_final_metrics(run_dir: Path) -> Dict:
    """从 ultralytics 的 results.csv 读最后一行指标（训练结束后调用）。"""
    import csv

    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        return {}
    with results_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    last = {key.strip(): value for key, value in rows[-1].items()}
    return last


# ===========================================================================
# 主流程
# ===========================================================================
def main() -> int:
    args = parse_args()

    if args.list:
        for experiment in cfg.list_experiments():
            for line in cfg.describe_experiment(experiment):
                print(line)
            print("-" * 72)
        return 0

    if not args.experiment:
        raise SystemExit("请用 --experiment 指定实验名（--list 查看可用实验）")

    experiment = cfg.get_experiment(args.experiment)
    if args.smoke:
        experiment = cfg.KDExperiment(**{**experiment.__dict__, "epochs": 1, "imgsz": 320, "batch": 4})
    if args.epochs:
        experiment = cfg.KDExperiment(**{**experiment.__dict__, "epochs": args.epochs})
    if args.imgsz:
        experiment = cfg.KDExperiment(**{**experiment.__dict__, "imgsz": args.imgsz})
    if args.batch:
        experiment = cfg.KDExperiment(**{**experiment.__dict__, "batch": args.batch})
    if args.lr0:
        experiment = cfg.KDExperiment(**{**experiment.__dict__, "lr0": args.lr0})

    run_name = args.name or experiment.name
    teacher_weights = Path(args.teacher)
    data_yaml = Path(args.data) if args.data else cfg.pseudo_data_yaml()

    print("=" * 72)
    for line in cfg.describe_experiment(experiment):
        print(line)
    print(f"  teacher：{teacher_weights}")
    print(f"  数据集：{data_yaml}")
    print("=" * 72)

    if not teacher_weights.is_file():
        raise SystemExit(f"teacher 权重不存在：{teacher_weights}")
    if not data_yaml.is_file():
        raise SystemExit(f"数据集不存在：{data_yaml}\n先运行：python change/kd/kd_dataset.py")

    # ---------------- 建 student ----------------
    student = build_student(experiment)
    print(f"student 激活统计：{activation_counts(student.model)}")

    transfer_stats: Optional[Dict] = None
    if experiment.init == "transfer":
        transfer_stats = transfer_into_student(student, teacher_weights)
        print(f"迁移初始化：{transfer_stats}")
    else:
        print("初始化：随机（不迁移 teacher 权重）——这正是要看'蒸馏自己能不能学会'")

    started = time.time()

    if experiment.mode == "official":
        # ultralytics 内置蒸馏：只有 neck 特征蒸馏（不碰关键点分支），作为对照组。
        # amp=False 有两个原因：离线时它不会去下载 yolo26n.pt 做 AMP 检查（那会白等 ~90s），
        # 而且半精度下 teacher/student 的 dtype 不一致会让蒸馏项出错。
        student.train(
            data=str(data_yaml), epochs=experiment.epochs, imgsz=experiment.imgsz,
            batch=experiment.batch, lr0=experiment.lr0, optimizer="AdamW",
            device=args.device, workers=args.workers, amp=False, plots=False, val=True,
            project=str(cfg.RUNS_DIR), name=run_name, exist_ok=args.exist_ok,
            seed=0, deterministic=True, save_period=-1,
            distill_model=str(teacher_weights), dis=experiment.dis,
        )
    else:
        student.add_callback("on_train_start", make_injector(teacher_weights, experiment.hyper))
        student.train(
            data=str(data_yaml), epochs=experiment.epochs, imgsz=experiment.imgsz,
            batch=experiment.batch, lr0=experiment.lr0, optimizer="AdamW",
            device=args.device, workers=args.workers, amp=False, plots=False, val=True,
            project=str(cfg.RUNS_DIR), name=run_name, exist_ok=args.exist_ok,
            seed=0, deterministic=True, save_period=-1,
        )

    run_dir = cfg.RUNS_DIR / run_name
    best = run_dir / "weights" / "best.pt"
    elapsed = round(time.time() - started, 1)

    # ---------------- 训练后校验 ----------------
    checks: Dict[str, object] = {"best_exists": best.is_file()}
    if best.is_file():
        from ultralytics import YOLO

        trained = YOLO(str(best))
        # 训练过程中 ultralytics 有可能按 yaml 重建模型，这里回读一次确认结构与激活没被改掉
        checks["activation"] = activation_counts(trained.model)
        checks["kpt_shape"] = list(getattr(trained.model, "kpt_shape", []) or [])
        checks["activation_ok"] = (
            checks["activation"].get("ReLU", 0) > 0 if experiment.activation == "relu"
            else checks["activation"].get("SiLU", 0) > 0
        )

    # ---------------- 导出 ----------------
    exported: Optional[str] = None
    if args.export == "onnx" and best.is_file():
        from ultralytics import YOLO

        model = YOLO(str(best))
        kpt_shape = (model.model.yaml or {}).get("kpt_shape")
        if kpt_shape:
            model.model.kpt_shape = list(kpt_shape)
        kwargs = dict(format="onnx", imgsz=experiment.imgsz, opset=args.export_opset,
                      simplify=True, dynamic=False, batch=1)
        try:
            path = model.export(dynamo=False, **kwargs)
        except (TypeError, SyntaxError):     # ultralytics 8.4.x 没有 dynamo 参数
            path = model.export(**kwargs)
        target = cfg.MODELS_DIR / f"{run_name}.onnx"
        shutil.move(str(path), str(target))
        exported = str(target)
        print(f"ONNX 已导出：{target}")
        print("  部署到 ai-service 需要改 .env 三行：")
        print(f"    YOLO_WEIGHTS=models/{run_name}.onnx")
        print(f"    ONNX_KPT_SHAPE={cfg.KPT_SHAPE[0]},{cfg.KPT_SHAPE[1]}")
        print("    ONNX_PROVIDERS=CPUExecutionProvider")

    # ---------------- 记录 ----------------
    meta = {
        "experiment": experiment.name,
        "run_name": run_name,
        "mode": experiment.mode,
        "activation": experiment.activation,
        "init": experiment.init,
        "hyper": experiment.hyper.to_dict(),
        "epochs": experiment.epochs,
        "imgsz": experiment.imgsz,
        "batch": experiment.batch,
        "lr0": experiment.lr0,
        "amp": experiment.amp,
        "teacher": str(teacher_weights),
        "data": str(data_yaml),
        "transfer": transfer_stats,
        "checks": checks,
        "exported": exported,
        "run_dir": str(run_dir),
        "elapsed_sec": elapsed,
        "final_metrics": read_final_metrics(run_dir),
        "note": experiment.note,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "kd_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"训练完成，用时 {elapsed}s")
    print(f"  产物：{best}")
    print(f"  校验：{checks}")
    print(f"  记录：{run_dir / 'kd_meta.json'}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
