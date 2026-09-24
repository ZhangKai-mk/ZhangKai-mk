#!/usr/bin/env python
"""冒烟测试：ultralytics **官方**蒸馏框架（`distill_model=`）能否用于本项目的 17点→7点。

============================================================================
为什么要跑这个
============================================================================
ultralytics 8.4.147 内置了知识蒸馏（`nn/distill_model.py` + `args.distill_model` + `args.dis`），
入口就是训练时多传一个参数：

    model.train(data=..., distill_model="models/yolov8n-pose.pt")

它的实现是：在 teacher / student 的 neck 层（v8 是 15/18/21）注册 forward hook 抓特征，
再用 **分数加权的 L2**（`loss_sl2`）让 student 的特征去逼近 teacher 的特征；
通道不一致时插 `projector`（Conv1x1+ReLU+Conv1x1）对齐。

关键问题：它**完全不碰关键点分支**（只对齐 neck 特征 + 用 head 的 scores 做权重）。
所以本项目的核心需求（把 teacher 的 17 点知识搬到 student 的 7 点）它并不覆盖。

但这不影响它成为一个**有价值的对照组**：
    G-A：官方特征蒸馏（零自写代码，只多一个参数）
    G-B：自实现的三路响应蒸馏（box / cls / kpt 切片对齐）
    G-C：两者叠加
三条一起跑，"官方框架够不够、为什么我们要自己实现关键点蒸馏"就有实测答案了。

本脚本只回答一件事：**这条路能不能跑通**（不报错、日志里出现 dis_loss）。
能跑通 -> 可以进实验矩阵；跑不通 -> 立刻放弃，别浪费时间。

用法：
    cd ai-service
    python change/kd/smoke_official_distill.py                # 1 epoch，imgsz 320，很快
    python change/kd/smoke_official_distill.py --epochs 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent

STUDENT_YAML = CHANGE_DIR / "yolov8n-pose7-relu.yaml"
TEACHER_PT = AI_SERVICE_DIR / "models" / "yolov8n-pose.pt"
DATA_YAML = CHANGE_DIR / "data" / "annotations" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="官方蒸馏（distill_model=）冒烟测试",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320, help="冒烟用小尺寸，跑得快")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dis", type=float, default=6.0, help="官方蒸馏权重（默认 6.0）")
    parser.add_argument("--student", default=str(STUDENT_YAML), help="student 结构/权重")
    parser.add_argument("--teacher", default=str(TEACHER_PT))
    parser.add_argument("--data", default=str(DATA_YAML))
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    import torch.nn as nn

    from ultralytics import YOLO

    print("=" * 72)
    print("官方蒸馏冒烟测试")
    print(f"  student: {args.student}")
    print(f"  teacher: {args.teacher}")
    print(f"  data   : {args.data}")

    student = YOLO(args.student)
    # 从 yaml 建出来的 pose 模型不会自带 kpt_shape 属性，而后处理要读它
    kpt_shape = (student.model.yaml or {}).get("kpt_shape")
    if kpt_shape:
        student.model.kpt_shape = list(kpt_shape)

    input_channels = student.model.model[0].conv.in_channels
    activations = {
        "ReLU": sum(1 for _n, m in student.model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.ReLU)),
        "SiLU": sum(1 for _n, m in student.model.named_modules(remove_duplicate=False)
                    if isinstance(m, nn.SiLU)),
    }
    print(f"  student 输入通道 {input_channels}，kpt_shape {kpt_shape}，激活 {activations}")
    print("=" * 72)

    try:
        student.train(
            data=args.data,
            distill_model=args.teacher,
            dis=args.dis,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=0,
            project=str(KD_DIR / "reports" / "smoke"),
            name="official_distill",
            exist_ok=True,
            plots=False,
            val=False,
            verbose=True,
        )
    except Exception as error:
        print("\n" + "!" * 72)
        print(f"❌ 官方蒸馏跑不通：{type(error).__name__}: {error}")
        print("!" * 72)
        import traceback

        traceback.print_exc()
        return 1

    print("\n" + "=" * 72)
    print("✅ 官方蒸馏跑通了。请在日志里确认是否出现 dis_loss（蒸馏项）。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
