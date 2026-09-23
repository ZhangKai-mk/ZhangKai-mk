#!/usr/bin/env python
"""用前端「视频监控」页面鼠标标注的数据集训练 YOLO 检测模型。

完整链路：
    前端视频页「开始标注」→ 冻结帧上拖框 → 保存（入 MySQL）
    → 「标注数据集」页导出 YOLO 目录 → 本脚本训练 → 得到 .pt / .onnx

为什么单独写一个脚本，而不是改 train_yolo_relu.py：
    train_yolo_relu.py 训的是 姿态(pose) 模型、用 COCO-pose 数据集、还把 SiLU 换成 ReLU，
    是"改模型结构"的实验。本脚本训的是 目标检测(detect) 模型、用自己的标注数据，
    两者目标不同，混在一个文件里会让两边都难维护。

⚠️ 重要认知：本脚本产出的是**检测模型**（只输出框，没有关键点）。
   而 ai-service 现有的睡岗判定（detector.py）依赖 17 个人体关键点，
   必须用 pose 模型。所以本脚本训练出的模型不能直接替换 YOLO_WEIGHTS 去跑睡岗告警，
   它的用途是：给"人员检测/目标检测"环节提供贴合自己场景的模型
   （例如换成特定机位、加了安全帽/手机等新类别）。

用法：
    cd ai-service/change

    # 1) 先只看数据集，不训练（强烈建议先跑这个）
    python train_from_annotations.py --list

    # 2) 正式训练
    python train_from_annotations.py --epochs 100

    # 3) 训练完顺便导出 ONNX，方便部署机免装 PyTorch
    python train_from_annotations.py --epochs 100 --export onnx
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# ---------------- 路径与环境保护（必须在 import ultralytics 之前） ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
AI_SERVICE_DIR = PROJECT_ROOT / "ai-service"

DEFAULT_DATA = AI_SERVICE_DIR / "change" / "data" / "annotations" / "data.yaml"
# 默认从 COCO 预训练权重起步：它本来就认得 person，
# 用自己的几百张图做微调，收敛比从头训练快得多（几轮就能有明显提升）。
DEFAULT_WEIGHTS = AI_SERVICE_DIR / "change" / "yolov8n_relu.pt"

# ultralytics 默认会自动补装/升级依赖，实测它会用 CPU-only 的 onnxruntime
# 覆盖掉 GPU 版 onnxruntime-gpu，导致推理静默退回 CPU。必须关掉。
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用前端标注的数据集训练 YOLO 检测模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="导出得到的 data.yaml 路径")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="初始权重（建议 COCO 预训练）")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="显存不够就调小（8 / 4），或填 -1 让 ultralytics 自动估算",
    )
    parser.add_argument("--device", default="", help="留空=自动；也可写 0 或 cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=50, help="多少轮没提升就早停")
    parser.add_argument("--project", default=str(AI_SERVICE_DIR / "runs" / "detect"))
    parser.add_argument("--name", default="annotations_exp01")
    parser.add_argument("--exist-ok", action="store_true", help="允许复用同名实验目录")
    parser.add_argument(
        "--export",
        choices=["none", "onnx"],
        default="none",
        help="训练结束后导出模型格式到 ai-service/models/",
    )
    parser.add_argument(
        "--relu",
        action="store_true",
        help="把全部 SiLU 换成 ReLU（与 train_yolo_relu.py 的实验保持一致）",
    )
    parser.add_argument("--list", action="store_true", help="只检查数据集并打印摘要，不训练")
    return parser.parse_args()


def load_dataset_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError:  # pragma: no cover - ultralytics 自带 PyYAML，正常不会走到
        print("缺少 PyYAML，请先 pip install pyyaml", file=sys.stderr)
        raise SystemExit(2)

    if not path.exists():
        print(f"找不到数据集描述文件：{path}", file=sys.stderr)
        print(
            "请先到前端「标注数据集」页面点「导出数据集」，"
            "或确认 --data 指向的文件名是否正确。",
            file=sys.stderr,
        )
        raise SystemExit(2)

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_split(data_yaml: Path, config: dict, key: str) -> Path | None:
    """把 data.yaml 里的相对路径解析成绝对路径。

    ultralytics 允许 train/val 写相对路径，相对的是 yaml 里的 path 字段
    （没写 path 时才是相对 yaml 所在目录）。这里按同样的规则解析，
    避免"训练脚本说图片目录不存在，ultralytics 却能跑"这种自相矛盾。
    """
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


def summarize_dataset(data_yaml: Path, config: dict) -> dict:
    """统计每个划分的图片数 / 标签数 / 框数，并检查图文是否配对。

    为什么要自己数一遍：
        ultralytics 对"图片没有对应标签文件"是静默按背景处理的，不报错。
        如果导出中途出错导致标签缺失，训练不会失败，只会效果莫名变差。
        提前配对检查能在训练前就把这类问题暴露出来。
    """
    names = config.get("names") or {}
    if isinstance(names, list):
        names = {index: name for index, name in enumerate(names)}

    report = {"classes": names, "splits": {}}
    for split in ("train", "val"):
        images_dir = resolve_split(data_yaml, config, split)
        if images_dir is None or not images_dir.exists():
            report["splits"][split] = {"missing": True, "path": str(images_dir)}
            continue

        # 标签目录与图片目录同级同名，只把最后一段 images 换成 labels
        parts = list(images_dir.parts)
        if "images" in parts:
            index = len(parts) - 1 - parts[::-1].index("images")
            parts[index] = "labels"
            labels_dir = Path(*parts)
        else:
            labels_dir = images_dir

        images = sorted(
            p
            for p in images_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        paired = 0
        missing_labels = []
        boxes = 0
        empty_labels = 0
        per_class: dict[int, int] = {}
        # 统计每行的字段数。检测数据集必须是 5 列
        # （cls cx cy w h）；姿态数据集是 5 + 3K 列。
        # 不做这个校验的后果实测过：姿态数据集（26 列）喂给检测脚本时，
        # ultralytics 会把**每一张图**都判成 "corrupt image/label"，
        # 报 cannot reshape array of size 25 into shape (2)，
        # 最后训练集 0 张有效图 → 退出码 1。报错信息完全看不出是格式错配。
        field_counts: dict[int, int] = {}
        bad_lines: list[str] = []
        for image in images:
            label_path = labels_dir / f"{image.stem}.txt"
            if not label_path.exists():
                missing_labels.append(image.name)
                continue
            paired += 1
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                # 空标签 = 负样本（画面里确实没有目标），是有意保留的，不算异常
                empty_labels += 1
                continue
            for line in lines:
                count = len(line.split())
                field_counts[count] = field_counts.get(count, 0) + 1
                if count != 5 and len(bad_lines) < 5:
                    bad_lines.append(f"{label_path.name}:{count} 列")
            boxes += len(lines)
            for line in lines:
                try:
                    class_id = int(line.split()[0])
                except (ValueError, IndexError):
                    continue
                per_class[class_id] = per_class.get(class_id, 0) + 1

        report["splits"][split] = {
            "missing": False,
            "path": str(images_dir),
            "images": len(images),
            "paired": paired,
            "missing_labels": missing_labels,
            "boxes": boxes,
            "empty_labels": empty_labels,
            "per_class": per_class,
            "field_counts": field_counts,
            "bad_lines": bad_lines,
        }
    return report


def print_report(data_yaml: Path, report: dict) -> bool:
    classes = report["classes"]
    print("=" * 64)
    print(f"数据集：{data_yaml}")
    print(f"类别（{len(classes)}）：" + "，".join(f"{i}={n}" for i, n in classes.items()))
    print("-" * 64)

    ok = True
    for split, info in report["splits"].items():
        if info.get("missing"):
            print(f"[{split}] 目录不存在：{info['path']}")
            ok = False
            continue
        detail = "，".join(
            f"{classes.get(cid, cid)}={count}" for cid, count in sorted(info["per_class"].items())
        )
        print(
            f"[{split}] 图片 {info['images']} 张（有标签 {info['paired']} 张）"
            f"，框 {info['boxes']} 个，负样本 {info['empty_labels']} 张"
        )
        print(f"        目录 {info['path']}")
        if detail:
            print(f"        各类别框数：{detail}")
        counts = info.get("field_counts") or {}
        if counts and any(count != 5 for count in counts):
            shape = "，".join(f"{count} 列出现 {times} 次" for count, times in sorted(counts.items()))
            print(f"        ✗ 标签列数不对：{shape}（检测数据集必须每行 5 列）")
            print(f"          例如：{'；'.join(info.get('bad_lines') or [])}")
            pose_columns = [count for count in counts if count > 5 and (count - 5) % 3 == 0]
            if pose_columns:
                count = pose_columns[0]
                keypoints = (count - 5) // 3
                print(
                    f"          这看起来是**姿态数据集**（每行 {count} 列 = 5 + {keypoints}×3 个关键点）。"
                    f"两种正确做法："
                )
                print("            1) 用姿态训练脚本：python train_pose_annotations.py --list")
                print("            2) 或在前端「标注数据集」页把任务类型改成「检测（只用框）」重新导出")
            ok = False
        if info["missing_labels"]:
            # 只提示前 5 个，避免刷屏
            sample = "，".join(info["missing_labels"][:5])
            print(
                f"        ⚠️ {len(info['missing_labels'])} 张图片没有标签文件：{sample}"
                "（ultralytics 会把这些当背景，通常是导出不完整）"
            )
            ok = False

    train_images = report["splits"].get("train", {}).get("images", 0)
    if train_images == 0:
        print("\n❌ 训练集里一张图都没有，无法训练。请先在前端标注并导出数据集。")
        ok = False
    elif train_images < 50:
        print(
            f"\n⚠️ 训练集只有 {train_images} 张，样本量偏少。"
            "可以先跑通流程看效果，但要有心理预期：模型容易过拟合。"
            "建议每类至少 100~200 张、并覆盖不同机位/光照/时段。"
        )
    if not report["splits"].get("val", {}).get("images"):
        print("⚠️ 验证集为空，导出时会自动把 val 指向训练集，此时 mAP 不具参考价值。")
    print("=" * 64)
    return ok


def main() -> int:
    args = parse_args()
    data_yaml = Path(args.data).expanduser().resolve()
    config = load_dataset_yaml(data_yaml)
    report = summarize_dataset(data_yaml, config)
    ok = print_report(data_yaml, report)

    if args.list:
        return 0 if ok else 1
    if not ok:
        print("\n数据集检查未通过，已中止训练（先用 --list 排查，或重新导出数据集）。")
        return 1

    # --relu 必须在 import YOLO 之前打补丁，否则模型已经按 SiLU 构建好了，
    # 改 default_act 不会影响已实例化的层。
    if args.relu:
        import torch.nn as nn

        from ultralytics.nn.modules import Conv

        Conv.default_act = nn.ReLU(inplace=True)
        print("已启用 ReLU 替换（全部 Conv 的默认激活改为 ReLU）")

    from ultralytics import YOLO

    weights = Path(args.weights).expanduser()
    if not weights.exists():
        print(f"⚠️ 初始权重不存在：{weights}，将改为从 yaml 结构随机初始化（效果会差很多）")
        weights = "yolov8n.yaml"

    print(f"初始权重：{weights}")
    model = YOLO(str(weights))

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
    )

    # 训练指标直接取 results 里的 det 指标，避免再跑一次 val 浪费时间
    metrics = getattr(results, "results_dict", {}) or {}
    print("\n" + "=" * 64)
    print("训练完成")
    print(f"权重目录：{Path(args.project) / args.name / 'weights'}")
    for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
        if key in metrics:
            print(f"  {key} = {metrics[key]:.4f}")

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if not best.exists():
        print(f"⚠️ 没找到 best.pt（{best}），请检查训练日志。")
        return 1

    if args.export == "onnx":
        print("\n正在导出 ONNX…")
        exported = model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True)
        target_dir = AI_SERVICE_DIR / "models"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{args.name}.onnx"
        shutil.move(str(exported), str(target))
        print(f"ONNX 已导出：{target}")
        print(
            "注意：ai-service 的 onnx_backend.py 是按 pose 模型（输出 56 = 4+1+17×3）解析的，\n"
            "      本脚本产出的是检测模型（输出通道数不同），不能直接喂给它跑睡岗判定。"
        )

    print(
        "\n提醒：本模型是目标检测模型（只有框）。睡岗判定需要关键点，"
        "必须使用 pose 模型，二者不能互换。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
