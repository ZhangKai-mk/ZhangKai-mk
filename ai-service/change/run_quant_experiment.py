#!/usr/bin/env python
"""量化模型测试台 —— 统一入口：一次测出「体积 / 速度 / 精度 / 参数量 / 算力」。

============================================================================
它回答的问题（用户口径）
============================================================================
    体积的改变 —— size_mb（以及相对基线的 %）
    速度的提升 —— 纯网络耗时 P50/P95（含口径标注；引擎另用 trtexec 测）
    精度的降低 —— OKS@0.5 / 关键点归一化误差 / 姿态与睡岗判定的**一致率**
    参数量的减少 —— 参数个数（量化前后相同）+ **等效位宽**（32→16→8 bit）
    算力的消耗 —— GFLOPs（ONNX 图乘加，量化前后相同）

============================================================================
怎么用（三步）
============================================================================
    cd ai-service/change

    # 0) 看有哪些待测目标（注册表 + 自动发现）
    python run_quant_experiment.py --list

    # 1) 测一批（新量化出来的文件丢进 models/change/ 就会被自动发现）
    python run_quant_experiment.py --all --limit 20
    python run_quant_experiment.py --target pose_fp32 --target pose_fp16_onnx --target pose_int8_onnx

    # 2) 只看已有结果 / 生成 Markdown 报告
    python run_quant_experiment.py --report
    python run_quant_experiment.py --report --markdown experiments/quant_report.md

结果追加到 `experiments/quant_results.csv`（与结构变体测试台的 results.csv 分开，互不影响）。

============================================================================
三条必须先知道的口径（否则数字会被误读）
============================================================================
1. **不同设备/不同口径的耗时不可横比。**
   ONNX-CPU 40ms 与 TensorRT-GPU 0.5ms 的差别是「设备+运行时」的差别，不是量化的功劳。
   要比就得同口径比：fp32 ONNX ↔ fp16 ONNX ↔ INT8 ONNX（都在 CPU/ORT 上）；
   fp32 引擎 ↔ fp16 引擎（都在 GPU/trtexec 上）。
2. **参数量与 FLOPs 不会因量化而减少。** 变的是每个参数的 bit 数（等效位宽）。
3. **精度必须对同一批冻结图片比**，且用 IoU 配对；本工具默认还会自检
   「本工具的解码 == 项目 onnx_backend 的解码」，确保结论可追溯到线上行为。

============================================================================
加一个新的量化产物（这就是"可扩展"的含义）
============================================================================
    A. 丢文件：把量化好的 .onnx / .engine 放进 `ai-service/models/change/`，
       本脚本会自动发现，精度从文件名推断（fp16 / int8 / fp32）。
    B. 写清楚：在 `quant_targets.py` 的 TARGETS 里加一行，可以写明说明、
       指定对照基线、指定来源 ONNX。
两条路都不需要改本文件的任何代码。

想生成新的量化产物（fp16 / INT8 静态 / INT8 动态 / TensorRT 引擎）：
    python quant_export.py --list-modes
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ultralytics 会自动补装/升级依赖，实测会把 GPU 版 onnxruntime 换成 CPU 版
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

CHANGE_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent
sys.path.insert(0, str(CHANGE_DIR))
sys.path.insert(0, str(AI_SERVICE_DIR))

EXPERIMENTS_DIR = CHANGE_DIR / "experiments"
RESULTS_CSV = EXPERIMENTS_DIR / "quant_results.csv"



# ===========================================================================
# CSV 字段（覆盖五项指标，前四项与既有 results.csv 风格保持一致）
# ===========================================================================
CSV_FIELDS = [
    "time", "target", "kind", "precision", "path", "baseline",
    # ① 体积
    "size_mb", "size_vs_base_pct",
    # ④ 参数量
    "params_m", "weight_mb", "bits_per_param",
    # ⑤ 算力
    "gflops", "gflops_macs", "gflops_source", "gflops_note", "gflops_unknown_nodes",
    # ② 速度
    "lat_backend", "lat_device", "lat_p50_ms", "lat_p95_ms", "lat_mean_ms", "lat_max_ms",
    "lat_cores_5x4fps", "lat_load_ms", "lat_providers", "lat_input_dtype", "lat_rounds",
    "lat_note", "lat_p50_vs_base_pct", "lat_p95_vs_base_pct", "speed_note",
    # ③ 精度
    "acc_frames", "det_reference", "det_candidate", "det_match_rate", "det_count_ratio",
    "iou_mean", "oks_mean", "oks50", "kpt_l2_norm",
    "posture_pairs", "posture_agree", "sleep_pairs", "sleep_agree",
    # 兼容性与结构
    "pipeline_ok", "pipeline_note", "io_dtype_in", "io_dtype_out", "channels", "kpt_channels",
    "quantize_nodes", "op_summary", "size_note",
    # 复现条件
    "threads", "imgsz", "conf", "iou", "images_dir", "image_start", "limit", "note", "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="量化模型测试台：体积 / 速度 / 精度 / 参数量 / 算力",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target", action="append", default=[],
                        help="要测的目标名（可重复；见 --list）")
    parser.add_argument("--all", action="store_true", help="测注册表里所有目标（含引擎与 .pt）")
    parser.add_argument("--baseline", default="", help="对照基线名（默认取注册表里的 pose_fp32）")
    parser.add_argument("--list", action="store_true", help="列出所有待测目标")
    parser.add_argument("--report", action="store_true", help="只打印已有结果（不测）")
    parser.add_argument("--markdown", default="", help="把结果写成 Markdown（默认 experiments/quant_report.md）")
    parser.add_argument("--scan-dir", action="append", default=[],
                        help="自动发现量化产物的额外目录（可重复）")
    # ---- 测量条件（所有目标必须完全一致，否则数字没有可比性）----
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4, help="ONNX CPU 线程数（部署口径）")
    parser.add_argument("--rounds", type=int, default=30, help="测速采样次数")
    parser.add_argument("--providers", default="CPUExecutionProvider",
                        help="onnxruntime 执行提供者，逗号分隔")
    parser.add_argument("--images-dir", default="", help="精度评测图片目录（默认 output3，485 张）")
    parser.add_argument("--limit", type=int, default=20, help="精度评测用多少张图")
    parser.add_argument("--image-start", type=int, default=0,
                        help="从第几张开始取（用来避开校准集；校准用的是 output3 的前 100 帧）")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--no-speed", action="store_true", help="跳过测速")
    parser.add_argument("--no-accuracy", action="store_true", help="跳过精度评测")
    parser.add_argument("--no-pipeline-check", action="store_true",
                        help="跳过「能否被项目后端直接加载」的检查")
    parser.add_argument("--verify-decoder", dest="verify_decoder", action="store_true", default=True,
                        help="评测前先自检本工具解码与项目后端一致（默认开）")
    parser.add_argument("--no-verify-decoder", dest="verify_decoder", action="store_false")
    return parser.parse_args()


# ===========================================================================
# 目标列表
# ===========================================================================
def resolve_targets(args) -> Dict[str, object]:
    from quant_targets import DEFAULT_BASELINE, all_targets, get_target

    scan_dirs = [Path(item) for item in args.scan_dir] if args.scan_dir else None
    if args.target:
        return {name: get_target(name, scan_dirs) for name in args.target}
    if args.all:
        return all_targets(scan_dirs)
    # 默认：测所有能落地的 ONNX（引擎与 .pt 需要显式指定，避免意外花掉大量时间）
    default = {name: target for name, target in all_targets(scan_dirs).items()
               if target.kind == "onnx" and target.exists()}
    if not default:
        raise SystemExit(f"没有可测的 ONNX 目标。用 --list 看看，或 --all。默认基线：{DEFAULT_BASELINE}")
    return default


def print_targets(args) -> None:
    from quant_targets import DEFAULT_BASELINE, all_targets, describe_target, QUANT_ARTIFACT_DIR

    scan_dirs = [Path(item) for item in args.scan_dir] if args.scan_dir else None
    targets = all_targets(scan_dirs)
    print(f"量化产物目录（自动发现）：{QUANT_ARTIFACT_DIR}")
    print(f"默认基线：{DEFAULT_BASELINE}")
    print("=" * 72)
    for name, target in targets.items():
        tag = "（自动发现）" if target.discovered else ""
        print(f"{name}{tag}")
        for line in describe_target(target):
            print(line)
        print("-" * 72)
    print("想加新的量化产物：把文件丢进上面的目录，或在 quant_targets.py 的 TARGETS 里加一行。")
    print("想生成新的量化产物：python quant_export.py --list-modes")


# ===========================================================================
# 管线兼容性：这个量化文件能不能被项目 onnx_backend 直接用？
# ===========================================================================
def check_pipeline(target, args) -> Dict:
    """用项目自己的 create_detector 试加载并跑一帧。

    为什么必须单独检查：模型"能被 onnxruntime 加载"不等于"能被项目用"。
    实测 fp16 ONNX（I/O 是 float16）在项目后端会报
    `Unexpected input data type` —— 因为 onnx_backend 固定喂 float32。
    这种问题越早发现越好，否则会在部署时以"服务起不来"的形式出现。
    """
    if target.kind != "onnx":
        return {"pipeline_ok": "", "pipeline_note": "非 ONNX（跳过项目后端检查）"}
    import cv2
    import numpy as np

    try:
        from detector import create_detector

        detector = create_detector(
            weights=str(target.resolve()),
            backend="onnx",
            num_threads=args.threads,
            imgsz=args.imgsz,
            kpt_shape=target.kpt_shape,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        info = detector.describe()
        note = (
            f"可直接加载（providers={','.join(info.get('active_providers') or [])}，"
            f"首帧返回 {len(detections)} 个结果）"
        )
        print(f"  项目后端兼容性：✅ {note}")
        return {"pipeline_ok": True, "pipeline_note": note}
    except Exception as error:  # noqa: BLE001
        note = f"{type(error).__name__}: {str(error)[:200]}"
        print(f"  项目后端兼容性：❌ 不能直接用 —— {note}")
        return {"pipeline_ok": False, "pipeline_note": note}


# ===========================================================================
# 单个目标的完整测量
# ===========================================================================
def measure_target(target, baseline_target, args, verify_done: set) -> Dict:
    from quant_accuracy import (build_runner, evaluate, list_images, report_accuracy,
                                verify_decoder_against_project)
    from quant_metrics import collect_static_metrics, format_static_report
    from quant_speed import measure_speed
    from quant_targets import DEFAULT_IMAGES_DIR

    path = target.resolve()
    row: Dict = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": target.name,
        "kind": target.kind,
        "precision": target.precision,
        "path": str(path),
        "baseline": baseline_target.name if baseline_target else "",
        "threads": args.threads,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "limit": args.limit,
        "image_start": args.image_start,
        "note": target.note,
    }

    # ---- ①②④⑤ 静态度量：体积 / 参数量 / 算力 ----
    print(f"\n{'=' * 72}\n[{target.name}] {target.kind}/{target.precision}")
    static = collect_static_metrics(target, imgsz=args.imgsz)
    row.update({key: value for key, value in static.items() if key in CSV_FIELDS})
    for line in format_static_report(target.name, static):
        print(line)
    if static.get("error"):
        row["error"] = static["error"]
        return row

    # ---- 能否被项目后端直接加载 ----
    if not args.no_pipeline_check:
        row.update(check_pipeline(target, args))

    # ---- 速度 ----
    if not args.no_speed:
        print("  速度：")
        speed = measure_speed(target, imgsz=args.imgsz, rounds=args.rounds,
                              threads=args.threads,
                              providers=[item.strip() for item in args.providers.split(",") if item.strip()],
                              verbose=True)
        row.update({key: value for key, value in speed.items() if key in CSV_FIELDS})
        if speed.get("error"):
            row["speed_note"] = speed["error"]

    # ---- 精度（基线自己不用比）----
    if not args.no_accuracy and baseline_target is not None and target.name != baseline_target.name:
        images_dir = Path(args.images_dir) if args.images_dir else DEFAULT_IMAGES_DIR
        images = list_images(images_dir, limit=args.limit, start=args.image_start)
        if not images:
            print(f"  ⚠️ {images_dir} 里没有图片，跳过精度评测")
            row["acc_frames"] = 0
        else:
            print(f"  精度（vs {baseline_target.name}，{len(images)} 张：{images_dir}）：")
            row["images_dir"] = str(images_dir)
            providers = [item.strip() for item in args.providers.split(",") if item.strip()]
            reasons: List[str] = []
            try:
                reference_runner = build_runner(baseline_target, imgsz=args.imgsz,
                                                threads=args.threads, conf=args.conf,
                                                iou=args.iou, providers=providers)
            except Exception as error:  # noqa: BLE001
                print(f"  ⚠️ 基线跑不起来：{error}")
                row["error"] = f"基线不可用: {error}"
                return row
            try:
                candidate_runner = build_runner(target, imgsz=args.imgsz, threads=args.threads,
                                               conf=args.conf, iou=args.iou, providers=providers)
            except Exception as error:  # noqa: BLE001
                print(f"  ⚠️ 被测模型跑不起来：{error}")
                row["error"] = f"被测模型不可用: {error}"
                return row

            if (args.verify_decoder
                    and target.kind == "onnx"
                    and baseline_target.kind == "onnx"
                    and baseline_target.name not in verify_done):
                print("  （自检）本工具解码 vs 项目 onnx_backend：")
                try:
                    record = verify_decoder_against_project(
                        baseline_target.resolve(), images[:3], imgsz=args.imgsz,
                        threads=args.threads, conf=args.conf, iou=args.iou,
                        kpt_count=baseline_target.kpt_count() or 17,
                    )
                    verify_done.add(baseline_target.name)
                    if not record.get("consistent"):
                        reasons.append("⚠️ 解码自检未通过，精度结论仅供参考")
                except Exception as error:  # noqa: BLE001
                    print(f"    ⚠️ 自检跳过（{type(error).__name__}: {error}）")

            accuracy = evaluate(reference_runner, candidate_runner, images).to_dict()
            row.update({key: value for key, value in accuracy.items() if key in CSV_FIELDS})
            for line in report_accuracy(target.name, accuracy):
                print(line)
            if reasons:
                row["accuracy_note"] = " ".join(reasons)

    return row


# ===========================================================================
# 汇总：相对基线的变化
# ===========================================================================
def add_deltas(rows: List[Dict]) -> None:
    """给每一行算「相对基线」的变化百分比（体积 / 速度 / 精度）。"""
    by_name = {row.get("target"): row for row in rows}
    for row in rows:
        baseline = by_name.get(row.get("baseline"))
        if not baseline:
            row.setdefault("size_vs_base_pct", "")
            continue
        row["size_vs_base_pct"] = delta_pct(row.get("size_mb"), baseline.get("size_mb"))
        # 只有同口径的耗时才给百分比：口径不同就留空，避免得出"提速 70 倍"这种错结论
        if row.get("lat_backend") == baseline.get("lat_backend"):
            row["lat_p50_vs_base_pct"] = delta_pct(row.get("lat_p50_ms"), baseline.get("lat_p50_ms"))
            row["lat_p95_vs_base_pct"] = delta_pct(row.get("lat_p95_ms"), baseline.get("lat_p95_ms"))
        else:
            row["speed_note"] = (row.get("speed_note") or "") + \
                f" 口径不同（{row.get('lat_backend')} vs {baseline.get('lat_backend')}），不给提速百分比"


def delta_pct(value, base) -> str:
    try:
        value, base = float(value), float(base)
    except (TypeError, ValueError):
        return ""
    if not base:
        return ""
    return f"{(value - base) / base * 100:+.1f}%"


# ===========================================================================
# 报告
# ===========================================================================
HEADLINE_COLUMNS = [
    ("target", "目标"),
    ("precision", "精度"),
    ("size_mb", "体积MB"),
    ("size_vs_base_pct", "体积Δ"),
    ("params_m", "参数M"),
    ("bits_per_param", "位宽"),
    ("gflops", "GFLOPs"),
    ("lat_backend", "耗时口径"),
    ("lat_p50_ms", "P50ms"),
    ("lat_p95_ms", "P95ms"),
    ("lat_p50_vs_base_pct", "P50Δ"),
    ("oks50", "OKS@0.5"),
    ("kpt_l2_norm", "关键点误差"),
    ("posture_agree", "姿态一致"),
    ("sleep_agree", "睡岗一致"),
    ("pipeline_ok", "后端可用"),
]


def print_report(rows: Sequence[Dict]) -> None:
    if not rows:
        print("没有结果。")
        return
    widths = {}
    for key, title in HEADLINE_COLUMNS:
        widths[key] = max(len(title), *(len(_fmt(row.get(key), key)) for row in rows))
    header = "  ".join(title.ljust(widths[key]) for key, title in HEADLINE_COLUMNS)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(_fmt(row.get(key), key).ljust(widths[key]) for key, title in HEADLINE_COLUMNS))

    print()
    print("口径提醒：")
    print("  · 耗时只能在**同一 lat_backend** 之间比；ONNX-CPU 与 TensorRT-GPU 之间不可横比")
    print("  · 参数量与 GFLOPs 量化前后应完全相同，真正变化的是「等效位宽（bit/参数）」")
    print("  · OKS@0.5 / 关键点误差来自与 fp32 基线在同一批冻结图片上的配对比较")
    print("  · 校准集与评测集重合会让 INT8 的精度看起来偏好（用 --image-start 避开）")


# 这些列是 0~1 的比例，展示时转成百分比（CSV 里仍是原始值，方便再计算）
PERCENT_KEYS = {"oks50", "posture_agree", "sleep_agree", "det_match_rate"}


def _fmt(value, key: str = "") -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    # 从 CSV 读回来时布尔值是字符串，这里统一成中文，避免表里混着 True/False
    if str(value) in ("True", "False"):
        return "是" if str(value) == "True" else "否"
    if key in PERCENT_KEYS:
        try:
            return f"{float(value) * 100:.2f}%"
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def read_results() -> List[Dict]:
    if not RESULTS_CSV.exists():
        return []
    with RESULTS_CSV.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_result(row: Dict) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    exists = RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def write_markdown(rows: Sequence[Dict], path: Path) -> None:
    """生成一份可以直接贴进报告/答辩材料的 Markdown。"""
    lines: List[str] = []
    lines.append("# 量化模型测试报告（yolov8n-pose）")
    lines.append("")
    lines.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　"
                 f"数据来源：`ai-service/change/experiments/quant_results.csv`")
    lines.append("> 由 `run_quant_experiment.py` 自动生成，可重复复现。")
    lines.append("")
    lines.append("## 一、总表（五项指标）")
    lines.append("")
    header = [title for _, title in HEADLINE_COLUMNS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key), key) for key, _ in HEADLINE_COLUMNS) + " |")
    lines.append("")

    lines.append("## 二、逐项口径说明")
    lines.append("")
    lines.append("| 指标 | 口径 | 代码 |")
    lines.append("|---|---|---|")
    lines.append("| 体积 | 文件字节数；引擎体积含构建期优化后的权重 | `quant_metrics.file_size_mb` |")
    lines.append("| 速度（ONNX） | onnxruntime `session.run` 单帧，不含 letterbox/解码/NMS | `quant_speed.bench_ort` |")
    lines.append("| 速度（引擎） | trtexec 逐次 `latencyMs`（TRT11 默认开 CUDA graph，纯 kernel） | `quant_speed.bench_engine` |")
    lines.append("| 精度 | 与 fp32 基线在**同一批冻结图片**上 IoU 配对后比 OKS/关键点/决策 | `quant_accuracy.evaluate` |")
    lines.append("| 参数量 | ONNX 权重元素个数（量化参数不计入） | `quant_metrics.read_onnx_info` |")
    lines.append("| 算力 | ONNX 图乘加 ×2（与 ultralytics `get_flops` 同口径） | `quant_metrics.onnx_gflops` |")
    lines.append("")

    lines.append("## 三、复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("cd ai-service/change")
    lines.append("export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH")
    lines.append("")
    lines.append("# 生成量化产物（fp16 / INT8 静态 / INT8 动态）")
    lines.append("python quant_export.py --all")
    lines.append("")
    lines.append("# 测五项指标（会写进 experiments/quant_results.csv）")
    names = " ".join(f"--target {row.get('target')}" for row in rows if row.get("target"))
    lines.append(f"python run_quant_experiment.py {names} --limit 20")
    lines.append("")
    lines.append("# 只看结果")
    lines.append("python run_quant_experiment.py --report")
    lines.append("```")
    lines.append("")

    lines.append("## 四、怎么加一种新的量化产物")
    lines.append("")
    lines.append("1. 把量化好的 `.onnx` / `.engine` 放进 `ai-service/models/change/`（会被自动发现），或")
    lines.append("2. 在 `ai-service/change/quant_targets.py` 的 `TARGETS` 里加一行（可写说明、指定基线）。")
    lines.append("")
    lines.append("两种方式都不需要改动测量代码。要生成新产物用 `python quant_export.py --list-modes`。")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMarkdown 报告已写入：{path}")


# ===========================================================================
# 主流程
# ===========================================================================
def main() -> int:
    args = parse_args()
    if args.list:
        print_targets(args)
        return 0
    if args.report:
        rows = read_results()
        print_report(rows)
        if args.markdown:
            write_markdown(rows, Path(args.markdown))
        return 0 if rows else 1

    from quant_targets import DEFAULT_BASELINE, get_target

    target_map = resolve_targets(args)
    baseline_name = args.baseline or DEFAULT_BASELINE
    baseline_target = None
    if baseline_name:
        try:
            baseline_target = get_target(baseline_name, [Path(item) for item in args.scan_dir] or None)
        except KeyError:
            print(f"⚠️ 找不到基线 {baseline_name}，将不计算精度与百分比变化")

    # 基线一定要测（否则没有对照），确保它在列表里
    if baseline_target is not None and baseline_target.name not in target_map:
        target_map = {baseline_target.name: baseline_target, **target_map}

    print("=" * 72)
    print(f"待测目标 {len(target_map)} 个：{'、'.join(target_map)}")
    print(f"基线：{baseline_target.name if baseline_target else '（无）'}")
    print(f"测量条件：imgsz={args.imgsz} threads={args.threads} "
          f"conf={args.conf} iou={args.iou} providers={args.providers}")
    print(f"精度评测：{(Path(args.images_dir) if args.images_dir else 'output3')} 前 {args.limit} 张")
    print("=" * 72)

    rows: List[Dict] = []
    verify_done: set = set()
    for target in target_map.values():
        try:
            rows.append(measure_target(target, baseline_target, args, verify_done))
        except KeyboardInterrupt:
            print("\n中断，已测到的部分会写入 CSV")
            break
        except Exception as error:  # noqa: BLE001 - 单个目标失败不影响其它目标
            print(f"  ❌ {target.name} 测量失败：{type(error).__name__}: {error}")
            rows.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "target": target.name,
                         "error": f"{type(error).__name__}: {error}"})

    add_deltas(rows)
    for row in rows:
        append_result(row)

    print(f"\n{'=' * 72}\n汇总（已追加到 {RESULTS_CSV}）\n{'=' * 72}")
    print_report(rows)
    markdown = Path(args.markdown) if args.markdown else (EXPERIMENTS_DIR / "quant_report.md")
    write_markdown(rows, markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
