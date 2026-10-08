#!/usr/bin/env python
"""Jetson（Xavier NX）量化测试一条链：体检 → 量化 → 建引擎 → 测速 → 测精度 → 报告。

============================================================================
这是什么、为什么单独放一个目录
============================================================================
它是 `ai-service/change/` 那套量化测试台在 **Jetson 板子上的一条链**。
放在本目录（`jetson-test/`）而不是直接改 `ai-service/change/`，是为了：
  · 板上的产物、缓存、结果 CSV 全部落在 `jetson-test/experiments/`，不污染开发机实验数据；
  · 只有 3 个文件与原版不同（trtexec 路径可配 + 兼容 TRT 8.x 建引擎 + 引擎输入 dtype 判定），
    其余（quant_targets / quant_metrics）是从 `ai-service/change/` **原样拷贝**的，
    原版更新后 `cp` 回来即可。
    ⚠️ 本目录必须与 `ai-service/` **同级**（脚本靠这个相对关系找检测器、模型和输出目录）。

============================================================================
六个阶段
============================================================================
    env       板子体检：L4T/JetPack、TRT 版本、trtexec 路径、CUDA、内存、CPU、
              OpenCV 是否带 GStreamer/CUDA、有没有误装 torch。结论写进 experiments/jetson_env.json
    export    产出 ONNX 家族：fp16（I/O 保持 fp32）/ INT8 动态 / INT8 静态（排除 Pose 头）；
              板上没有校准集时，自动用图片目录的前 N 张现生成 calib.npz
    engine    用**板上的 trtexec** 建 fp32 / fp16 / INT8 三个引擎
              （自动适配 TRT 8.x 的 `--fp16/--int8` 与 TRT 10/11 的「精度跟图内类型走」）
    speed     onnxruntime 口径（部署时的兜底路线）+ trtexec 引擎口径，P50/P95/最大，
              并换算成「5 路 × 4fps 要占几个核」
    accuracy  同一批**冻结**图片，与 fp32 基线做 IoU 配对 →
              OKS@0.5 / 关键点归一化误差 / 姿态一致率 / **睡岗一致率**（项目真正用来报警的结论）
    report    只出结果表 + Markdown，不重新测

    all       1→5 全做（默认）

============================================================================
板上快速开始
============================================================================
    cd jetson-test
    python3 jetson_bench.py env                      # ① 先体检，确认 TRT 版本与 trtexec 路径
    python3 jetson_bench.py all \
        --base-onnx ../ai-service/models/change/yolov8n-pose.onnx \
        --images-dir ~/data/images --limit 20        # ② 一条链跑完

============================================================================
四条必须知道的口径（否则数字会被误读）
============================================================================
1. **耗时只能在同一个 lat_backend 之间比。** onnxruntime-CPU 之间可比、引擎之间可比；
   拿 CPU 的 45ms 去比 GPU 的 1.2ms 得到的是「设备差异」，不是「量化收益」。
2. **量化不减少参数量、不减少 FLOPs。** 变的只是每个参数的位数（等效位宽 32→16→8 bit）。
3. **精度必须和 fp32 基线在同一批冻结图片上比，并且用 IoU 配对**（不能按 x 排序，会错配人）。
4. **校准集与评测集必须分开。** 本脚本默认校准用图片目录的**前 N 张**、评测从**第 N 张之后**开始，
   就是为了防止 INT8 精度被测虚高。改 `--calib-limit` / `--image-start` 时请保持这个不重叠关系。

============================================================================
板上特有的三个坑（都已在代码里处理，但值得知道）
============================================================================
1. **引擎必须用板上的 trtexec 重建。** 开发机的 `.engine` 拿到板上必然
   `Version tag does not match` —— 引擎与 GPU 型号 + TensorRT 版本强绑定。
   ONNX 是便携的，引擎不是。
2. **TRT 8.x 与 TRT 10/11 的 trtexec 命令行语义不同。** 8.x 靠 `--fp16`/`--int8` 开关，
   10+ 已删除这些开关、精度由图内张量类型决定。本脚本按探测到的版本自动选择。
3. **TRT 8.x 建出的 fp16/INT8 引擎，I/O 仍是 float32**（不会自动变成 float16），
   所以引擎的输入 dtype 判定不能照抄开发机的结论，见 `engine_input_dtype()`。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ultralytics 会自动补装/升级依赖，实测会把 GPU 版 onnxruntime 换成 CPU 版（本项目踩过）
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

# ---------------------------------------------------------------------------
# 路径基准
# ---------------------------------------------------------------------------
#   <项目根>/ai-service/      推理服务（detector / onnx_backend / tasks / models）
#   <项目根>/jetson-test/     本量化测试包（推荐布局）
# 实际解析逻辑统一在 _paths.py（也支持你把文件摊平放在项目根目录的情况）。
HERE = Path(__file__).resolve().parent
for _candidate in (str(HERE),):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from _paths import AI_SERVICE_DIR, PROJECT_ROOT  # noqa: E402  （必须在 sys.path 设置之后）

# 让 `from detector import ...`（项目后端兼容性检查用）能直接生效，
# 免得依赖"某个 quant_* 模块碰巧先插过路径"这种隐式顺序
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.append(str(AI_SERVICE_DIR))

EXPERIMENTS_DIR = HERE / "experiments"
RESULTS_CSV = EXPERIMENTS_DIR / "jetson_results.csv"
ENV_JSON = EXPERIMENTS_DIR / "jetson_env.json"
DEFAULT_MARKDOWN = EXPERIMENTS_DIR / "jetson_report.md"

# 产物目录：与开发机 quant_export 的默认输出目录一致，便于两边对照
ARTIFACT_DIR = AI_SERVICE_DIR / "models" / "change" / "quant"
CALIB_NPZ = AI_SERVICE_DIR / "models" / "change" / "calib.npz"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "output3"

# 部署口径（与 quant_speed 保持一致）
DEPLOY_CAMERAS = 5
DEPLOY_FPS = 4

# 注意力：engine 阶段填、speed/accuracy 阶段写进 CSV
ENGINE_BUILD_SECONDS: Dict[str, float] = {}

CSV_FIELDS = [
    "time", "stage", "target", "kind", "precision", "path", "baseline",
    # ① 体积
    "size_mb", "size_vs_base_pct",
    # ④ 参数量（量化前后不变，变的是位宽）
    "params_m", "weight_mb", "bits_per_param",
    # ⑤ 算力（量化前后不变）
    "gflops", "gflops_source", "gflops_note",
    # ② 速度
    "lat_backend", "lat_device", "lat_p50_ms", "lat_p95_ms", "lat_mean_ms", "lat_max_ms",
    "lat_cores_5x4fps", "lat_input_dtype", "lat_providers", "lat_rounds",
    "lat_p50_vs_base_pct", "lat_note",
    # ③ 精度（与 fp32 基线的配对比较）
    "frames", "det_reference", "det_candidate", "det_match_rate", "det_count_ratio",
    "iou_mean", "oks_mean", "oks50", "kpt_l2_norm",
    "posture_pairs", "posture_agree", "sleep_pairs", "sleep_agree",
    # 能否被项目后端直接加载
    "pipeline_ok", "pipeline_note",
    # 板上专有
    "device", "trt_version", "trtexec_path", "engine_build_s",
    # 复现条件
    "imgsz", "threads", "conf", "iou", "images_dir", "image_start", "limit",
    "note", "error",
]


# ===========================================================================
# 待测目标：板上这一族模型
# ===========================================================================
def find_base_onnx(explicit: str = "") -> Optional[Path]:
    """找 fp32 基线 ONNX。

    优先用 `models/change/` 里那份**静态 1x3x640x640** 的：trtexec 不用给
    `--shapes` 就能直接建引擎，省掉一大类形状相关的报错。
    `models/` 下那份是动态形状的（留给 1280 分辨率场景），只作兜底。
    """
    candidates = [Path(explicit)] if explicit else []
    candidates += [
        AI_SERVICE_DIR / "models" / "change" / "yolov8n-pose.onnx",
        AI_SERVICE_DIR / "models" / "yolov8n-pose.onnx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def board_targets(args) -> Dict[str, object]:
    """板上要测的这一族目标（ONNX 4~5 个 + 引擎 3 个）。

    命名刻意与开发机注册表（`quant_targets.TARGETS`）语义对齐，
    这样两边的结果表能直接对照着看。
    """
    from quant_targets import QuantTarget

    base = find_base_onnx(args.base_onnx)
    if base is None:
        raise SystemExit("找不到 fp32 基线 ONNX。用 --base-onnx 指定，或先把 .onnx 拷到 "
                         "ai-service/models/change/")
    stem = base.stem
    quant = Path(args.artifact_dir)
    targets: Dict[str, QuantTarget] = {}

    targets["base_fp32"] = QuantTarget(
        name="base_fp32", path=str(base), kind="onnx", precision="fp32",
        kpt_shape=(17, 3),
        note="基线：fp32 ONNX（部署形态的原始模型；所有精度与提速百分比都以它为基准）")

    def onnx_target(name: str, filename: str, precision: str, note: str) -> QuantTarget:
        return QuantTarget(name=name, path=str(quant / filename), kind="onnx",
                           precision=precision, kpt_shape=(17, 3), note=note)

    targets["fp16_onnx"] = onnx_target(
        "fp16_onnx", f"{stem}_fp16_io-fp32.onnx", "fp16",
        "fp16 权重 + float32 入口/出口，项目 onnx_backend 可直接加载")
    targets["int8_dyn_onnx"] = onnx_target(
        "int8_dyn_onnx", f"{stem}_int8_dynamic.onnx", "int8",
        "INT8 动态量化（只量化权重，不需校准数据）")
    targets["int8_static_onnx"] = onnx_target(
        "int8_static_onnx", f"{stem}_int8_static_exclHead.onnx", "mixed",
        "INT8 静态量化（排除 Pose 头）—— 本项目实测唯一可用的 INT8 ONNX 路线")
    if getattr(args, "with_naive_int8", False):
        targets["int8_naive_onnx"] = onnx_target(
            "int8_naive_onnx", f"{stem}_int8_static.onnx", "int8",
            "反例：连 Pose 头一起量化 —— 体积/速度最漂亮，但实测检出人数归零")

    targets["engine_fp32"] = QuantTarget(
        name="engine_fp32", path=str(quant / f"{stem}_fp32.engine"), kind="engine",
        precision="fp32", kpt_shape=(17, 3), source_onnx=str(base),
        note="TensorRT fp32 引擎（板上 trtexec 建）")
    targets["engine_fp16"] = QuantTarget(
        name="engine_fp16", path=str(quant / f"{stem}_fp16.engine"), kind="engine",
        precision="fp16", kpt_shape=(17, 3), source_onnx=str(base),
        note="TensorRT fp16 引擎（板上 trtexec 建）")
    targets["engine_int8"] = QuantTarget(
        name="engine_int8", path=str(quant / f"{stem}_int8.engine"), kind="engine",
        precision="int8", kpt_shape=(17, 3),
        source_onnx=str(quant / f"{stem}_int8_static_exclHead.onnx"),
        note="TensorRT INT8 引擎（由 QDQ INT8 图构建；TRT 8.x 需 --int8）")
    return targets


# ===========================================================================
# 小工具
# ===========================================================================
def read_head(path: Path, limit: int = 300) -> str:
    try:
        return path.read_text(errors="replace")[:limit].strip()
    except OSError:
        return ""


def scan_first_match(text: str, pattern: str) -> str:
    match = re.search(pattern, text, re.M | re.S)
    return match.group(1).strip() if match else ""


def meminfo_gb(key: str) -> float:
    match = re.search(rf"^{key}:\s+(\d+) kB", read_head(Path("/proc/meminfo"), 8000), re.M)
    return round(int(match.group(1)) / 1024 / 1024, 1) if match else 0.0


def module_report(name: str) -> str:
    try:
        module = __import__(name)
    except Exception as error:  # noqa: BLE001
        return f"未安装（{type(error).__name__}）"
    return str(getattr(module, "__version__", "已安装"))


def gc_collect() -> None:
    try:
        import gc

        gc.collect()
    except Exception:  # noqa: BLE001
        pass


def trt_major(args=None) -> int:
    """板上的 TensorRT 大版本（命令行 --trt-major 覆盖 > 环境变量 TRT_MAJOR > 自动探测）。"""
    from quant_speed import trt_major_version

    override = getattr(args, "trt_major", 0) if args is not None else 0
    if override:
        return int(override)
    return trt_major_version()


def write_row(row: Dict) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    exists = RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def read_rows() -> List[Dict]:
    if not RESULTS_CSV.exists():
        return []
    with RESULTS_CSV.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def base_row(args, target, baseline_name: str = "") -> Dict:
    from quant_speed import TRTEXEC, trtexec_version

    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": target.name,
        "kind": target.kind,
        "precision": target.precision,
        "path": str(target.resolve()),
        "baseline": baseline_name,
        "device": platform.machine(),
        "trt_version": trtexec_version(),
        "trtexec_path": TRTEXEC,
        "engine_build_s": ENGINE_BUILD_SECONDS.get(target.name, ""),
        "imgsz": args.imgsz,
        "threads": args.threads,
        "conf": args.conf,
        "iou": args.iou,
        "limit": args.limit,
        "image_start": args.image_start,
        "note": getattr(target, "note", ""),
    }


def fold(target, args, row: Dict, *, speed: bool, accuracy: bool,
         reference=None, images: Optional[Sequence[Path]] = None) -> None:
    """把一个目标的静态指标 / 速度 / 精度填进 row（哪一项失败只影响那一项）。"""
    from quant_metrics import collect_static_metrics, format_static_report

    static = collect_static_metrics(target, imgsz=args.imgsz)
    row.update({key: value for key, value in static.items() if key in CSV_FIELDS})
    for line in format_static_report(target.name, static):
        print(line)
    if static.get("error"):
        row["error"] = static["error"]

    if speed:
        print("  速度：")
        try:
            row.update(bench_speed(target, args))
        except Exception as error:  # noqa: BLE001
            print(f"  ⚠️ 测速失败：{type(error).__name__}: {error}")
            row["lat_note"] = f"{type(error).__name__}: {error}"

    if accuracy:
        from quant_accuracy import evaluate, report_accuracy

        print(f"  精度（vs {row.get('baseline') or 'fp32 基线'}，同一批冻结图片）：")
        try:
            runner = make_runner(target, args)
            metrics = evaluate(reference, runner, images).to_dict()
            row.update({key: value for key, value in metrics.items() if key in CSV_FIELDS})
            for line in report_accuracy(target.name, metrics):
                print(line)
            if metrics.get("accuracy_error"):
                row["error"] = (str(row.get("error") or "") + " " + str(metrics["accuracy_error"])).strip()
        except Exception as error:  # noqa: BLE001
            print(f"  ⚠️ 精度评测失败：{type(error).__name__}: {error}")
            row["error"] = f"{type(error).__name__}: {error}"


# ===========================================================================
# 阶段 0：板子体检
# ===========================================================================
def probe_env(args) -> Dict:
    """把所有"决定后面能不能跑"的事实一次性采集出来。

    为什么不省略：本项目踩过的坑里，一半是"环境与假设不符"——
    以为在用 GPU 其实在跑 CPU、以为 trtexec 在 /usr/bin、以为 TRT 有 --fp16 开关。
    这些都能在 5 秒的体检里发现，而不是在建完引擎之后。
    """
    from quant_speed import TRTEXEC, trt_major_version, trtexec_banner

    info: Dict = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "memory_gb": meminfo_gb("MemTotal"),
        "memory_available_gb": meminfo_gb("MemAvailable"),
        "l4t": read_head(Path("/etc/nv_tegra_release")),
        "os_release": scan_first_match(read_head(Path("/etc/os-release")), r'PRETTY_NAME="([^"]+)"'),
        # 这两个必须打印：布局算错时，"找不到 detector / 找不到模型"这类报错
        # 完全看不出根因，把实际用的路径亮出来就能一眼定位
        "ai_service_dir": str(AI_SERVICE_DIR),
        "base_onnx": str(find_base_onnx(getattr(args, "base_onnx", "")) or
                         "（没找到！用 --base-onnx 指定）"),
        "trtexec_path": TRTEXEC,
        "trt_exe_ok": Path(TRTEXEC).is_file(),
        "trtexec_banner": " / ".join(trtexec_banner(TRTEXEC).strip().splitlines()[:2]),
        "trt_major": trt_major_version(TRTEXEC),
        "onnxruntime": module_report("onnxruntime"),
        "onnx": module_report("onnx"),
        "cv2": module_report("cv2"),
        "numpy": module_report("numpy"),
        "torch": module_report("torch"),
        "ultralytics": module_report("ultralytics"),
        "disk_free_gb": round(shutil_disk_free_gb(PROJECT_ROOT), 1),
    }
    if info["trt_major"] and getattr(args, "trt_major", 0):
        info["trt_major"] = int(args.trt_major)

    try:
        import onnxruntime as ort

        info["ort_providers"] = ",".join(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        info["ort_providers"] = ""

    try:
        import cv2

        build = cv2.getBuildInformation()
        info["cv2_gstreamer"] = scan_first_match(build, r"GStreamer:\s+(\S+)") or "?"
        info["cv2_cuda"] = scan_first_match(build, r"CUDA:\s+(\S+)") or "?"
        info["cv2_ffmpeg"] = scan_first_match(build, r"FFMPEG:\s+(\S+)") or "?"
    except Exception:  # noqa: BLE001
        info["cv2_gstreamer"] = info["cv2_cuda"] = info["cv2_ffmpeg"] = "?"

    return info


def shutil_disk_free_gb(path: Path) -> float:
    import shutil

    try:
        return shutil.disk_usage(str(path)).free / 1024 ** 3
    except OSError:
        return 0.0


def stage_env(args) -> Dict:
    info = probe_env(args)
    print("=" * 78)
    print("板子体检（Jetson）")
    print("=" * 78)
    for key, value in info.items():
        if value not in ("", None):
            print(f"  {key:<20} {value}")
    print("-" * 78)

    notes: List[str] = []
    if info["machine"] != "aarch64":
        notes.append("⚠️ 架构不是 aarch64 —— 这不是 Jetson，或者你跑错机器了")
    if not info["trt_exe_ok"]:
        notes.append("❌ 找不到 trtexec。JetPack 通常在 /usr/src/tensorrt/bin/trtexec，"
                     "可用 TRTEXEC=/path/to/trtexec 指定")
    major = info["trt_major"]
    if major:
        if major <= 9:
            notes.append(f"ℹ️ TensorRT {major}.x：建引擎精度靠 --fp16/--int8 开关，"
                         f"且引擎 I/O 仍是 float32（本脚本已按这个分支处理）")
        else:
            notes.append(f"ℹ️ TensorRT {major}.x：没有 --fp16/--int8 开关，精度由图内张量类型决定")
    else:
        notes.append("⚠️ 没探测到 TensorRT 版本，可按实际值加 --trt-major 8")
    if not info["ort_providers"]:
        notes.append("⚠️ onnxruntime 不可用 → ONNX 路线的测速与精度会跳过")
    elif "CPUExecutionProvider" == info["ort_providers"]:
        notes.append("ℹ️ onnxruntime 只有 CPU provider（这是常态；GPU 路线走 TensorRT 引擎）")
    if not info["torch"].startswith("未安装"):
        notes.append("⚠️ 板上装了 torch —— 本项目板端不需要它，会白占几 GB 内存/磁盘。"
                     "（除非你要跑 depth 任务或板上训练）")
    if info["memory_gb"] and info["memory_gb"] < 8:
        notes.append("⚠️ 内存 < 8GB：建议 --calib-limit 降到 32、DETECT_FPS 降到 2")
    if info["cv2_gstreamer"] != "YES":
        notes.append("ℹ️ OpenCV 不带 GStreamer → 后面没法用 NVDEC 硬解（用 apt 装 python3-opencv 才有）")
    if info["cv2_cuda"] != "YES":
        notes.append("ℹ️ OpenCV 不带 CUDA（不影响本测试，但影响 resize/letterbox 的耗时口径）")

    print()
    if notes:
        for note in notes:
            print(f"  {note}")
    else:
        print("  ✅ 没发现明显问题")
    print()

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    ENV_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  已写入 {ENV_JSON}")
    return info


# ===========================================================================
# 阶段 1：量化（产出 ONNX 家族）
# ===========================================================================
def build_calib(images: Sequence[Path], target: Path, imgsz: int) -> Optional[Path]:
    """从图片目录现生成 INT8 校准集（calib.npz，键名必须是模型的输入名）。

    ⚠️ 只吃图片、不需要标注。但**校准用的图不能同时拿去评测**（会把 INT8 精度测虚高），
    所以本脚本默认：校准取目录前 N 张，评测从第 N 张之后开始。

    预处理直接复用 quant_accuracy.preprocess —— 与线上 onnx_backend 完全同一套
    （letterbox 114 填充 + BGR→RGB + /255 + NCHW），校准数据的分布必须与推理时一致。
    """
    import cv2
    import numpy as np

    from quant_accuracy import preprocess

    batches = []
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        blob, _, _, _ = preprocess(frame, imgsz)
        batches.append(blob)
    if not batches:
        return None

    data = np.concatenate(batches, axis=0).astype(np.float32)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(target), images=data)
    print(f"  校准集已生成：{target}  形状 {data.shape}  "
          f"约 {data.nbytes / 1024 ** 3:.2f}GB（内存峰值约 2 倍，8GB 板子建议 --calib-limit 64）")
    del data, batches
    gc_collect()
    return target


def stage_export(args) -> None:
    from quant_accuracy import list_images
    from quant_export import export_fp16, export_int8_dynamic, export_int8_static

    base = find_base_onnx(args.base_onnx)
    if base is None:
        raise SystemExit("找不到 fp32 基线 ONNX（--base-onnx 指定）")
    output_dir = Path(args.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(f"① 量化：{base.name} → {output_dir}")
    print("=" * 78)

    export_fp16(base, output_dir, keep_io_types=True)
    export_int8_dynamic(base, output_dir)

    calib = Path(args.calib_npz)
    if not calib.is_file():
        # 校准图片目录默认与评测目录相同，但**强烈建议分开**：
        # 校准集与评测集重合会把 INT8 的精度测虚高（本项目既有结论）。
        calib_dir = Path(args.calib_dir or args.images_dir)
        images = list_images(calib_dir, limit=args.calib_limit, start=0)
        if not images:
            print(f"  ⚠️ 没有校准图片（{calib_dir}），跳过 INT8 静态量化。"
                  f"用 --calib-dir / --images-dir 指定图片目录")
        else:
            overlap = (str(calib_dir.resolve()) == str(Path(args.images_dir).resolve()))
            print(f"  {calib.name} 不存在，用 {calib_dir} 的前 {len(images)} 张现生成"
                  + ("  ⚠️ 与评测目录是同一个 —— 评测时记得 --image-start ≥ "
                     f"{len(images)}" if overlap else ""))
            build_calib(images, calib, args.imgsz)
    if calib.is_file():
        export_int8_static(base, output_dir, calib, limit=args.calib_limit,
                           exclude_head=True)
        if args.with_naive_int8:
            print("  （反例对照组）不做 Pose 头排除的朴素 INT8：")
            export_int8_static(base, output_dir, calib, limit=args.calib_limit,
                               exclude_head=False, verbose=True)
    else:
        print("  ⚠️ 无校准集 → INT8 静态量化跳过（INT8 动态与 fp16 不受影响）")


# ===========================================================================
# 阶段 2：建 TensorRT 引擎（必须在板上做）
# ===========================================================================
def stage_engine(args) -> None:
    from quant_export import export_engine
    from quant_speed import engine_io_info, trt_major_version, TRTEXEC
    from quant_metrics import engine_input_dtype_name

    targets = board_targets(args)
    base = targets["base_fp32"].resolve()
    fp16_src = targets["fp16_onnx"].resolve()
    int8_src = targets["int8_static_onnx"].resolve()
    major = trt_major_version()

    print("=" * 78)
    print(f"② 建 TensorRT 引擎（trtexec = {TRTEXEC}，TRT {major or '?'}.x）")
    print("=" * 78)
    if not Path(TRTEXEC).is_file():
        print(f"  ❌ 找不到 trtexec：{TRTEXEC}\n"
              f"     JetPack 通常在 /usr/src/tensorrt/bin/trtexec；可用 TRTEXEC=... 指定")
        return
    if major and major <= 9:
        # TRT 8.x：精度靠开关；fp16 从 fp32 图建（I/O 仍是 fp32，正好项目后端能用）
        plan = [("engine_fp32", base, "fp32"),
                ("engine_fp16", base, "fp16"),
                ("engine_int8", int8_src, "int8")]
    else:
        # TRT 10/11：精度跟图内类型走，所以 fp16 要用 fp16 的 ONNX 去建
        plan = [("engine_fp32", base, "fp32"),
                ("engine_fp16", fp16_src, "fp16"),
                ("engine_int8", int8_src, "int8")]

    for name, source, precision in plan:
        target = targets[name].resolve()
        if not source.is_file():
            print(f"\n[{name}] ⚠️ 源 ONNX 不存在，跳过：{source}")
            continue
        # 体积下限 1MB：建失败的 trtexec 可能留下一个残缺/空文件，
        # 光看 exists() 会把它当成"已建好"而默默跳过（本项目所有引擎都 ≥8MB）
        if target.exists() and target.stat().st_size > 1_000_000 and not args.force_engine:
            print(f"\n[{name}] 已存在，跳过（--force-engine 可重建）：{target.name}")
            continue
        if target.exists():
            print(f"\n[{name}] 发现残缺文件（{target.stat().st_size} 字节），重建：{target.name}")
        print(f"\n[{name}]")
        started = time.perf_counter()
        # 逃生口：诊断脚本（diagnose_int8.py）找到的可用建法可以直接透传进来，
        # 不用改代码。例如 Xavier 上走 DLA：--int8-extra-flags "--int8 --useDLACore=0 --allowGPUFallback"
        extra_flags = (shlex.split(args.int8_extra_flags)
                       if (name == "engine_int8" and args.int8_extra_flags) else [])
        built = export_engine(source, target.parent, precision=precision,
                              output_name=target.name, workspace_mib=args.workspace_mib,
                              trtexec=TRTEXEC, extra_flags=extra_flags)
        elapsed = round(time.perf_counter() - started, 1)
        if built is None:
            print(f"  ❌ {name} 建失败")
            continue
        ENGINE_BUILD_SECONDS[name] = elapsed
        if trt_major_version() and trt_major_version() <= 9:
            # TRT 8.x：fp16/INT8 只改内部精度，I/O 永远是 float32；而 8.x 的
            # --exportLayerInfo JSON 与本项目的解析器不兼容，不值得花 ~30 秒去问
            dtype = "float32（TRT 8.x 不改 I/O 类型）"
        else:
            info = engine_io_info(target, workdir=EXPERIMENTS_DIR / "quant_cache", refresh=True)
            dtype = engine_input_dtype_name(info) or "?"
        print(f"  ✅ {target.name}  {target.stat().st_size / 1024 / 1024:.2f} MB  "
              f"构建 {elapsed:.0f}s  引擎输入 dtype = {dtype}")

    print("\n说明：引擎与 GPU 型号 + TRT 版本强绑定，**换设备必须重建**；ONNX 不受影响。")


# ===========================================================================
# 阶段 3：测速
# ===========================================================================
def bench_speed(target, args) -> Dict:
    """按目标类型选口径：ONNX 走 onnxruntime，引擎走 trtexec。"""
    from quant_speed import bench_ort

    path = target.resolve()
    if target.kind == "onnx":
        providers = [item.strip() for item in args.providers.split(",") if item.strip()]
        return bench_ort(path, imgsz=args.imgsz, rounds=args.rounds,
                         threads=args.threads, providers=providers, verbose=True)
    return bench_engine_robust(path, rounds=args.rounds, warmup=args.engine_warmup,
                               verbose=True)


def bench_engine_robust(engine: Path, *, rounds: int, warmup: int, verbose: bool = True) -> Dict:
    """引擎耗时：优先用 trtexec 的 `--exportTimes` 逐次数据，失败则退回解析 stdout 汇总行。

    为什么要兜底：`--exportTimes` 的可用性与写法随 TRT 版本变（JetPack 上的版本族很杂），
    一旦它不写文件，整个"测速"就没了。退回解析 trtexec 自己打印的
    `GPU Compute Time: min/max/mean/median`，口径一样是「纯 GPU 计算时间」。
    """
    from quant_speed import TRTEXEC, bench_engine, trtexec_version

    result = bench_engine(engine, rounds=rounds, warmup=warmup,
                          workdir=EXPERIMENTS_DIR / "quant_cache", verbose=verbose)
    if not result.get("error"):
        return result

    print(f"  ⚠️ --exportTimes 路线不可用（{str(result['error'])[:80]}），改用 stdout 汇总行")
    command = [TRTEXEC, f"--loadEngine={engine}", f"--iterations={rounds + warmup}",
               f"--warmUp={max(100, warmup * 50)}", f"--avgRuns={rounds}"]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    except Exception as error:  # noqa: BLE001
        return {"error": f"trtexec 跑不动：{type(error).__name__}: {error}"}
    output = process.stdout + process.stderr
    match = re.search(
        r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms"
        r"(?:, median = ([\d.]+) ms)?", output)
    if not match:
        tail = "\n".join(output.strip().splitlines()[-8:])
        return {"error": f"trtexec 没给出耗时汇总：{tail[-300:]}"}

    minimum, maximum, mean = float(match.group(1)), float(match.group(2)), float(match.group(3))
    median = float(match.group(4)) if match.group(4) else mean
    result = {
        "lat_backend": "tensorrt/trtexec",
        "lat_device": "gpu",
        "lat_p50_ms": round(median, 3),
        "lat_p95_ms": "",
        "lat_mean_ms": round(mean, 3),
        "lat_max_ms": round(maximum, 3),
        "lat_min_ms": round(minimum, 3),
        "lat_providers": trtexec_version(),
        "lat_input_dtype": "见来源ONNX",
        "lat_rounds": rounds,
        "lat_cores_5x4fps": round(median * DEPLOY_CAMERAS * DEPLOY_FPS / 1000, 2),
        "lat_note": "GPU Compute Time（trtexec 自报 mean/median），无逐次样本；"
                    "口径与 --exportTimes 路线一致但无 P95",
    }
    if verbose:
        print(f"  TensorRT 引擎 median {median} ms / mean {mean} ms "
              f"（min {minimum} / max {maximum}）")
    return result


def stage_speed(args) -> List[Dict]:
    targets = board_targets(args)
    rows: List[Dict] = []
    print("=" * 78)
    print(f"③ 测速（imgsz={args.imgsz} threads={args.threads} rounds={args.rounds}）")
    print("=" * 78)
    for name, target in targets.items():
        if not target.exists():
            print(f"[{name}] 跳过：文件不存在 {target.resolve()}")
            continue
        print(f"\n[{name}] {target.kind}/{target.precision}")
        row = base_row(args, target, baseline_name="base_fp32")
        row["stage"] = "speed"
        fold(target, args, row, speed=True, accuracy=False)
        rows.append(row)

    # 先算「相对基线」的百分比再落盘：否则 size_vs_base_pct / lat_p50_vs_base_pct 两列永远是空的
    add_deltas(rows)
    for row in rows:
        write_row(row)
    if args.stage != "all":      # all 阶段由最后的 report 统一打印一次
        print_table(merged_rows(read_rows()))   # 合并历史：分阶段跑也能看到全景
    print("\n口径提醒：耗时只能在同一个 lat_backend 之间比较；"
          "lat_cores_5x4fps 是「5 路 × 4fps」按 P95 折算的占用（CPU 口径=核数，GPU 口径=每秒占用毫秒）。")
    return rows


# ===========================================================================
# 阶段 4：测精度（与 fp32 基线在同一批冻结图片上比）
# ===========================================================================
def engine_input_dtype(engine: Path) -> str:
    """判引擎的输入张量 dtype（喂错会直接报 Unexpected input data type）。

    两代 TRT 的行为不同，这是板上最容易搞错的一处：
        TRT 8.x：`--fp16` / `--int8` 只改内部精度，**I/O 仍是 float32**
        TRT 10/11：fp16 ONNX 建出的引擎 I/O 是 float16（开发机实测）
    所以板上（8.5）统一按 float32；开发机则读引擎的 I/O 元数据。
    """
    from quant_metrics import engine_input_dtype_name
    from quant_speed import engine_io_info, trt_major_version

    if trt_major_version() and trt_major_version() <= 9:
        return "float32"
    return engine_input_dtype_name(engine_io_info(engine)) or "float32"


def make_runner(target, args):
    """造执行器：ONNX 走 onnxruntime，引擎走 trtexec，解码/后处理完全共用一套。"""
    from quant_accuracy import EngineRunner, OnnxRunner

    path = target.resolve()
    if target.kind == "onnx":
        providers = [item.strip() for item in args.providers.split(",") if item.strip()]
        return OnnxRunner(path, imgsz=args.imgsz, threads=args.threads, kpt_count=17,
                          conf=args.conf, iou=args.iou, providers=providers)
    if target.kind == "engine":
        dtype = engine_input_dtype(path)
        return EngineRunner(path, imgsz=args.imgsz, kpt_count=17, input_dtype=dtype,
                           conf=args.conf, iou=args.iou, input_name=args.input_name,
                           workdir=EXPERIMENTS_DIR / "quant_cache")
    raise ValueError(f"板上不支持的目标类型：{target.kind}")


def check_pipeline(target, args) -> Dict:
    """用项目自己的 create_detector 试一帧：这个产物能不能被 AI 服务直接加载？

    为什么值得单独查：模型"能被 onnxruntime 加载"不等于"能被项目用"
    （实测 fp16 ONNX 的 I/O 是 float16 时，项目后端会在推理时报
    `Unexpected input data type`）。这类问题越早发现越好，否则会在部署时以
    "服务起不来"的形式出现。

    引擎这一项需要先在板上编译 trt-cpp 产出 libtrt_pose.so（走 ctypes）。
    它失败通常是"还没编译 C++ 库"，不代表量化有问题。
    """
    import numpy as np

    from detector import create_detector

    backend = "tensorrt" if target.kind == "engine" else "onnx"
    try:
        detector = create_detector(weights=str(target.resolve()), backend=backend,
                                   num_threads=args.threads, imgsz=args.imgsz,
                                   kpt_shape=(17, 3))
        detections = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
        info = detector.describe()
        note = (f"可直接加载（providers={','.join(info.get('active_providers') or [])}，"
                f"首帧返回 {len(detections)} 个结果）")
        print(f"  项目后端兼容性：✅ {note}")
        return {"pipeline_ok": True, "pipeline_note": note}
    except Exception as error:  # noqa: BLE001
        note = f"{type(error).__name__}: {str(error)[:200]}"
        print(f"  项目后端兼容性：❌ {note}")
        return {"pipeline_ok": False, "pipeline_note": note}


def stage_accuracy(args) -> List[Dict]:
    from quant_accuracy import (OnnxRunner, evaluate, list_images, report_accuracy,
                                verify_decoder_against_project)

    targets = board_targets(args)
    baseline = targets["base_fp32"]
    images_dir = Path(args.images_dir)
    images = list_images(images_dir, limit=args.limit, start=args.image_start)
    if not images:
        print(f"❌ {images_dir} 里没有图片。用 --images-dir 指向你的数据集（jpg/png 即可，"
              f"精度口径是「与 fp32 基线的一致率」，不需要标注）")
        return []

    start = args.image_start
    calib_dir = Path(args.calib_dir or args.images_dir)
    print("=" * 78)
    print(f"④ 测精度：{len(images)} 张（{images_dir} 第 {start} 张起，"
          f"conf={args.conf} iou={args.iou} imgsz={args.imgsz}）")
    print("=" * 78)
    print(f"  基线 = base_fp32（{baseline.resolve().name}）")
    if str(calib_dir.resolve()) == str(images_dir.resolve()):
        if start < args.calib_limit:
            print(f"  ⚠️ 校准目录与评测目录相同（{images_dir}），且评测从头开始 ——"
                  f" 若 calib.npz 就是用这个目录现生成的，INT8 精度会被测虚高。")
            print(f"     可忽略的两种情况：① calib.npz 是别处生成后拷过来的"
                  f"（比如开发机的 output3 前 {args.calib_limit} 帧）；"
                  f"② 加 --image-start {args.calib_limit}")
    else:
        print(f"  ✓ 校准集来自另一个目录（{calib_dir}），与评测集不重叠")

    providers = [item.strip() for item in args.providers.split(",") if item.strip()]
    reference = OnnxRunner(baseline.resolve(), imgsz=args.imgsz, threads=args.threads,
                           kpt_count=17, conf=args.conf, iou=args.iou, providers=providers)

    if args.verify_decoder:
        print("  （自检）本工具的解码 vs 项目 onnx_backend（证明精度结论可追溯到线上行为）：")
        try:
            verify_decoder_against_project(baseline.resolve(), images[:3], imgsz=args.imgsz,
                                           threads=args.threads, conf=args.conf, iou=args.iou,
                                           kpt_count=17)
        except Exception as error:  # noqa: BLE001
            print(f"    ⚠️ 自检跳过（{type(error).__name__}: {error}）")

    rows: List[Dict] = []
    for name, target in targets.items():
        if name == "base_fp32" or not target.exists():
            if name != "base_fp32":
                print(f"\n[{name}] 跳过：文件不存在 {target.resolve()}")
            continue
        print(f"\n[{name}] {target.kind}/{target.precision}")
        row = base_row(args, target, baseline_name="base_fp32")
        row["stage"] = "accuracy"
        row["images_dir"] = str(images_dir)
        if not args.no_pipeline_check:
            row.update(check_pipeline(target, args))
        fold(target, args, row, speed=False, accuracy=True, reference=reference, images=images)
        rows.append(row)

    add_deltas(rows)
    for row in rows:
        write_row(row)
    if args.stage != "all":      # all 阶段由最后的 report 统一打印一次
        print_table(merged_rows(read_rows()))   # 合并历史：分阶段跑也能看到全景
    print("\n验收建议（本项目既有口径）：**睡岗判定一致率 ≥ 95%**；"
          "INT8 的真实代价通常是「漏检」而不是「坐标漂移」，所以要同时看 det_match_rate。")
    reference.close()
    return rows


# ===========================================================================
# 汇总与报告
# ===========================================================================
HEADLINE = [
    ("target", "目标"), ("precision", "位宽"), ("size_mb", "体积MB"),
    ("size_vs_base_pct", "体积Δ"), ("lat_backend", "耗时口径"),
    ("lat_p50_ms", "P50ms"), ("lat_p95_ms", "P95ms"),
    ("lat_cores_5x4fps", "5路×4fps"), ("oks50", "OKS@0.5"),
    ("posture_agree", "姿态一致"), ("sleep_agree", "睡岗一致"), ("verdict", "判定"),
]

PERCENT_KEYS = {"oks50", "posture_agree", "sleep_agree", "det_match_rate"}


def fmt(value, key: str = "") -> str:
    if value is None or value in ("", "None"):
        return "-"
    if isinstance(value, bool) or str(value) in ("True", "False"):
        return "是" if str(value) in ("True", "是") else "否"
    if key in PERCENT_KEYS:
        try:
            return f"{float(value) * 100:.2f}%"
        except (TypeError, ValueError):
            return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def verdict(row: Dict) -> str:
    """一条判据：这个产物能不能拿去部署。

    ⚠️ 只测了速度/体积时不给「可用」结论 —— 「小而快」不等于「还能用」：
    本项目实测过朴素的 INT8 静态量化体积最小、耗时最低，但**检出人数是 0**。
    没跑过精度评测的行，只能说「未测」。
    """
    problems: List[str] = []
    sleep = row.get("sleep_agree")
    try:
        if sleep not in ("", None) and float(sleep) < 0.95:
            problems.append(f"睡岗一致 {float(sleep) * 100:.1f}% < 95%")
    except (TypeError, ValueError):
        pass
    ratio = row.get("det_count_ratio")
    try:
        if ratio not in ("", None) and float(ratio) < 0.9:
            problems.append(f"检出仅基线 {float(ratio) * 100:.0f}%（漏检）")
    except (TypeError, ValueError):
        pass
    if row.get("pipeline_ok") in (False, "False"):
        problems.append("项目后端不能直接加载")
    if row.get("error"):
        problems.append(str(row["error"])[:50])
    if problems:
        return "❌ " + "；".join(problems)
    measured = str(row.get("frames") or "").strip()
    if measured in ("", "0"):
        return "⏳ 未测精度"
    return "✅ 可用"


def add_deltas(rows: Sequence[Dict]) -> None:
    """算相对基线的变化百分比。跨口径的耗时**不给**百分比（那是设备差异，不是量化收益）。"""
    baseline = next((row for row in rows if row.get("target") == "base_fp32"), None)
    for row in rows:
        row.setdefault("size_vs_base_pct", "")
        row.setdefault("lat_p50_vs_base_pct", "")
        if not baseline or row is baseline:
            continue
        row["size_vs_base_pct"] = _delta_pct(row.get("size_mb"), baseline.get("size_mb"))
        if row.get("lat_backend") == baseline.get("lat_backend"):
            row["lat_p50_vs_base_pct"] = _delta_pct(row.get("lat_p50_ms"), baseline.get("lat_p50_ms"))
        elif row.get("lat_p50_ms"):
            row["lat_note"] = (str(row.get("lat_note") or "") +
                               f"（基线口径 {baseline.get('lat_backend')}，跨口径不给百分比）")


def _delta_pct(value, base) -> str:
    try:
        value, base = float(value), float(base)
    except (TypeError, ValueError):
        return ""
    if not base:
        return ""
    return f"{(value - base) / base * 100:+.1f}%"


def merged_rows(rows: Sequence[Dict]) -> List[Dict]:
    """同一个目标多次运行（分阶段跑）合并成一行：后写的覆盖先写的，空字段从旧行补。

    为什么需要：板上往往是分几次跑的（先 speed 看容量，再 accuracy 看精度，
    或者单独重测某个引擎）。而 CSV 是**追加写**的（保留完整历史，便于回溯），
    报表按目标合并成一行才看得清。
    """
    merged: Dict[str, Dict] = {}
    order: List[str] = []
    for row in rows:
        name = str(row.get("target") or "")
        if not name:
            continue
        if name not in merged:
            merged[name] = dict(row)
            order.append(name)
            continue
        target_row = merged[name]
        for key, value in row.items():
            if value not in ("", None):
                target_row[key] = value
    return [merged[name] for name in order]


def print_table(rows: Sequence[Dict]) -> None:
    """打印结果总表（速度/精度阶段与 report 阶段共用）。"""
    for row in rows:
        row["verdict"] = verdict(row)
    widths = {key: max(len(title), *(len(fmt(row.get(key), key)) for row in rows))
              for key, title in HEADLINE}
    header = "  ".join(title.ljust(widths[key]) for key, title in HEADLINE)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(fmt(row.get(key), key).ljust(widths[key]) for key, title in HEADLINE))


def stage_report(args, rows: Optional[Sequence[Dict]] = None) -> List[Dict]:
    rows = merged_rows(list(rows)) if rows else merged_rows(read_rows())
    if not rows:
        print("还没有结果。先跑 `python3 jetson_bench.py speed` 或 `accuracy`。")
        return rows
    print_table(rows)
    print()
    print("口径提醒：")
    print("  · 耗时只能在同一个「耗时口径」之间比；ONNX-CPU 与 TensorRT-GPU 不可横比")
    print("  · 参数量与 GFLOPs 量化前后应完全相同，真正变化的是「等效位宽（bit/参数）」")
    print("  · 精度来自与 fp32 基线在同一批冻结图片上的 IoU 配对；OKS/关键点误差只描述漂移大小")
    print("  · 校准集与评测集重合会让 INT8 精度虚高（用 --image-start 避开）")
    if not args.no_markdown:
        write_markdown(rows, Path(args.markdown) if args.markdown else DEFAULT_MARKDOWN)
    return rows


def write_markdown(rows: Sequence[Dict], path: Path) -> None:
    env: Dict = {}
    if ENV_JSON.exists():
        try:
            env = json.loads(ENV_JSON.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            env = {}

    lines: List[str] = []
    lines.append("# Jetson 上的量化精度与速度测试报告（yolov8n-pose）")
    lines.append("")
    lines.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　"
                 f"数据来源：`jetson-test/experiments/jetson_results.csv`")
    lines.append("> 由 `jetson-test/jetson_bench.py` 自动生成，可重复复现。")
    lines.append("")

    if env:
        lines.append("## 一、测试环境（板子实测）")
        lines.append("")
        lines.append("| 项 | 值 |")
        lines.append("|---|---|")
        for key in ("platform", "machine", "os_release", "l4t", "python", "cpu_count",
                    "memory_gb", "trtexec_path", "trt_major", "onnxruntime",
                    "ort_providers", "cv2", "cv2_gstreamer", "cv2_cuda", "disk_free_gb"):
            if env.get(key) not in ("", None):
                lines.append(f"| {key} | {env[key]} |")
        if env.get("torch", "").startswith("未安装"):
            lines.append("| torch | 未安装（板端正确状态：不跑 depth 就不需要） |")
        lines.append("")

    lines.append("## 二、总表")
    lines.append("")
    lines.append("| " + " | ".join(title for _, title in HEADLINE) + " |")
    lines.append("|" + "---|" * len(HEADLINE))
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(key), key) for key, _ in HEADLINE) + " |")
    lines.append("")

    lines.append("## 三、口径说明（数字能不能比，全看这一节）")
    lines.append("")
    lines.append("| 指标 | 口径 | 实现 |")
    lines.append("|---|---|---|")
    lines.append("| 体积 | 文件字节数 | `quant_metrics.file_size_mb` |")
    lines.append("| 速度（ONNX） | onnxruntime 单帧 `session.run`，不含 letterbox/解码/NMS | `quant_speed.bench_ort` |")
    lines.append("| 速度（引擎） | trtexec GPU Compute Time（纯 kernel） | `jetson_bench.bench_engine_robust` |")
    lines.append("| 精度 | 与 fp32 基线在同一批冻结图片上 IoU 配对 | `quant_accuracy.evaluate` |")
    lines.append("| 参数量 / 算力 | ONNX 图权重个数 / 乘加×2 | `quant_metrics.collect_static_metrics` |")
    lines.append("| 部署容量 | 5 路 × 4fps 按 P95 折算 | `quant_speed.cores_for_deploy` |")
    lines.append("")

    lines.append("## 四、复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("cd jetson-test")
    lines.append("python3 jetson_bench.py env")
    lines.append("python3 jetson_bench.py all \\")
    lines.append("    --base-onnx ../ai-service/models/change/yolov8n-pose.onnx \\")
    lines.append("    --images-dir <你的图片目录> --limit 20 --image-start 100")
    lines.append("python3 jetson_bench.py report")
    lines.append("```")
    lines.append("")
    lines.append("## 五、板上必须知道的三个前提")
    lines.append("")
    lines.append("1. **引擎必须用板上的 trtexec 重建**：引擎与 GPU 型号 + TensorRT 版本强绑定，"
                 "开发机的 `.engine` 拿过去必然 `Version tag does not match`。")
    lines.append("2. **TRT 8.x（JetPack 5.x）靠 `--fp16`/`--int8` 开关定精度，"
                 "且引擎 I/O 仍是 float32**；TRT 10/11 已删除这些开关，精度由图内张量类型决定。")
    lines.append("3. **朴素 INT8 静态量化会把分数分支打坏（检出归零）**，"
                 "必须排除 Pose 头（`model.22`）—— 本工具已默认开启。")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMarkdown 报告已写入：{path}")


# ===========================================================================
# CLI
# ===========================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jetson 量化测试一条链：env / export / engine / speed / accuracy / all / report",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("env", "export", "engine", "speed", "accuracy", "all", "report"))
    parser.add_argument("--base-onnx", default="", help="fp32 基线 ONNX（默认自动找 models/change/）")
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR), help="量化产物落盘目录")
    parser.add_argument("--calib-npz", default=str(CALIB_NPZ), help="INT8 校准集")
    parser.add_argument("--calib-limit", type=int, default=100,
                        help="校准用多少张（与评测集不能重叠；8GB 板子建议 32~64）")
    parser.add_argument("--calib-dir", default="",
                        help="校准图片目录（默认与 --images-dir 相同；"
                             "强烈建议与评测集用两批不同的图）")
    parser.add_argument("--images-dir", default=str(DEFAULT_IMAGES_DIR),
                        help="评测图片目录（只要 jpg/png，不需要标注）")
    parser.add_argument("--limit", type=int, default=20, help="评测用多少张")
    parser.add_argument("--image-start", type=int, default=0,
                        help="从第几张图开始评测（默认 0 = 从头开始；"
                             "若与校准集同目录，请 >= calib-limit）")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4, help="onnxruntime 线程数（部署口径）")
    parser.add_argument("--rounds", type=int, default=30, help="测速采样次数")
    parser.add_argument("--engine-warmup", type=int, default=10, help="引擎测速丢弃的预热次数")
    parser.add_argument("--providers", default="CPUExecutionProvider",
                        help="onnxruntime provider，逗号分隔")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--input-name", default="images",
                        help="模型输入张量名（引擎用 --loadInputs 时必须对）")
    parser.add_argument("--workspace-mib", type=int, default=2048,
                        help="建引擎的工作区 MiB（Jetson 8GB 建议 ≤2048）")
    parser.add_argument("--trtexec", default="", help="trtexec 路径（等价于环境变量 TRTEXEC）")
    parser.add_argument("--trt-major", type=int, default=0,
                        help="强制 TensorRT 大版本（探测不准时用，例如 8）")
    parser.add_argument("--force-engine", action="store_true", help="已存在的引擎也重建")
    parser.add_argument("--int8-extra-flags", default="",
                        help="建 INT8 引擎时追加的 trtexec 参数（逃生口）。"
                             "Xavier 上常见的取值：\"--int8 --useDLACore=0 --allowGPUFallback\"；"
                             "先用 diagnose_int8.py 找出本板能用的组合")
    parser.add_argument("--with-naive-int8", action="store_true",
                        help="额外做一份不排除 Pose 头的朴素 INT8（作为「检出归零」的反例）")
    parser.add_argument("--no-verify-decoder", dest="verify_decoder", action="store_false",
                        default=True, help="跳过「本工具解码 vs 项目后端」的自检")
    parser.add_argument("--no-pipeline-check", action="store_true",
                        help="跳过「能否被项目后端直接加载」的检查")
    parser.add_argument("--markdown", default="", help="Markdown 报告输出路径")
    parser.add_argument("--no-markdown", action="store_true", help="不写 Markdown")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    # 必须在 import quant_* 之前生效：TRTEXEC / TRT_MAJOR 是模块级常量，只读一次
    if args.trtexec:
        os.environ["TRTEXEC"] = args.trtexec
    if args.trt_major:
        os.environ["TRT_MAJOR"] = str(args.trt_major)

    stage = args.stage
    if stage in ("env", "all"):
        stage_env(args)
    if stage in ("export", "all"):
        stage_export(args)
    if stage in ("engine", "all"):
        stage_engine(args)
    if stage in ("speed", "all"):
        stage_speed(args)
    if stage in ("accuracy", "all"):
        stage_accuracy(args)
    if stage in ("all", "report"):
        stage_report(args)
    if stage in ("speed", "accuracy", "all"):
        print(f"\n结果已追加到 {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
