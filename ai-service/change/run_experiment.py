#!/usr/bin/env python
"""模型变体实验台：改结构 → 测推理耗时 + 实测拉流/推流耗时。

============================================================================
这个脚本解决什么问题
============================================================================
你要比较"不同结构改法"在本项目里的实际代价，需要的是**可比的数据**：
改 A 和改 B 之间，除了 A/B 本身，其它条件（分辨率、后端、线程数、机位）
必须完全一样，否则数字没有意义。这个脚本把整条流水线固定下来：

    构建结构（含补丁）→ 迁移/训练（可选）→ 导出 ONNX
      → ① 推理耗时：直接用项目自己的推理后端测（含预处理/后处理）
      → ② 拉流推流耗时：临时把 ai-service 切到这个模型，读它真实上报的指标
      → ③ 写进 experiments/results.csv，最后打印对比表

============================================================================
⚠️ 测耗时不用训练
============================================================================
同一套结构，随机初始化和训练好的权重形状完全一样 → 参数量、GFLOPs、
ONNX 体积、推理耗时全都一样。对比耗时时用默认的 `--epochs 0` 即可，
**不需要标注大量数据**。

只有在"想看到画面上真框出人"时才需要权重：用 `--init-from` 迁移即可
（不训练也能检出人），或者用你已有的十几张图微调几轮。

用法：
    cd ai-service/change

    # 看有哪些变体
    python run_experiment.py --list-variants

    # 单个变体：构建 + 导出 + 测推理耗时（不训练、不改动正在跑的服务）
    python run_experiment.py --variant dw_head

    # 顺带实测拉流/推流耗时（会临时重启 ai-service，结束后自动恢复原配置）
    python run_experiment.py --variant dw_head --bench-stream

    # 用少量标注数据微调几轮，再看能不能画出人
    python run_experiment.py --variant dw_head --data data/annotations/data.yaml --epochs 5

    # 打印已有结果对比表
    python run_experiment.py --report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

# ---------------- 路径与环境保护（必须在 import ultralytics 之前） ----------------
CHANGE_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent

sys.path.insert(0, str(CHANGE_DIR))

# ultralytics 会自动补装/升级依赖，实测会把 GPU 版 onnxruntime 换成 CPU 版
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

EXPERIMENTS_DIR = CHANGE_DIR / "experiments"
RESULTS_CSV = EXPERIMENTS_DIR / "results.csv"
ENV_FILE = AI_SERVICE_DIR / ".env"
ENV_BACKUP = EXPERIMENTS_DIR / ".env.backup"
AI_SERVICE_PID_FILE = PROJECT_ROOT / "logs" / "ai-service.pid"
AI_SERVICE_LOG = PROJECT_ROOT / "logs" / "ai-service.log"
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:18000").rstrip("/")
CONDA_BIN = "/home/eden/miniforge3/envs/yolo_opt/bin"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ===========================================================================
# 命令行
# ===========================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="模型变体实验台：测推理耗时 + 拉流推流耗时",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--variant", help="变体名（见 --list-variants）")
    parser.add_argument("--list-variants", action="store_true", help="列出所有变体")
    parser.add_argument("--report", action="store_true", help="打印已有结果的对比表")
    parser.add_argument("--data", default="", help="训练用的 data.yaml（默认 data/annotations/data.yaml）")
    parser.add_argument("--epochs", type=int, default=0, help="微调轮数；0 = 不训练（测耗时用 0 就够）")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="训练/预测设备，留空自动")
    parser.add_argument("--no-transfer", action="store_true", help="不迁移预训练权重")
    parser.add_argument(
        "--convert-after-train", action="store_true",
        help="先训原结构、训练后再把模型转成 DW（含结构补丁的变体想训练时用这个）",
    )
    parser.add_argument("--export", choices=["onnx", "none"], default="onnx")
    # ---- 推理耗时 ----
    parser.add_argument("--bench-infer", dest="bench_infer", action="store_true", default=True)
    parser.add_argument("--no-bench-infer", dest="bench_infer", action="store_false")
    parser.add_argument("--rounds", type=int, default=25, help="推理耗时采样次数")
    parser.add_argument("--threads", type=int, default=4, help="ONNX CPU 线程数（部署口径）")
    parser.add_argument("--providers", default="CPUExecutionProvider", help="ONNX 执行提供者，逗号分隔")
    parser.add_argument("--bench-image", default="", help="测耗时用的图；留空自动从数据集里取一张")
    # ---- 拉流推流耗时 ----
    parser.add_argument("--bench-stream", action="store_true",
                        help="临时把 ai-service 切到该模型，读真实的推流/推理指标（会重启服务）")
    parser.add_argument("--stream-timeout", type=int, default=120, help="等待推流指标的超时（秒）")
    parser.add_argument("--keep-service", action="store_true",
                        help="测完不恢复原来的 .env（想继续用这个模型跑服务时用）")
    return parser.parse_args()


def print_variants() -> None:
    from variants import describe_patches, list_variants

    print("可用变体：")
    for variant in list_variants():
        print(f"  {variant.name:20s} task={variant.task:6s} yaml={variant.yaml}")
        print(f"  {'':20s} 补丁={variant.patches or '（无）'}")
        for line in describe_patches(variant.patches):
            print(f"  {'':20s}   - {line}")
        print(f"  {'':20s} 起点={variant.init_from or '（随机初始化）'}")
        print(f"  {'':20s} 说明={variant.note}")


# ===========================================================================
# 构建 / 迁移 / 训练 / 导出
# ===========================================================================
def resolve_init_path(variant) -> Optional[Path]:
    if not variant.init_from:
        return None
    candidate = Path(variant.init_from)
    if not candidate.is_absolute():
        candidate = AI_SERVICE_DIR / candidate
        if not candidate.exists():
            candidate = CHANGE_DIR / variant.init_from
    return candidate if candidate.exists() else None


def transfer_exact(target_model, source_state: Dict) -> Dict[str, int]:
    """按"层名 + 形状"逐一拷贝。形状不同的层跳过（并计数）。"""
    import torch

    stats = {"copied": 0, "skipped": 0}
    target_state = target_model.state_dict()
    with torch.no_grad():
        for name, tensor in target_state.items():
            source = source_state.get(name)
            if source is not None and source.shape == tensor.shape:
                tensor.copy_(source)
                stats["copied"] += 1
            else:
                stats["skipped"] += 1
    return stats


def build_model(variant, verbose: bool = True):
    """按变体构建模型（补丁 → 建模型 → 结构补丁）。"""
    from variants import apply_patches, prepare_build

    # 激活必须在建模型之前打补丁
    prepare_build(variant.patches, verbose=verbose)

    from ultralytics import YOLO

    yaml_path = Path(variant.yaml)
    if not yaml_path.is_absolute():
        local = CHANGE_DIR / variant.yaml
        yaml_path = local if local.exists() else variant.yaml  # 否则按 ultralytics 内置名解析

    model = YOLO(str(yaml_path))

    # pose 模型：从 yaml 建出来的模型不会自动带 kpt_shape 属性，
    # 而预测/验证的后处理会读它（否则报 'AutoBackend' object has no attribute 'kpt_shape'）
    if variant.task == "pose":
        shape = variant.kpt_shape or (model.model.yaml or {}).get("kpt_shape")
        if shape:
            model.model.kpt_shape = list(shape)

    report = apply_patches(model.model, variant.patches, verbose=verbose)
    if verbose:
        params = sum(p.numel() for p in model.model.parameters())
        print(f"  参数量 {params / 1e6:.3f} M")
    return model, report


def transfer_weights_for( variant, model, verbose: bool = True) -> Dict:
    """迁移预训练权重。pose 变体复用姿态脚本的"按关键点行切片"实现。"""
    from ultralytics import YOLO

    init_path = resolve_init_path(variant)
    if init_path is None:
        if verbose:
            print("  ⚠️ 没有可用的迁移起点，本次为随机初始化（只测耗时可接受）")
        return {"copied": 0, "skipped": 0, "source": None}

    if verbose:
        print(f"  迁移起点：{init_path}")
    source_state = YOLO(str(init_path)).model.state_dict()

    if variant.task == "pose":
        # 关键点输出层必须按关键点行切片，否则姿态头会退化成随机初始化
        from train_pose_annotations import transfer_weights, verify_transfer

        source_kpt_shape = (17, 3)
        stats = transfer_weights(model.model, source_state, source_kpt_shape)
        problems = verify_transfer(model.model, source_state)
        if verbose:
            print(
                f"  迁移：整层 {stats['exact']} / 关键点切片 {stats['kpt_slice']} / "
                f"块拷贝 {stats['block']} / 跳过 {stats['skipped']}"
            )
            print("  ✅ 同形状层已逐张量校验一致" if not problems else f"  ⚠️ {len(problems)} 层未迁移")
        return {"copied": stats["exact"], "skipped": stats["skipped"], "source": str(init_path)}

    stats = transfer_exact(model.model, source_state)
    if verbose:
        print(f"  迁移：同形状层拷贝 {stats['copied']}，形状不同跳过 {stats['skipped']}")
        if stats["skipped"]:
            print("        （跳过是预期的：改了结构的层形状必然不同，只能靠训练或近似初始化）")
    return {**stats, "source": str(init_path)}


# ---------------------------------------------------------------------------
# 已移除 load_trained_and_repatch()：曾想"训练后用训练参数重建 DW 结构"，
# 但实测这条路不可行 —— ultralytics 训练时会按数据改 nc，头部通道数随之变化，
# 重建时与训练结果必然错位（实测报 80 vs 64 的 shape 不匹配）。
# 现在改为两条可靠路径（见 main 里的说明）：
#   ① 只测耗时：--epochs 0，结构补丁直接生效
#   ② 要训练过的 DW：--epochs N --convert-after-train（先训原结构再转 DW）
# ---------------------------------------------------------------------------


def export_onnx(model, variant, imgsz: int, verbose: bool = True) -> Optional[Path]:
    target_dir = AI_SERVICE_DIR / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{variant.name}.onnx"
    if target.exists():
        target.unlink()

    kwargs = dict(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
    try:
        exported = model.export(dynamo=False, **kwargs)
    except (TypeError, SyntaxError):
        # ultralytics 8.4.x 没有 dynamo 参数，会抛 SyntaxError（不是 TypeError）
        exported = model.export(**kwargs)
    os.replace(str(exported), str(target))
    if verbose:
        print(f"  ONNX 已导出：{target}（{target.stat().st_size / 1024 / 1024:.1f} MB）")
    return target


# ===========================================================================
# ① 推理耗时（用项目自己的后端，含预处理/解码/后处理）
# ===========================================================================
def pick_bench_image(explicit: str) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    for candidate_dir in (
        CHANGE_DIR / "data" / "annotations" / "images" / "train",
        CHANGE_DIR / "data" / "annotations_pose" / "images" / "train",
    ):
        if candidate_dir.exists():
            images = sorted(p for p in candidate_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if images:
                return images[0]
    return None


def bench_raw_onnx(onnx_path: Path, args) -> Dict:
    """纯网络耗时：直接 onnxruntime 跑张量，不经过任何解码。

    为什么需要它：项目的 onnx_backend 只认姿态模型（或单类检测），
    而做结构对比时经常需要测普通的 80 类检测模型。纯网络耗时是
    **唯一能跨结构直接比较**的指标，也是 CPU 上的耗时下限。
    """
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    shape = session.get_inputs()[0].shape
    channels = shape[1] if isinstance(shape[1], int) else 3
    blob = np.zeros((1, channels, args.imgsz, args.imgsz), dtype=np.float32)

    session.run(None, {input_name: blob})  # 预热
    samples = []
    for _ in range(args.rounds):
        started = time.perf_counter()
        session.run(None, {input_name: blob})
        samples.append((time.perf_counter() - started) * 1000)
    array = np.array(samples)
    result = {
        "raw_p50_ms": round(float(np.percentile(array, 50)), 2),
        "raw_p95_ms": round(float(np.percentile(array, 95)), 2),
        "raw_max_ms": round(float(array.max()), 2),
    }
    result["raw_cores_5x4fps"] = round(result["raw_p95_ms"] * 20 / 1000, 2)
    print(f"  纯网络耗时 P50 {result['raw_p50_ms']} ms / P95 {result['raw_p95_ms']} ms"
          f"（5 路×4fps ≈ {result['raw_cores_5x4fps']} 核）")
    return result


def bench_quality(model, image_path: Path, args) -> Dict:
    """用 ultralytics 在同一张图上预测，回答"改完还能不能识别出来"。

    不走项目后端：项目后端只认姿态模型，而这里需要什么结构都能测。
    """
    try:
        result = model.predict(str(image_path), imgsz=args.imgsz, conf=0.25,
                               verbose=False, device=args.device or None)[0]
    except Exception as error:  # noqa: BLE001
        print(f"  识别效果测不了：{error}")
        return {"persons": "", "quality_note": f"预测失败: {error}"}
    boxes = result.boxes
    persons = 0
    if boxes is not None and len(boxes):
        classes = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []
        # COCO 里 person 是第 0 类；单类模型也是 0
        persons = int(sum(1 for value in classes if value == 0)) or int(len(boxes))
    keypoint_count = 0
    if getattr(result, "keypoints", None) is not None and result.keypoints.data is not None:
        if len(result.keypoints.data):
            keypoint_count = int(result.keypoints.data.shape[1])
    note = "能识别" if persons else "未检出（结构改了之后需要训练，或换更大 conf）"
    print(f"  识别效果：检出 {persons} 人" + (f"，每人 {keypoint_count} 个关键点" if keypoint_count else "可不含关键点"))
    return {"persons": persons, "quality_note": note, "quality_kpt_count": keypoint_count}


def bench_infer(model_path: Path, variant, args) -> Dict:
    """走项目自己的推理后端（含 letterbox / 解码 / NMS）。

    只有姿态模型（或单类检测）能被它解码 —— 不兼容时明确跳过，
    而不是偷偷给出一个错的数字。结构对比请以纯网络耗力为准。
    """
    import numpy as np
    import cv2

    sys.path.insert(0, str(AI_SERVICE_DIR))
    from detector import create_detector

    image_path = pick_bench_image(args.bench_image)
    if image_path is None:
        print("  ⚠️ 找不到测速用的图片，跳过推理耗时")
        return {}
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"  ⚠️ 图片读不出来：{image_path}，跳过推理耗时")
        return {}

    # 提醒 CPU 争抢：实测同一份 ONNX，AI 服务在跑时测出 128ms、停掉后只要 33ms（差 4 倍）。
    # 对比不同变体时只要都开着服务，比例仍有意义；但要引用绝对值就必须先停服务。
    if _ai_service_running():
        print("  ⚠️ ai-service 正在运行，CPU 会与它争抢 → 本次绝对值偏高")
        print("     （要拿可引用的绝对值：先停掉服务再测，或两者都测后只看比例）")

    providers = [item.strip() for item in args.providers.split(",") if item.strip()] or None
    backend = "onnx" if str(model_path).lower().endswith(".onnx") else "pytorch"
    try:
        detector = create_detector(
            weights=str(model_path),
            backend=backend,
            num_threads=args.threads if backend == "onnx" else None,
            providers=providers if backend == "onnx" else None,
            imgsz=args.imgsz,
            kpt_shape=variant.kpt_shape,
        )
    except RuntimeError as error:
        print(f"  ⚠️ 项目后端不接受这个模型，跳过管线耗时：{error}")
        print("      （结构对比用上面的纯网络耗时；要在管线上测就用姿态变体）")
        return {}
    info = detector.describe()

    detector.detect(frame)  # 预热：第一次包含会话初始化/图优化，必须排除
    samples: List[float] = []
    for _ in range(args.rounds):
        started = time.perf_counter()
        detections = detector.detect(frame)
        samples.append((time.perf_counter() - started) * 1000)

    array = np.array(samples)
    result = {
        "pipeline_p50_ms": round(float(np.percentile(array, 50)), 2),
        "pipeline_p95_ms": round(float(np.percentile(array, 95)), 2),
        "pipeline_max_ms": round(float(array.max()), 2),
        "pipeline_persons": len(detections),
        "backend": info.get("backend"),
        "providers": ",".join(info.get("active_providers") or []),
        "kpt_shape": json.dumps(info.get("kpt_shape")) if info.get("kpt_shape") else "",
    }
    result["pipeline_cores_5x4fps"] = round(result["pipeline_p95_ms"] * 20 / 1000, 2)
    print(f"  管线耗时 P50 {result['pipeline_p50_ms']} ms / P95 {result['pipeline_p95_ms']} ms"
          f" / 最大 {result['pipeline_max_ms']} ms（5 路×4fps ≈ {result['pipeline_cores_5x4fps']} 核）")
    print(f"  管线内检出 {result['pipeline_persons']} 人 | 后端 {result['backend']} {result['providers']}")
    return result


# ===========================================================================
# ② 拉流/推流耗时（临时切换 ai-service 的模型，读真实指标）
# ===========================================================================
def _env_set(lines: List[str], key: str, value: str) -> List[str]:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for index, line in enumerate(lines):
        if pattern.match(line):
            lines[index] = f"{key}={value}"
            return lines
    lines.append(f"{key}={value}")
    return lines


def _pkill(pattern: str) -> None:
    subprocess.run(["pkill", "-f", pattern], check=False)


def _stop_ai_service() -> None:
    """停服务（比旧版严：等到进程真没了，并清掉孤儿 ffmpeg）。

    为什么必须这么麻烦：
    1) stream_puller.py 没有信号处理器，被 SIGTERM 时**不会**收走它拉起的
       ffmpeg，这些 ffmpeg 会继续往 ZLMediaKit 推同一路流，导致新服务启动后
       一直报“流仍被 ZLMediaKit 占用”（流键被旧 ffmpeg 占着）。
    2) 后端 /api/v1/metrics 存的是 AI 服务每 5 秒推一次的内存快照，
       快照不会因为 AI 服务挂了就消失 —— 不校验就会拿到**上一个进程**的数据。
    """
    try:
        pid = int(AI_SERVICE_PID_FILE.read_text().strip())
        os.kill(pid, 15)
    except (OSError, ValueError):
        pass
    _pkill("stream_puller.py")
    # 等进程真退出（最多 15 秒），还不走就 KILL
    for _ in range(15):
        time.sleep(1)
        result = subprocess.run(
            ["pgrep", "-f", "stream_puller.py"], capture_output=True, text=True, check=False
        )
        if not result.stdout.strip():
            break
    else:
        _pkill("-9 stream_puller.py")
        time.sleep(2)

    # 清掉已经变成孤儿的推流 ffmpeg（只匹配本项目推 ZLM 的那条命令行，不误杀别的）
    _pkill("rtmp://127.0.0.1:1935/live/cam_")
    time.sleep(2)


def _restart_ai_service() -> Optional[int]:
    """按 run.sh 的方式重启 AI 服务（PATH 必须含 conda bin，否则找不到 ffmpeg）。"""
    _stop_ai_service()

    env = os.environ.copy()
    env["PATH"] = f"{CONDA_BIN}:{env.get('PATH', '')}"
    env.update(
        {
            "OPENCV_SHOW_WINDOWS": "0",
            "OPENCV_LOG_LEVEL": "ERROR",
            "OPENCV_FFMPEG_LOGLEVEL": "error",
            "YOLO_AUTOINSTALL": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    # .env 由 shell 加载；这里直接读进来注入，效果等价且不依赖 shell
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip()

    log_handle = open(AI_SERVICE_LOG, "a", encoding="utf-8")
    process = subprocess.Popen(
        [f"{CONDA_BIN}/python", "stream_puller.py"],
        cwd=str(AI_SERVICE_DIR),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    AI_SERVICE_PID_FILE.write_text(str(process.pid))
    return process.pid


def _fetch_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def _ai_service_running() -> bool:
    try:
        pid = int(AI_SERVICE_PID_FILE.read_text().strip())
        os.kill(pid, 0)  # 只探测存在性，不发信号
        return True
    except (OSError, ValueError):
        return False


def _wait_for_stream_metrics(timeout: int, expect_weights: str = "") -> Dict:
    """等 AI 服务真正上报推流耗时。

    关键前提：后端 /api/v1/metrics 是「最后一次推送的快照」，旧进程的快照会
    留在内存里。所以必须要求快照里的 weights == 本次期待的模型文件名，
    否则就会拿着**上一个模型**的数据填表（这个坑真踩过：.env 换成 base.onnx，
    读到的却是 pose 服务的快照）。
    """
    deadline = time.time() + timeout
    best: Dict = {}
    seen: set = set()
    while time.time() < deadline:
        try:
            metrics = _fetch_json(f"{BACKEND_URL}/api/v1/metrics")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(3)
            continue
        reported = str(metrics.get("weights", ""))
        if reported and reported not in seen:
            seen.add(reported)
            print(f"    [stream] 快照上报的权重：{reported}")
        if expect_weights and os.path.basename(reported) != expect_weights:
            # 快照还是上一个进程/上一个模型的，继续等
            time.sleep(3)
            continue
        cameras = metrics.get("cameras") or {}
        if cameras:
            best = metrics
            # 至少两台摄像头测到推流耗时，才认为数据可用
            ready = [
                item for item in cameras.values()
                if (item.get("push") or {}).get("ready_ms") is not None
            ]
            if len(ready) >= 2:
                return metrics
        time.sleep(3)
    if expect_weights and os.path.basename(str(best.get("weights", ""))) != expect_weights:
        print(
            f"  ⚠️ 一直没等到 {expect_weights} 自己的快照（看到的是 "
            f"{best.get('weights') or '无'}）：新服务可能没起来，看 logs/ai-service.log"
        )
    return best


def bench_stream(model_path: Path, variant, args) -> Dict:
    """把 .env 临时指向该模型 → 重启 → 读真实指标 → 恢复原配置。"""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    original_env = ENV_FILE.read_text(encoding="utf-8")
    ENV_BACKUP.write_text(original_env, encoding="utf-8")

    lines = original_env.splitlines()
    lines = _env_set(lines, "INFERENCE_BACKEND", "auto")
    lines = _env_set(lines, "YOLO_WEIGHTS", f"models/{model_path.name}")
    if variant.kpt_shape:
        lines = _env_set(lines, "ONNX_KPT_SHAPE", f"{variant.kpt_shape[0]},{variant.kpt_shape[1]}")
    lines = _env_set(lines, "ONNX_PROVIDERS", args.providers)
    lines = _env_set(lines, "ONNX_NUM_THREADS", str(args.threads))
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result: Dict = {}
    try:
        print(f"  [stream] 已把 ai-service 切到 models/{model_path.name}，正在重启…")
        _restart_ai_service()
        metrics = _wait_for_stream_metrics(args.stream_timeout, model_path.name)
        cameras = metrics.get("cameras") or {}
        if not cameras:
            print("  ⚠️ 等不到 AI 服务的指标（服务没起来？看 logs/ai-service.log）")
            return {}

        ready_ms = []
        infer_avg = []
        infer_p50 = []
        infer_p95 = []
        for camera_id, item in cameras.items():
            push = item.get("push") or {}
            if push.get("ready_ms") is not None:
                ready_ms.append(float(push["ready_ms"]))
            inference = item.get("inference") or {}
            total = inference.get("total_ms") or {}
            # 服务上报的是每路摄像头自己的统计；跨路取平均更能代表整体
            if total.get("avg"):
                infer_avg.append(float(total["avg"]))
            if total.get("p50"):
                infer_p50.append(float(total["p50"]))
            if total.get("p95"):
                infer_p95.append(float(total["p95"]))
        backend_info = metrics.get("backend_info") or {}

        def _mean(values: List[float]):
            return round(sum(values) / len(values), 2) if values else ""

        result = {
            "stream_cameras": len(cameras),
            "stream_ready_samples": len(ready_ms),
            "stream_ready_avg_ms": _mean(ready_ms),
            "stream_ready_max_ms": round(max(ready_ms), 1) if ready_ms else "",
            "stream_infer_avg_ms": _mean(infer_avg),
            "stream_infer_p50_ms": _mean(infer_p50),
            "stream_infer_p95_ms": round(max(infer_p95), 1) if infer_p95 else "",
            "stream_model": metrics.get("weights", ""),
            "stream_providers": ",".join(backend_info.get("active_providers") or []),
        }
        print(
            f"  拉流推流耗时：{len(ready_ms)} 路测到，平均 "
            f"{result['stream_ready_avg_ms']} ms / 最大 {result['stream_ready_max_ms']} ms"
        )
        print(
            f"  运行时推理耗时：平均 {result['stream_infer_avg_ms']} ms / "
            f"P50 {result['stream_infer_p50_ms']} ms（各路均值），最差一路 P95 "
            f"{result['stream_infer_p95_ms']} ms"
        )
        print(f"  服务实际加载：{result['stream_model']} | {result['stream_providers']}")
    finally:
        if args.keep_service:
            print("  [stream] --keep-service：保留当前 .env（服务继续跑该模型）")
        else:
            ENV_FILE.write_text(original_env, encoding="utf-8")
            print("  [stream] 已恢复原 .env 并重启服务")
            _restart_ai_service()
    return result

# ===========================================================================
CSV_FIELDS = [
    "time", "variant", "task", "patches", "params_m", "gflops", "onnx_mb",
    "raw_p50_ms", "raw_p95_ms", "raw_max_ms", "raw_cores_5x4fps",
    "pipeline_p50_ms", "pipeline_p95_ms", "pipeline_max_ms", "pipeline_cores_5x4fps",
    "pipeline_persons", "backend", "providers", "kpt_shape", "threads", "imgsz",
    "persons", "quality_note", "quality_kpt_count", "image",
    "stream_ready_samples", "stream_ready_avg_ms", "stream_ready_max_ms",
    "stream_infer_avg_ms", "stream_infer_p50_ms", "stream_infer_p95_ms",
    "stream_model", "stream_providers",
    "transfer", "epochs", "note",
]


def append_result(row: Dict) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    exists = RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
    print(f"\n结果已追加到：{RESULTS_CSV}")


def print_report() -> None:
    if not RESULTS_CSV.exists():
        print("还没有结果记录。先跑一个变体，例如：python run_experiment.py --variant base")
        return
    with RESULTS_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("结果文件是空的。")
        return

    header = ["variant", "task", "params_m", "gflops", "onnx_mb", "raw_p50_ms",
              "raw_p95_ms", "raw_cores_5x4fps", "pipeline_p95_ms", "pipeline_cores_5x4fps",
              "persons", "stream_ready_avg_ms", "note"]
    widths = {key: max(len(key), *(len(str(row.get(key, ""))) for row in rows)) for key in header}
    line = "  ".join(key.ljust(widths[key]) for key in header)
    print(line)
    print("-" * len(line))
    for row in rows:
        print("  ".join(str(row.get(key, "")).ljust(widths[key]) for key in header))
    print(f"\n共 {len(rows)} 条记录：{RESULTS_CSV}")
    print("提示：推理耗时只有在「同一 imgsz / 同一 threads / 同一图片」之间才可直接比较；")
    print("      拉流推流耗时主要取决于 FFmpeg 启动与 ZLMediaKit 注册，与模型关系很小，")
    print("      它的作用是确认「换模型没有把推流链路搞坏」。")


# ===========================================================================
# 主流程
# ===========================================================================
def main() -> int:
    args = parse_args()
    if args.list_variants:
        print_variants()
        return 0
    if args.report:
        print_report()
        return 0
    if not args.variant:
        print("请指定 --variant（用 --list-variants 查看可选值）", file=sys.stderr)
        return 2

    from variants import get_variant

    try:
        variant = get_variant(args.variant)
    except KeyError as error:
        print(str(error), file=sys.stderr)
        return 2

    print("=" * 72)
    print(f"变体：{variant.name}   task={variant.task}")
    print(f"结构：{variant.yaml}")
    print(f"补丁：{variant.patches or '（无）'}")
    print(f"说明：{variant.note}")
    print("=" * 72)

    epochs = args.epochs
    structural = "dw_head" in variant.patches

    # ---- ⚠️ 结构补丁与训练的关系（这是个真实存在的约束）----
    # ultralytics 训练时会用 yaml 重建模型（get_model(cfg=model.yaml)），
    # 所以**运行时打的结构补丁在训练后就没了**（实测：DW 变体训练后参数量
    # 从 2.878M 变回 3.011M，best.pt 里 cv2.0 又变回原来的 3 层）。
    # 更麻烦的是训练会按数据改 nc，头部通道数跟着变，自动重建必然错位。
    # 所以这里不假装能做到，而是给出可靠的两种做法：
    #   A. 只测耗时（推荐）：--epochs 0，结构补丁直接生效，与训练无关
    #   B. 想要"训练过的 DW"：先训原结构，再把训练好的模型转成 DW
    #      （--epochs N --convert-after-train），转换后用训练后的参数近似初始化
    convert_after_train = args.convert_after_train and structural
    if epochs > 0 and structural and not convert_after_train:
        print(
            "\n⚠️ 该变体含**结构补丁**（dw_head），而 ultralytics 训练时会用 yaml 重建模型，\n"
            "   运行时补丁会被丢弃 —— 训完再测，测到的是原结构，数字看着正常但毫无意义。\n"
            "   已自动改为不训练。两种正确做法：\n"
            "     ① 只测耗时（推荐）：直接 --epochs 0，不需要训练\n"
            "     ② 想要训练过的 DW：加 --convert-after-train，\n"
            "        先训原结构、再把训练好的模型转成 DW（转换用训练后的参数，比用预训练权重热）\n"
        )
        epochs = 0

    # ---- 构建 ----
    # 走"训练后转换"时，构建阶段不先转 DW，免得训练重建时多一层干扰
    if convert_after_train:
        from dataclasses import replace as dataclass_replace

        pre_variant = dataclass_replace(
            variant, patches=tuple(p for p in variant.patches if p != "dw_head")
        )
        model, patch_report = build_model(pre_variant)
        print("  （--convert-after-train：先按不带 DW 的结构训练，训练后再转 DW）")
    else:
        model, patch_report = build_model(variant)

    transfer_info = (
        {"copied": 0, "skipped": 0, "source": None}
        if args.no_transfer
        else transfer_weights_for(variant, model)
    )

    # ---- 可选微调 ----
    if epochs > 0:
        data_path = Path(args.data) if args.data else CHANGE_DIR / "data" / "annotations" / "data.yaml"
        if not data_path.exists():
            print(f"⚠️ 找不到训练数据 {data_path}，跳过微调（只测耗时不需要训练）")
            epochs = 0
        else:
            print(f"\n微调 {epochs} 轮（数据 {data_path}）…")
            model.train(
                data=str(data_path), epochs=epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device or None, project=str(AI_SERVICE_DIR / "runs" / "experiments"),
                name=variant.name, exist_ok=True, plots=False, val=False, verbose=False,
            )
            best = AI_SERVICE_DIR / "runs" / "experiments" / variant.name / "weights" / "best.pt"
            if best.exists():
                from ultralytics import YOLO

                model = YOLO(str(best))
                print(f"  已加载微调结果：{best}")

    # ---- 训练后转 DW（用训练后的参数近似转换，比用预训练权重热）----
    if convert_after_train:
        from variants import apply_patches

        print("\n把训练好的模型转成 DW 检测头（近似转换）…")
        before = sum(p.numel() for p in model.model.parameters())
        # 传 model.model（DetectionModel）而不是 model.model.model（Sequential）：
        # 两者都支持，但不一致时会很难看出传错了（曾经因此静默什么都没做）
        apply_patches(model.model, ("dw_head",))
        after = sum(p.numel() for p in model.model.parameters())
        delta = (before - after) / 1e6
        print(f"  转换后参数量 {after / 1e6:.3f} M（减少了 {delta:.3f} M）")
        if abs(delta) < 0.001:
            raise RuntimeError("DW 转换没有改变参数量，说明补丁没生效 —— 中止，避免测错对象")


    # ---- 导出 ----
    onnx_path: Optional[Path] = None
    if args.export == "onnx":
        print("\n导出 ONNX…")
        onnx_path = export_onnx(model, variant, args.imgsz)

    # ---- 结构统计 ----
    params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3)
    gflops = ""
    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = round(float(get_flops(model.model, args.imgsz)), 2)
        print(f"  参数量 {params_m} M | GFLOPs {gflops}")
    except Exception:  # noqa: BLE001 - thop 缺失等不影响主流程
        print(f"  参数量 {params_m} M（GFLOPs 计算失败，跳过）")

    row: Dict = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "variant": variant.name,
        "task": variant.task,
        "patches": "+".join(variant.patches) or "-",
        "params_m": params_m,
        "gflops": gflops,
        "onnx_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2) if onnx_path else "",
        "kpt_shape": f"{variant.kpt_shape[0]}x{variant.kpt_shape[1]}" if variant.kpt_shape else "",
        "threads": args.threads,
        "imgsz": args.imgsz,
        "transfer": json.dumps(transfer_info, ensure_ascii=False),
        "epochs": epochs,
        "note": variant.note,
    }

    # ---- ① 推理耗时（纯网络 + 项目管线 + 识别效果）----
    if args.bench_infer:
        if args.bench_stream:
            # 关键：离线基准必须在**没有别的进程抢 CPU** 时测，否则数字会翻好几倍
            # （实测：AI 服务在跑时 base 的纯网络耗时 174ms，停掉服务后 ~39ms）。
            # 带 --bench-stream 时反正后面要重启服务，这里先停干净。
            print("\n[准备] 先停掉 AI 服务，让离线基准在空闲机器上测（避免 CPU 抢占）")
            _stop_ai_service()
        image_path = pick_bench_image(args.bench_image)
        print("\n① 纯网络耗时（onnxruntime，不含解码，结构对比看这个）")
        if onnx_path is not None:
            row.update(bench_raw_onnx(onnx_path, args))
        else:
            print("  ⚠️ 未导出 ONNX（--export none），跳过纯网络耗时")

        if image_path is not None:
            print("\n② 识别效果（同一张图，ultralytics 直接预测）")
            row["image"] = image_path.name
            row.update(bench_quality(model, image_path, args))

        print("\n③ 项目管线耗时（含 letterbox/解码/NMS）")
        if onnx_path is not None:
            row.update(bench_infer(onnx_path, variant, args))
        else:
            print("  ⚠️ 未导出 ONNX，跳过管线耗时")

    # ---- ④ 拉流/推流耗时（实测 ai-service 上报的指标）----
    if args.bench_stream:
        if onnx_path is None:
            print("\n⚠️ --bench-stream 需要 ONNX（服务里跑的就是 ONNX），已跳过")
        else:
            print("\n④ 拉流推流耗时（临时切换 ai-service，结束后自动恢复原配置）")
            row.update(bench_stream(onnx_path, variant, args))

    append_result(row)
    print_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
