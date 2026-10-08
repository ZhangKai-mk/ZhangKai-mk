"""量化模型测试台 —— 测速：onnxruntime（CPU/GPU）与 TensorRT 引擎。

============================================================================
为什么速度这一项必须分「口径」说，否则数字一定会被误读
============================================================================
同一个模型，在不同口径下能差 30 倍。本项目统一到三个口径：

    ① ort_raw   —— onnxruntime `session.run` 单帧耗时，不含 letterbox/解码/NMS
                   fp32 / fp16 / INT8 ONNX 都在这里比（同设备同线程，可比）
    ② engine    —— TensorRT 引擎耗时，GPU 上跑，trtexec 逐次统计
                   fp32 引擎 vs fp16 引擎 之间可比；**不能**与 ① 横比（设备不同）
    ③ pytorch   —— ultralytics 推理耗时（含它自己的前后处理）
                   只作参照，不能与 ① 横比

本模块只负责测量与口径标注，不替你下结论：拿 ① 的 45ms 去比 ② 的 0.6ms
说"量化提速 75 倍"是错的，那是 CPU 与 GPU 的差别，不是量化的功劳。

============================================================================
两个实测踩过的坑（都在代码里处理了）
============================================================================
1. **fp16 ONNX 的输入张量是 float16**，直接喂 float32 会报
   `Unexpected input data type`。这里按模型声明的输入类型自动转换。
2. **测 CPU 耗时前必须停掉抢核的进程**（本项目实测：AI 服务在跑时某模型
   128ms，停掉后 33ms，差 4 倍）。所以测量前会检查 AI 服务是否在跑并警告。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 路径基准：统一从 _paths.py 取
# ---------------------------------------------------------------------------
# 本目录与 ai-service/ 的布局差异（兄弟目录 / 扁平 / 环境变量指定）只在 _paths.py
# 里处理一处。这里用直接 import：无论是以脚本方式跑还是被 jetson_bench 导入，
# 本目录都在 sys.path[0] 上。
from _paths import AI_SERVICE_DIR, CHANGE_DIR, PROJECT_ROOT

AI_SERVICE_PID_FILE = PROJECT_ROOT / "logs" / "ai-service.pid"


# ---------------------------------------------------------------------------
# trtexec 定位与版本探测
# ---------------------------------------------------------------------------
# 为什么不能写死路径：开发机（x86 + 官方 TensorRT 包）在 /usr/bin/trtexec，
# 而 Jetson（JetPack 5.x，Xavier 系列）自带的那套在 /usr/src/tensorrt/bin/trtexec。
# 写死任一个都会在另一台机器上“找不到 trtexec”，而且报错发生在建/测引擎的最后
# 一步 —— 前面所有量化都白做了。所以统一按下面的优先级探测。
def find_trtexec() -> str:
    """定位 trtexec 可执行文件。

    优先级：环境变量 `TRTEXEC` > JetPack 路径 > 系统路径 > PATH。
    显式指定会原样采用（路径错了会在调用时报错，不会静默换用另一个 ——
    免得“以为在用板上的 TRT 8.5，其实用的是别的版本”）。
    """
    override = os.environ.get("TRTEXEC", "").strip()
    if override:
        return override
    for candidate in ("/usr/src/tensorrt/bin/trtexec",   # JetPack（Xavier / Orin）
                      "/usr/bin/trtexec",                # 官方 TensorRT 包
                      shutil.which("trtexec") or ""):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return "/usr/bin/trtexec"


TRTEXEC = find_trtexec()


@lru_cache(maxsize=8)
def trtexec_banner(trtexec: str = "") -> str:
    """跑一次 `trtexec --version`，返回 stdout+stderr（拿不到返回空串）。按路径缓存。"""
    try:
        process = subprocess.run([trtexec or TRTEXEC, "--version"], capture_output=True,
                                 text=True, timeout=60, check=False)
    except Exception:  # noqa: BLE001 - 探测失败不该让整个流程挂掉
        return ""
    return process.stdout + process.stderr


def _major_from_version_token(token: str) -> int:
    """把 trtexec 打印的版本串归一成大版本号。

    trtexec 的版本串有两种写法，都要认：
        带点：`TensorRT version: 8.5.2`                 → 8
        紧凑：`[TensorRT v8502]` / `[TensorRT v110200]` → 8 / 11
    """
    if "." in token:
        return int(token.split(".")[0])
    digits = token.strip()
    if len(digits) <= 4:
        return int(digits[0])          # 8502 → 8
    return int(digits[:2])             # 110200 → 11


def trt_major_version(trtexec: str = "") -> int:
    """TensorRT 大版本号（8 / 9 / 10 / 11）；探测不到返回 0。

    为什么必须先问清楚：TRT 8.x 与 10/11 的 trtexec **命令行语义完全不同** ——
        TRT 8.x（JetPack 5.x）：精度由 `--fp16` / `--int8` 开关决定，
                                 且引擎 I/O 仍是 float32；
        TRT 10/11（开发机）：`--fp16`/`--int8` 已被移除，精度由图内张量类型决定。
    同一份脚本要同时能在开发机和 Jetson 上跑，就必须先判版本再决定加哪些参数。

    可用环境变量 `TRT_MAJOR=8` 手动覆盖（探测不准时的逃生口）。
    """
    override = os.environ.get("TRT_MAJOR", "").strip()
    if override.isdigit():
        return int(override)
    banner = trtexec_banner(trtexec or TRTEXEC)
    for token in re.findall(r"TensorRT[^\d\n]{0,24}?(\d+(?:\.\d+)*)", banner):
        try:
            return _major_from_version_token(token)
        except (ValueError, IndexError):
            continue
    return 0


def trtexec_workspace_flag(major: int, workspace_mib: int) -> List[str]:
    """工作区参数的写法也随大版本变了（8/9 是 --workspace，10+ 是 --memPoolSize）。"""
    if workspace_mib <= 0:
        return []
    if major and major <= 9:
        return [f"--workspace={workspace_mib}"]
    return [f"--memPoolSize=workspace:{workspace_mib}MiB"]

# 部署口径：5 路摄像头 × 4fps
DEPLOY_CAMERAS = 5
DEPLOY_FPS = 4


# ---------------------------------------------------------------------------
# 公共小工具
# ---------------------------------------------------------------------------
def cores_for_deploy(p95_ms: float, cameras: int = DEPLOY_CAMERAS, fps: int = DEPLOY_FPS) -> float:
    """把单帧 P95 换算成 5 路×4fps 需要占用的核数（本项目既有的容量换算口径）。"""
    return round(p95_ms * cameras * fps / 1000, 2)


def percentile_summary(samples: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(samples, dtype=np.float64)
    return {
        "mean": round(float(array.mean()), 3),
        "p50": round(float(np.percentile(array, 50)), 3),
        "p95": round(float(np.percentile(array, 95)), 3),
        "max": round(float(array.max()), 3),
        "min": round(float(array.min()), 3),
    }


def busy_warning() -> str:
    """检查是否会因为别的进程抢资源而测不准。返回一句提示（可能为空）。"""
    notes: List[str] = []
    try:
        pid = int(AI_SERVICE_PID_FILE.read_text().strip())
        os.kill(pid, 0)
        notes.append(f"⚠️ ai-service 正在运行（pid {pid}），CPU 被抢 → 耗时偏高，建议先停服务")
    except (OSError, ValueError):
        pass
    try:
        load = os.getloadavg()[0]
        if load > os.cpu_count() * 0.5:
            notes.append(f"⚠️ 系统 1 分钟负载 {load:.1f}（{os.cpu_count()} 核），耗时可能偏高")
    except OSError:
        pass
    return "；".join(notes)


# ---------------------------------------------------------------------------
# ① onnxruntime
# ---------------------------------------------------------------------------
def _blob_for(session_input, imgsz: int) -> np.ndarray:
    """按模型声明的输入类型造输入张量。

    必须看 dtype 而不是一律 float32：fp16 ONNX 的输入就是 float16，
    喂错类型 onnxruntime 直接抛 InvalidArgument（实测踩过）。
    """
    shape = session_input.shape
    channels = shape[1] if len(shape) > 1 and isinstance(shape[1], int) else 3
    dtype = np.float16 if "float16" in session_input.type else np.float32
    return np.zeros((1, channels, imgsz, imgsz), dtype=dtype)


def bench_ort(
    path: Path,
    *,
    imgsz: int = 640,
    rounds: int = 30,
    warmup: int = 3,
    threads: int = 4,
    providers: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Dict:
    """onnxruntime 纯网络耗时（含会话加载耗时）。"""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    load_started = time.perf_counter()
    session = ort.InferenceSession(str(path), options, providers=list(providers) if providers else None)
    load_ms = round((time.perf_counter() - load_started) * 1000, 1)

    session_input = session.get_inputs()[0]
    blob = _blob_for(session_input, imgsz)
    session.run(None, {session_input.name: blob})          # 预热（图优化/内存分配）
    for _ in range(max(0, warmup - 1)):
        session.run(None, {session_input.name: blob})

    samples: List[float] = []
    for _ in range(rounds):
        started = time.perf_counter()
        session.run(None, {session_input.name: blob})
        samples.append((time.perf_counter() - started) * 1000)

    summary = percentile_summary(samples)
    result = {
        "lat_backend": "onnxruntime",
        "lat_device": "gpu" if any(
            tag in provider for provider in session.get_providers() for tag in ("CUDA", "Tensorrt")
        ) else "cpu",
        "lat_load_ms": load_ms,
        "lat_p50_ms": summary["p50"],
        "lat_p95_ms": summary["p95"],
        "lat_mean_ms": summary["mean"],
        "lat_max_ms": summary["max"],
        "lat_providers": ",".join(session.get_providers()),
        "lat_input_dtype": str(session_input.type),
        "lat_threads": threads,
        "lat_rounds": rounds,
        "lat_cores_5x4fps": cores_for_deploy(summary["p95"]),
    }
    if verbose:
        print(
            f"  onnxruntime[{result['lat_device']}] 纯网络 "
            f"P50 {summary['p50']} ms / P95 {summary['p95']} ms / 最大 {summary['max']} ms"
            f" | 会话加载 {load_ms} ms | 5路×4fps ≈ {result['lat_cores_5x4fps']} 核"
        )
        print(f"     providers={result['lat_providers']} threads={threads} 输入={result['lat_input_dtype']}")
    return result


def bench_pytorch(path: Path, *, imgsz: int = 640, rounds: int = 20, warmup: int = 2,
                  device: str = "", verbose: bool = True) -> Dict:
    """ultralytics 口径耗时（含它自己的 letterbox/解码/NMS）。只作参照。"""
    from ultralytics import YOLO

    model = YOLO(str(path))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    model.predict(frame, imgsz=imgsz, verbose=False, device=device or None)
    for _ in range(max(0, warmup - 1)):
        model.predict(frame, imgsz=imgsz, verbose=False, device=device or None)

    samples: List[float] = []
    for _ in range(rounds):
        started = time.perf_counter()
        model.predict(frame, imgsz=imgsz, verbose=False, device=device or None)
        samples.append((time.perf_counter() - started) * 1000)
    summary = percentile_summary(samples)
    result = {
        "lat_backend": "ultralytics/pytorch",
        "lat_device": "cuda" if _torch_cuda_available(device) else "cpu",
        "lat_load_ms": "",
        "lat_p50_ms": summary["p50"],
        "lat_p95_ms": summary["p95"],
        "lat_mean_ms": summary["mean"],
        "lat_max_ms": summary["max"],
        "lat_providers": "",
        "lat_input_dtype": "torch.float32",
        "lat_threads": "",
        "lat_rounds": rounds,
        "lat_cores_5x4fps": cores_for_deploy(summary["p95"]),
    }
    if verbose:
        print(
            f"  ultralytics[{result['lat_device']}] P50 {summary['p50']} ms / P95 {summary['p95']} ms"
            "（⚠️ 含前后处理，不能与纯网络口径横比）"
        )
    return result


def _torch_cuda_available(device: str) -> bool:
    try:
        import torch

        return bool(device.startswith("cuda") or (not device and torch.cuda.is_available()))
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# ② TensorRT 引擎（路径见 find_trtexec：开发机 /usr/bin，Jetson /usr/src/tensorrt/bin）
# ---------------------------------------------------------------------------
def trtexec_version() -> str:
    """一行可读的 trtexec/TRT 版本描述。

    必须写进结果表：同一个引擎在不同 TRT 版本下的耗时口径不一样
    （8.x 默认不开 CUDA graph、含每次 kernel 选择的开销；11 默认开），
    离开版本号，P50 这个数字是无法追溯的。
    """
    if not Path(TRTEXEC).exists():
        return "trtexec(不可用)"
    major = trt_major_version()
    return f"trtexec TRT {major}" if major else "trtexec(未知版本)"


def engine_input_dtype(target, source_onnx: Optional[Path]) -> str:
    """推断引擎输入张量的 dtype。

    TensorRT 11 是 strongly-typed：精度跟着 ONNX 图里的张量类型走，
    所以「来源 ONNX 的输入 dtype」就是引擎的输入 dtype。
    fp16 ONNX → 引擎输入 float16（blob 文件必须按 2 字节/元素写）。
    """
    if source_onnx is not None and Path(source_onnx).is_file():
        try:
            import onnx

            model = onnx.load(str(source_onnx))
            elem_type = model.graph.input[0].type.tensor_type.elem_type
            return "float16" if elem_type == 10 else "float32"
        except Exception:  # noqa: BLE001
            pass
    return "float16" if getattr(target, "precision", "") == "fp16" else "float32"


def engine_io_info(engine_path: Path, workdir: Optional[Path] = None,
                   refresh: bool = False) -> Optional[Dict]:
    """拿引擎的输入/输出张量（name/dtype/shape）。

    结果缓存在 experiments/quant_cache/ 里：每个引擎只问 trtexec 一次。
    """
    workdir = workdir or (CHANGE_DIR / "experiments" / "quant_cache")
    workdir.mkdir(parents=True, exist_ok=True)
    layer_json = workdir / f"{Path(engine_path).stem}_io.json"
    if refresh and layer_json.exists():
        layer_json.unlink()
    if not layer_json.exists():
        command = [
            TRTEXEC,
            f"--loadEngine={engine_path}",
            "--skipInference",
            f"--exportLayerInfo={layer_json}",
        ]
        try:
            subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
        except Exception:  # noqa: BLE001
            return None
    from quant_metrics import read_engine_io

    return read_engine_io(layer_json)


def bench_engine(
    engine_path: Path,
    *,
    rounds: int = 30,
    warmup: int = 10,
    workdir: Optional[Path] = None,
    layers: bool = True,
    verbose: bool = True,
) -> Dict:
    """TensorRT 引擎耗时：跑 trtexec，从 --exportTimes 的 JSON 里取逐次 latencyMs。

    为什么不用 python 的 tensorrt 包反序列化：
        本机 conda 里的 tensorrt 是 11.3，而引擎是用 /usr/bin/trtexec（11.2）建的，
        序列化版本 243 vs 244 → python 反序列化直接失败。
        trtexec 是自己版本建的引擎，加载没问题，所以统一走 trtexec。
    """
    if not Path(TRTEXEC).exists():
        return {"error": f"找不到 {TRTEXEC}"}
    workdir = workdir or (CHANGE_DIR / "experiments" / "quant_cache")
    workdir.mkdir(parents=True, exist_ok=True)
    times_json = workdir / f"{engine_path.stem}_times.json"
    layer_json = workdir / f"{engine_path.stem}_layers.json"
    for path in (times_json, layer_json):
        if path.exists():
            path.unlink()

    iterations = rounds + warmup
    command = [
        TRTEXEC,
        f"--loadEngine={engine_path}",
        f"--iterations={iterations}",
        f"--exportTimes={times_json}",
    ]
    if layers:
        command.append(f"--exportLayerInfo={layer_json}")

    started = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    wall_s = round(time.perf_counter() - started, 2)
    output = process.stdout + process.stderr

    if "PASSED" not in output:
        tail = "\n".join(output.strip().splitlines()[-8:])
        if verbose:
            print(f"  ⚠️ trtexec 失败（退出码 {process.returncode}）：\n{tail}")
        return {"error": f"trtexec 失败: {tail[-300:]}"}

    # 逐次延迟：前 warmup 次丢掉（含引擎反序列化/首次 kernel 选择）
    try:
        entries = json.loads(times_json.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        return {"error": f"读不到 --exportTimes JSON: {error}"}
    latencies = [float(item.get("latencyMs", 0.0)) for item in entries if isinstance(item, dict)]
    if len(latencies) > warmup:
        latencies = latencies[warmup:]
    if not latencies:
        return {"error": "trtexec 没给出有效延迟数据"}

    summary = percentile_summary(latencies)
    # trtexec 自己也会打印一行汇总，作为交叉校验（口径应基本一致）
    reported = re.search(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms",
                         output)
    result = {
        "lat_backend": "tensorrt/trtexec",
        "lat_device": "gpu",
        "lat_load_ms": "",
        "lat_p50_ms": summary["p50"],
        "lat_p95_ms": summary["p95"],
        "lat_mean_ms": summary["mean"],
        "lat_max_ms": summary["max"],
        "lat_min_ms": summary["min"],
        "lat_providers": trtexec_version(),
        "lat_input_dtype": "见来源ONNX",
        "lat_threads": "",
        "lat_rounds": len(latencies),
        "lat_cores_5x4fps": cores_for_deploy(summary["p95"]),
        "lat_wall_s": wall_s,
        "lat_note": "GPU kernel 口径（TRT11 默认开 CUDA graph，不含入队/H2D/D2H），不可与 CPU 口径横比",
    }
    if reported:
        result["lat_trtexec_mean_ms"] = float(reported.group(3))
    if verbose:
        print(
            f"  TensorRT 引擎 P50 {summary['p50']} ms / P95 {summary['p95']} ms / 平均 {summary['mean']} ms"
            f"（{len(latencies)} 次，已丢前 {warmup} 次预热）"
        )
        if reported:
            print(f"     trtexec 自报 mean {reported.group(3)} ms（与本表取的样本口径应一致）")
        print(f"     {result['lat_note']}")
    return result


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def measure_speed(target, *, imgsz: int = 640, rounds: int = 30, threads: int = 4,
                  providers: Optional[Sequence[str]] = None, include_pytorch: bool = True,
                  verbose: bool = True) -> Dict:
    """按 target 的类型选口径测速，并返回带口径标注的结果。"""
    path = target.resolve()
    if not path.is_file():
        return {"error": f"文件不存在: {target.path}"}

    if target.kind == "engine":
        return bench_engine(path, rounds=rounds, verbose=verbose)
    if target.kind == "pytorch":
        if not include_pytorch:
            return {}
        return bench_pytorch(path, imgsz=imgsz, rounds=max(5, rounds // 2), verbose=verbose)
    return bench_ort(path, imgsz=imgsz, rounds=rounds, threads=threads,
                     providers=providers, verbose=verbose)


def measure_speed_all(targets, **kwargs) -> Dict[str, Dict]:
    """批量测速。测 CPU 口径前会先给出抢核警告（只提示一次）。"""
    warning = busy_warning()
    if warning and kwargs.get("verbose", True):
        print(f"  {warning}")

    results: Dict[str, Dict] = {}
    for target in targets:
        if kwargs.get("verbose", True):
            print(f"[{target.name}] {target.kind}/{target.precision}")
        results[target.name] = measure_speed(target, **kwargs)
    return results
