"""量化产物生成：fp16 ONNX / INT8 ONNX（动态、静态）/ TensorRT 引擎。

============================================================================
这个脚本和 run_quant_experiment.py 的关系
============================================================================
    量化（本脚本）—— 产出文件
    测试（run_quant_experiment.py）—— 测这些文件
两者分开：测试台不需要知道模型是怎么量化出来的，量化脚本也不负责打分。
你完全可以手工量化好后直接丢进 models/change/，测试台会自动发现。

============================================================================
三条量化路线，各自怎么选
============================================================================
    fp16          —— 最简单，体积减半，几乎不掉精度；
                     GPU 上提速明显（TensorRT 实测 fp32 引擎 1.33ms → fp16 引擎 0.47ms），
                     **CPU 上没有收益**（CPU 基本不原生算 fp16，实测与 fp32 持平）。
    INT8 动态      —— 只量化权重，不需要校准数据，一行代码；体积最小之一。
    INT8 静态(QDQ) —— 需要校准数据（本项目的 calib.npz），精度通常更稳，
                     但**校准集不能和评测集重合**，否则精度会被测虚高。

⚠️ 两个实测踩过的坑（都在代码里处理了）：
1. `onnxconverter_common.convert_float_to_float16(keep_io_types=True)` 在本模型上
   会产出**非法图**（Resize 节点类型不匹配，onnxruntime 直接加载失败）。
   正解是用 `onnxruntime.transformers.float16.convert_float_to_float16`。
2. 校准数据读取器必须吐出**带 batch 维**的数组（(1,3,640,640)）。
   喂 (3,640,640) 会报 `Invalid rank for input: images Got: 3 Expected: 4`。

============================================================================
TensorRT 11 的重要变化（决定了引擎怎么建）
============================================================================
`/usr/bin/trtexec` **没有** `--fp16` / `--int8` / `--calib` 参数了
（`--stronglyTyped` 已废弃并成为默认）。精度由 **ONNX 图里的张量类型**决定：
    用 fp16 ONNX 建 → fp16 引擎
    用 QDQ INT8 ONNX 建 → INT8 引擎
    用 fp32 ONNX 建 → fp32 引擎（加 --noTF32 才是真 fp32，默认开 TF32）
所以本脚本建引擎时，会先确认源 ONNX 的精度，而不是靠命令行开关。

用法：
    cd ai-service/change
    python quant_export.py --list-modes
    python quant_export.py --mode fp16                 # 生成 fp16（I/O 保持 float32）
    python quant_export.py --mode int8-static          # 用 calib.npz 做 INT8 静态量化
    python quant_export.py --mode int8-dynamic
    python quant_export.py --mode engine --engine-source quant/yolov8n-pose_fp16_io-fp32.onnx
    python quant_export.py --all                       # 一次全做
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from _paths import AI_SERVICE_DIR, CHANGE_DIR, PROJECT_ROOT

DEFAULT_SOURCE = AI_SERVICE_DIR / "models" / "change" / "yolov8n-pose.onnx"
DEFAULT_CALIB = AI_SERVICE_DIR / "models" / "change" / "calib.npz"
DEFAULT_OUTPUT_DIR = AI_SERVICE_DIR / "models" / "change" / "quant"


def trtexec_path() -> str:
    """定位 trtexec（与 quant_speed.find_trtexec 共用同一套优先级）。

    开发机是 /usr/bin/trtexec，Jetson（JetPack 5.x）是 /usr/src/tensorrt/bin/trtexec。
    可用 `export TRTEXEC=/path/to/trtexec` 强制指定。
    """
    try:
        from quant_speed import find_trtexec
    except ImportError:  # 只把本文件拷到别的目录单跑时的兜底
        return os.environ.get("TRTEXEC", "").strip() or "/usr/bin/trtexec"
    return find_trtexec()


TRTEXEC = trtexec_path()

MODES = ("fp16", "fp16-fp16io", "int8-static", "int8-dynamic", "engine")


# ---------------------------------------------------------------------------
# 校验：量化产物必须能被 onnxruntime 真正加载
# ---------------------------------------------------------------------------
def validate_onnx(path: Path, imgsz: int = 640) -> bool:
    """加载并跑一次。产出一个加载不了的模型是最糟的结果，必须当场发现。"""
    import numpy as np
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        session_input = session.get_inputs()[0]
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in session_input.shape]
        shape[1] = 3
        shape[-1] = shape[-2] = imgsz
        dtype = np.float16 if "float16" in session_input.type else np.float32
        output = session.run(None, {session_input.name: np.zeros(shape, dtype=dtype)})[0]
    except Exception as error:  # noqa: BLE001
        print(f"  ❌ 校验失败，产物不可用（不要用它）：{type(error).__name__}: {error}")
        return False
    print(f"  ✅ 校验通过：输出 {tuple(output.shape)}，输入类型 {session_input.type}")
    return True


# ---------------------------------------------------------------------------
# fp16
# ---------------------------------------------------------------------------
def export_fp16(source: Path, output_dir: Path, *, keep_io_types: bool = True,
                verbose: bool = True) -> Optional[Path]:
    """权重转 fp16。

    keep_io_types=True —— 入口/出口仍是 float32，**可被项目后端直接加载**
                          （onnx_backend 固定喂 float32，这一步很关键）。
    keep_io_types=False —— 真 fp16 I/O，体积一样，但项目后端会拒绝这个文件；
                          只适合当你确定推理侧会自己转 dtype 时用。
    """
    import onnx

    from onnxruntime.transformers.float16 import convert_float_to_float16

    suffix = "fp16_io-fp32" if keep_io_types else "fp16_io-fp16"
    target = output_dir / f"{source.stem}_{suffix}.onnx"
    if verbose:
        print(f"[fp16] {source.name} → {target.name}（keep_io_types={keep_io_types}）")

    model = onnx.load(str(source))
    started = time.perf_counter()
    converted = convert_float_to_float16(model, keep_io_types=keep_io_types)
    onnx.save(converted, str(target))
    if verbose:
        print(f"  转换耗时 {time.perf_counter() - started:.1f}s，"
              f"体积 {target.stat().st_size / 1024 / 1024:.2f} MB")
    if not validate_onnx(target):
        return None
    if not keep_io_types:
        print("  ⚠️ 该文件 I/O 是 float16，项目 onnx_backend 喂 float32 会被拒（已记录在 pipeline_compatible 列）")
    return target


# ---------------------------------------------------------------------------
# INT8
# ---------------------------------------------------------------------------
class NpzCalibrationReader:
    """从 calib.npz 读校准数据。

    ⚠️ 必须按 batch 维切片：onnxruntime 的校准会话是按整批喂的，
    喂 (3,640,640) 会报 `Invalid rank for input: images Got: 3 Expected: 4`。
    """

    def __init__(self, npz_path: Path, key: str = "images", limit: int = 100,
                 input_names: Optional[List[str]] = None) -> None:
        import numpy as np

        payload = np.load(str(npz_path))
        if key not in payload:
            raise KeyError(f"{npz_path.name} 里没有 {key!r}，实际有：{list(payload.keys())}")
        self.data = payload[key][:limit].astype(np.float32)
        self.input_names = input_names or ["images"]
        self.index = 0

    def get_next(self):
        if self.index >= len(self.data):
            return None
        batch = self.data[self.index:self.index + 1]
        self.index += 1
        return {name: batch for name in self.input_names}


# 检测/姿态头的节点名前缀。实测：不排除时分数分支会被 INT8 打坏（检出直接归零），
# 所以 int8-static 默认排除它（用 --no-exclude-head 可关掉，用于复现这个现象）。
HEAD_NODE_PREFIXES = ("model.22", "/model.22/")


def _head_node_names(model) -> List[str]:
    return [node.name for node in model.graph.node
            if any(node.name.startswith(prefix) for prefix in HEAD_NODE_PREFIXES)]


def export_int8_static(source: Path, output_dir: Path, calib_npz: Path, *,
                       limit: int = 100, key: str = "images", exclude_head: bool = True,
                       quantize_bias: bool = False, act_symmetric: bool = True,
                       verbose: bool = True) -> Optional[Path]:
    """INT8 静态量化（QDQ 格式，用 calib.npz 校准）。

    ⚠️ 为什么默认排除 Pose 头（exclude_head=True）：
       本项目实测，默认参数的静态量化会把**分数分支**打坏 ——
       输出里分数行全为 0，检出从 81 人变成 **0 人**（模型看着能跑，实际全废）。
       已试过的无效救命手段：per_channel=True、ActivationSymmetric、
       QOperator 格式、ORT 官方的 quant_pre_process —— 都仍然是 0 检出。
       把 Pose 头整个排除（保持 fp32）后恢复为 68/81 检出、OKS@0.5 90.9%、
       睡岗判定一致 90.9%，但体积/速度收益也随之变小。
       想要“体积最小”就得接受“检不出人”，这个取舍必须显式决定，不能默默发生。

    ⚠️ 两个“ORT 默认，但 TensorRT 不接受”的坑（JetPack 5.x / TRT 8.5 上建引擎必踩）：
       ① 激活必须**对称**（zero_point = 0）。
          ORT 默认 activation_type=QUInt8 是非对称的，TRT 的 GPU 路径会直接报：
             Assertion failed: shiftIsAllZero(zeroPoint): Non-zero zero point is not supported
          所以这里用 QInt8 + ActivationSymmetric=True。
       ② **bias 不能被量化**（保持 fp32）。
          ORT 默认（QuantizeBias=True）把 Conv 的 bias 量化成 int32，图里变成
             bias(int32 initializer) → DequantizeLinear → Conv.bias
          而 TRT 8.5 只允许“激活张量”作为这种独立 DQ 的输入，报：
             Invalid Node - model.0.conv.bias_DequantizeLinear:
             only activation types allowed as input to this layer.
          （这两条也正是 TensorRT 官方 QDQ 指南对量化图的硬要求。）
       开发机实测：修正后 TRT 11 建 INT8 引擎 18s / 9.55MB；板上 TRT 8.5 同参数。

    ⚠️ 校准集与评测集重合会让精度虚高 —— calib.npz 取自 output3 的前 100 帧，
       评测时请用 `--image-start` 跳过它们。
    """
    import onnx

    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    suffix = "int8_static_exclHead" if exclude_head else "int8_static"
    target = output_dir / f"{source.stem}_{suffix}.onnx"
    if verbose:
        print(f"[int8-static] {source.name} + {calib_npz.name}(前 {limit} 张) → {target.name}"
              f"{'（排除 Pose 头）' if exclude_head else '（保留头部量化）'}")
        print(f"  激活 {'对称 QInt8（TRT 可接受）' if act_symmetric else '非对称 QUInt8'}"
              f"，bias {'保持 fp32' if not quantize_bias else '也量化（TRT 8.5 会拒绝）'}")

    model = onnx.load(str(source))
    input_names = [item.name for item in model.graph.input]
    reader = NpzCalibrationReader(calib_npz, key=key, limit=limit, input_names=input_names)

    excluded = _head_node_names(model) if exclude_head else []
    if exclude_head:
        if not excluded:
            print("  ⚠️ 没匹配到 Pose 头节点（模型结构不同？）—— 本次实际是“不排除”，小心精度")
        else:
            print(f"  已排除 {len(excluded)} 个头部节点（分数/框/关键点三条分支保持 fp32）")

    started = time.perf_counter()
    quantize_static(
        str(source), str(target), reader, quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8 if act_symmetric else QuantType.QUInt8,
        weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=excluded,
        extra_options={"ActivationSymmetric": bool(act_symmetric),
                       "QuantizeBias": bool(quantize_bias)})
    if verbose:
        print(f"  量化耗时 {time.perf_counter() - started:.1f}s，"
              f"体积 {target.stat().st_size / 1024 / 1024:.2f} MB")
    return target if validate_onnx(target) else None


def export_int8_dynamic(source: Path, output_dir: Path, *, verbose: bool = True) -> Optional[Path]:
    """INT8 动态量化（只量化权重，不需要校准数据）。"""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target = output_dir / f"{source.stem}_int8_dynamic.onnx"
    if verbose:
        print(f"[int8-dynamic] {source.name} → {target.name}")
    started = time.perf_counter()
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
    if verbose:
        print(f"  量化耗时 {time.perf_counter() - started:.1f}s，"
              f"体积 {target.stat().st_size / 1024 / 1024:.2f} MB")
    return target if validate_onnx(target) else None


# ---------------------------------------------------------------------------
# TensorRT 引擎
# ---------------------------------------------------------------------------
def onnx_input_dtype(path: Path) -> str:
    import onnx

    model = onnx.load(str(path))
    elem_type = model.graph.input[0].type.tensor_type.elem_type
    return {1: "float32", 10: "float16"}.get(elem_type, f"elem_type={elem_type}")


def export_engine(source_onnx: Path, output_dir: Path, *, name_suffix: str = "",
                  output_name: str = "", precision: str = "", no_tf32: bool = False,
                  workspace_mib: int = 0, trtexec: str = "",
                  extra_flags: Sequence[str] = (), verbose: bool = True) -> Optional[Path]:
    """用 trtexec 从 ONNX 建引擎。

    精度怎么定，取决于 trtexec 的大版本 —— 这两套语义不能混：
        TRT 10/11（开发机）：没有 `--fp16`/`--int8` 开关，精度由图内张量类型决定
                             fp16 ONNX → fp16 引擎；QDQ INT8 ONNX → INT8 引擎
        TRT 8.x（JetPack 5.x / Xavier）：靠命令行开关 `--fp16` / `--int8`，
                             且**引擎 I/O 仍是 float32**（正好是项目后端要的形态）
    所以 `precision` 在 TRT 8.x 上是必需的，在 10+ 上只用来命名产物；
    留空时沿用旧行为（按源 ONNX 的输入 dtype 推断）。
    """
    from quant_speed import trt_major_version, trtexec_workspace_flag

    executable = trtexec or TRTEXEC
    if not Path(executable).exists():
        print(f"  ❌ 找不到 {executable}（TensorRT 引擎只能在装了 TensorRT 的机器上建；"
              f"可用 TRTEXEC=/path/to/trtexec 指定）")
        return None

    dtype = onnx_input_dtype(source_onnx)
    spec = precision or ("fp16" if dtype == "float16" else "fp32")
    suffix = name_suffix or spec
    stem = source_onnx.stem.replace("_io-fp32", "").replace("_io-fp16", "")
    target = output_dir / (output_name or f"{stem}_{suffix}.engine")
    major = trt_major_version(executable)
    if verbose:
        print(f"[engine] {source_onnx.name}（输入 {dtype}）→ {target.name}"
              f"  [trtexec TRT {major or '?'}，目标精度 {spec}]")

    command = [
        executable,
        f"--onnx={source_onnx}",
        f"--saveEngine={target}",
        f"--timingCacheFile={output_dir / 'timing.cache'}",
    ]
    if major and major <= 9:
        # TRT 8/9：精度靠开关（这也是 JetPack 5.x 上唯一的正确做法）
        if spec == "fp16":
            command.append("--fp16")
        elif spec == "int8":
            command.append("--int8")
        elif spec != "fp32":
            print(f"  ⚠️ TRT {major} 不认识精度 {spec!r}，按 fp32 处理")
    command.extend(trtexec_workspace_flag(major, workspace_mib))
    if no_tf32:
        command.append("--noTF32")
    if extra_flags:
        # 逃生口：某些平台上同一张 QDQ 图需要额外开关才能找到内核
        # （例如 Xavier 上走 DLA：--useDLACore=0 --allowGPUFallback）
        command.extend(extra_flags)
        if verbose:
            print(f"  额外参数：{' '.join(extra_flags)}")
    started = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True, timeout=7200, check=False)
    output = process.stdout + process.stderr
    # 判据用「引擎文件是否真的落盘」而不是 grep 'PASSED'：
    # 各家 trtexec 的成功输出格式一直在变，而没建成是绝不会写出文件的。
    if not target.exists() or "FAILED" in output:
        tail = "\n".join(output.strip().splitlines()[-10:])
        print(f"  ❌ 建引擎失败（退出码 {process.returncode}）：\n{tail}")
        return None
    if verbose:
        print(f"  构建耗时 {time.perf_counter() - started:.0f}s，"
              f"体积 {target.stat().st_size / 1024 / 1024:.2f} MB")
        print("  ⚠️ 引擎与 GPU 型号 / TensorRT 版本强绑定，换机器必须重建")
    return target


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="量化产物生成：fp16 / INT8 / TensorRT 引擎",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="源 ONNX（默认 fp32 的 yolov8n-pose.onnx）")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--calib-npz", default=str(DEFAULT_CALIB))
    parser.add_argument("--calib-key", default="images", help="calib.npz 里的数组键名")
    parser.add_argument("--calib-limit", type=int, default=100, help="校准用多少张（越多样越慢、通常越准）")
    parser.add_argument("--exclude-head", dest="exclude_head", action="store_true", default=True,
                        help="INT8 静态量化时排除 Pose 头（默认开；实测不排除会检出归零）")
    parser.add_argument("--no-exclude-head", dest="exclude_head", action="store_false",
                        help="连 Pose 头一起量化（体积最小，但实测检出为 0 —— 仅用于复现该现象）")
    parser.add_argument("--quantize-bias", dest="quantize_bias", action="store_true",
                        default=False,
                        help="连 Conv 的 bias 一起量化（ORT 默认行为）。⚠️ TensorRT 8.5（JetPack 5.x）"
                             "会拒绝这个图，仅在确定不在板上建引擎时才用")
    parser.add_argument("--asymmetric-activations", dest="act_symmetric", action="store_false",
                        default=True,
                        help="激活用非对称 uint8（ORT 默认行为）。⚠️ TensorRT 只接受对称量化"
                             "（zero_point=0），所以默认是 QInt8 对称；仅纯 onnxruntime 推理时才关")
    parser.add_argument("--mode", choices=MODES, help="只做一种")
    parser.add_argument("--all", action="store_true", help="fp16 + int8 静态 + int8 动态")
    parser.add_argument("--engine-source", default="", help="建引擎用的 ONNX（默认用刚生成的 fp16）")
    parser.add_argument("--no-tf32", action="store_true", help="建 fp32 引擎时禁用 TF32（真 fp32）")
    parser.add_argument("--list-modes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_modes:
        print("可用模式：")
        print("  fp16          权重 fp16、I/O 保持 float32（项目后端可直接用，推荐）")
        print("  fp16-fp16io   权重 fp16、I/O 也是 float16（项目后端会拒绝，仅用于特定推理侧）")
        print("  int8-static   INT8 静态量化（QDQ，需要 calib.npz 校准；默认排除 Pose 头）")
        print("  int8-dynamic  INT8 动态量化（只量化权重，不需要校准）")
        print("  engine        用 trtexec 建 TensorRT 引擎（精度取自源 ONNX 的张量类型）")
        return 0
    if not args.mode and not args.all:
        print("请指定 --mode 或 --all（用 --list-modes 看可选值）", file=sys.stderr)
        return 2

    source = Path(args.source)
    if not source.is_file():
        print(f"找不到源模型 {source}", file=sys.stderr)
        return 1
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    modes = ("fp16", "int8-static", "int8-dynamic") if args.all else (args.mode,)

    produced: Dict[str, Path] = {}
    for mode in modes:
        print("=" * 72)
        if mode == "fp16":
            path = export_fp16(source, output_dir, keep_io_types=True)
        elif mode == "fp16-fp16io":
            path = export_fp16(source, output_dir, keep_io_types=False)
        elif mode == "int8-static":
            path = export_int8_static(source, output_dir, Path(args.calib_npz),
                                      limit=args.calib_limit, key=args.calib_key,
                                      exclude_head=args.exclude_head,
                                      quantize_bias=args.quantize_bias,
                                      act_symmetric=args.act_symmetric)
        elif mode == "int8-dynamic":
            path = export_int8_dynamic(source, output_dir)
        elif mode == "engine":
            engine_source = Path(args.engine_source) if args.engine_source else (
                produced.get("fp16") or (output_dir / f"{source.stem}_fp16_io-fp32.onnx"))
            if not Path(engine_source).is_file():
                print(f"找不到建引擎用的 ONNX：{engine_source}")
                path = None
            else:
                path = export_engine(Path(engine_source), output_dir, no_tf32=args.no_tf32)
        else:
            path = None
        if path is not None:
            produced[mode] = path

    print("=" * 72)
    print("产出：")
    for mode, path in produced.items():
        print(f"  {mode:14s} {path}  ({path.stat().st_size / 1024 / 1024:.2f} MB)")
    print()
    print("下一步：cd ai-service/change && python run_quant_experiment.py --list")
    print("        （新文件会被自动发现；也可以在 quant_targets.py 里显式登记以写清说明）")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    raise SystemExit(main())
