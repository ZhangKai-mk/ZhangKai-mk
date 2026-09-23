"""量化模型测试台 —— 静态度量：体积 / 参数量 / 等效位宽 / 算力。

============================================================================
这一层回答的两个问题，很多人会答错
============================================================================
① 「参数量减少了吗？」—— **没有。**
   参数量是「模型里有几个数字」，量化改的是「每个数字占几 bit」。
   FP32 → FP16 → INT8 参数量一模一样（都是 3.157 M），变的是存储字节数。
   所以本模块同时给出：
       params_m        —— 参数个数（量化前后应当完全相同）
       weight_mb       —— 权重字节数（这才是真正变化的量）
       bits_per_param  —— 等效位宽 = 权重字节数 × 8 / 参数个数（32 → 16 → 8）

② 「算力（FLOPs）减少了吗？」—— **没有。**
   量化不改变算子数量与形状，Conv 的乘加次数完全一样（INT8 只是每个乘加更快）。
   所以「算力消耗」这一列量化前后应当相同；它变化只可能因为**结构**改了。
   本模块直接从 ONNX 图做形状推导后数乘加（MAC），不依赖 torch/thop，
   因此 INT8 QDQ 图、fp16 图都能算；同时给出算子构成明细，
   并可与 ultralytics(thop) 的结果交叉校验（两者对不上就说明有一方算错了）。

口径说明：本项目的「GFLOPs」沿用了 ultralytics 的口径（thop 的乘加数，包含
1×1 卷积），所以数值与 `run_experiment.py` 里的 GFLOPs 列可直接比较。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
CHANGE_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = CHANGE_DIR.parent

# 交叉校验用的同结构 PyTorch 权重（ONNX 的 FLOPs 应与它一致）
REFERENCE_PT = AI_SERVICE_DIR / "models" / "change" / "yolov8n-pose.pt"

# 参与「乘加」计数的算子。其它算子（激活/拼接/上采样/量化）不计入 MAC，
# 但会统计出现次数，避免"看不见的部分"被忽略。
# 注意：INT8 动态量化图里 Conv 会变成 ConvInteger、MatMul 变成 MatMulInteger，
# 静态量化(QOperator 格式)会变成 QLinearConv —— **乘加次数完全一样**，
# 漏掉它们会得出"INT8 算力为 0"这种荒唐结论（实测踩过）。
_MAC_OPS = {
    "Conv", "ConvTranspose", "MatMul", "Gemm",          # fp32 / fp16
    "ConvInteger", "MatMulInteger",                       # INT8 动态量化权重
    "QLinearConv", "QLinearMatMul",                       # INT8 静态量化
}
# 每个算子的「权重张量」是第几个输入（QLinearConv/MatMul 前面插了 scale/zero_point）
_WEIGHT_INPUT_INDEX = {
    "Conv": 1, "ConvTranspose": 1, "MatMul": 1, "Gemm": 1,
    "ConvInteger": 1, "MatMulInteger": 1,
    "QLinearConv": 3, "QLinearMatMul": 3,
}
_QUANT_PARAM_OPS = ("QuantizeLinear", "DequantizeLinear")


# ---------------------------------------------------------------------------
# 体积
# ---------------------------------------------------------------------------
def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / 1024 / 1024, 3)


# ---------------------------------------------------------------------------
# ONNX 结构信息（dtype / 通道数 / 算子构成）
# ---------------------------------------------------------------------------
@dataclass
class OnnxInfo:
    input_names: List[str] = field(default_factory=list)
    input_dtypes: List[str] = field(default_factory=list)
    input_shapes: List[List] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)
    output_dtypes: List[str] = field(default_factory=list)
    output_shapes: List[List] = field(default_factory=list)
    channels: Optional[int] = None          # 姿态模型：5 + 3K
    kpt_count: Optional[int] = None
    opset: Optional[int] = None
    op_counts: Dict[str, int] = field(default_factory=dict)
    quantize_nodes: int = 0
    params: int = 0                         # 权重参数个数（不含量化 scale/zero_point）
    weight_bytes: int = 0
    all_initializer_elements: int = 0

    @property
    def bits_per_param(self) -> Optional[float]:
        if not self.params:
            return None
        return round(self.weight_bytes * 8 / self.params, 2)

    @property
    def input_dtype(self) -> str:
        return self.input_dtypes[0] if self.input_dtypes else ""

    @property
    def output_dtype(self) -> str:
        return self.output_dtypes[0] if self.output_dtypes else ""

    @property
    def io_is_float32(self) -> bool:
        """项目 onnx_backend 只能喂 float32，这一项决定它能不能被直接加载。"""
        return self.input_dtype == "float32" and self.output_dtype == "float32"

    @property
    def is_qdq(self) -> bool:
        return self.quantize_nodes > 0

    @property
    def op_summary(self) -> str:
        return summarize_ops(self.op_counts)


def _dim_list(value_info) -> List:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.dim_value:
            dims.append(int(dim.dim_value))
        elif dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append(None)
    return dims


def _np_itemsize(elem_type: int) -> int:
    from onnx import helper

    try:
        return helper.tensor_dtype_to_np_dtype(elem_type).itemsize
    except Exception:  # noqa: BLE001 - 未知 dtype 时按 1 字节保守估计
        return 1


def _dtype_name(elem_type: int) -> str:
    """把 ONNX 的 elem_type 整数转成 numpy 风格的可读名（float32 / float16 / int8）。

    用 numpy 名字而不是 ONNX 的 'tensor(float)'，是因为项目里真正关心的问题是
    「能不能被喂 float32」——直接和 'float32' 比更不容易看错。
    """
    from onnx import helper

    try:
        # ⚠️ 用 .name 而不是 .__name__：numpy 2.x 起 dtype 实例没有 __name__
        # （`np.dtype('float32').__name__` 会抛 AttributeError，而这是个
        #  try/except 包着的路径 —— 直接吞掉异常，静默给出错误答案，极易踩坑）
        return helper.tensor_dtype_to_np_dtype(elem_type).name   # 例: 'float32'
    except Exception:  # noqa: BLE001
        return str(elem_type)


def read_onnx_info(path: Path) -> OnnxInfo:
    """读取 ONNX 的 I/O、通道数、参数量、算子构成。

    参数量的算法要点：QDQ 图里 Conv 权重旁会多出 scale / zero_point 两个
    小张量，它们是量化参数、不是模型参数。直接用「所有 initializer 元素数」
    会把这部分算进去（INT8 图虚增几百个"参数"），所以先把它们剔除。
    """
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    info = OnnxInfo()

    for value in graph.input:
        info.input_names.append(value.name)
        info.input_dtypes.append(_dtype_name(value.type.tensor_type.elem_type))
        info.input_shapes.append(_dim_list(value))
    for value in graph.output:
        info.output_names.append(value.name)
        info.output_dtypes.append(_dtype_name(value.type.tensor_type.elem_type))
        info.output_shapes.append(_dim_list(value))

    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            info.opset = int(opset.version)

    for node in graph.node:
        info.op_counts[node.op_type] = info.op_counts.get(node.op_type, 0) + 1
    info.quantize_nodes = sum(info.op_counts.get(op, 0) for op in _QUANT_PARAM_OPS)

    # ---- 找出「量化参数」张量，从参数量里剔除 ----
    quant_param_names = set()
    for node in graph.node:
        if node.op_type in _QUANT_PARAM_OPS:
            for name in list(node.input)[1:]:
                if name:
                    quant_param_names.add(name)

    for tensor in graph.initializer:
        elements = 1
        for dim in tensor.dims:
            elements *= int(dim)
        info.all_initializer_elements += elements
        lowered = tensor.name.lower()
        is_quant_param = tensor.name in quant_param_names or lowered.endswith(
            ("_scale", "_zero_point", "_zp", "scale", "zero_point")
        )
        if is_quant_param:
            continue
        info.params += elements
        info.weight_bytes += elements * _np_itemsize(tensor.data_type)

    # ---- 输出通道数 → 关键点个数（5 + 3K）----
    if info.output_shapes:
        shape = info.output_shapes[0]
        if len(shape) == 3 and isinstance(shape[1], int):
            info.channels = int(shape[1])
            if info.channels > 5 and (info.channels - 5) % 3 == 0:
                info.kpt_count = (info.channels - 5) // 3

    return info


# ---------------------------------------------------------------------------
# 算力：从 ONNX 图数乘加（不依赖 torch）
# ---------------------------------------------------------------------------
@dataclass
class FlopsResult:
    macs: int = 0
    unknown_nodes: int = 0
    counted_nodes: int = 0

    @property
    def macs_g(self) -> float:
        return round(self.macs / 1e9, 3)

    @property
    def gflops(self) -> float:
        """GFLOPs（= 2 × MAC），与 ultralytics `get_flops` 同口径。

        为什么乘 2：一个乘加是「1 次乘法 + 1 次加法」= 2 次浮点运算。
        ultralytics 表格里 yolov8n 的 8.7 GFLOPs 就是这么来的
        （MAC 数其实只有 4.4 G）。本项目既有对比表用的是它的数字，
        所以这里必须乘 2，否则两张表放在一起会差一倍，看着像算错了。
        """
        return round(self.macs * 2 / 1e9, 3)


def onnx_gflops(path: Path, imgsz: int = 640) -> FlopsResult:
    """对 ONNX 图做形状推导后统计乘加次数（MAC）。

    为什么不用 thop：thop 只吃 nn.Module，而我们要测的是**量化后的文件**
    （fp16 ONNX / INT8 QDQ ONNX），它们没有对应的 PyTorch 模块。
    形状推导拿不到的算子会计入 unknown_nodes 并在输出里提示，不静默糊过去。
    """
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(path))
    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    except Exception:  # noqa: BLE001 - 个别算子推导失败时退回原图（只会少算 unknown 个节点）
        inferred = model

    shapes: Dict[str, List] = {}
    for collection in (inferred.graph.input, inferred.graph.output, inferred.graph.value_info):
        for value in collection:
            shapes[value.name] = _dim_list(value)

    initializer_dims: Dict[str, Tuple[int, ...]] = {
        tensor.name: tuple(int(d) for d in tensor.dims) for tensor in inferred.graph.initializer
    }

    result = FlopsResult()
    for node in inferred.graph.node:
        if node.op_type not in _MAC_OPS:
            continue
        attributes = {attr.name: attr for attr in node.attribute}
        output_name = node.output[0] if node.output else ""
        out_shape = shapes.get(output_name)
        weight_name = node.input[_WEIGHT_INPUT_INDEX[node.op_type]] if len(node.input) > _WEIGHT_INPUT_INDEX[node.op_type] else ""

        if node.op_type in ("MatMul", "Gemm", "MatMulInteger", "QLinearMatMul"):
            left = shapes.get(node.input[0])
            right = shapes.get(weight_name) or initializer_dims.get(weight_name)
            if left is None or right is None:
                result.unknown_nodes += 1
                continue
            left = [int(v) for v in left]
            right = [int(v) for v in right]
            trans_b = bool(attributes["transB"].i) if "transB" in attributes else False
            out_features = right[0] if trans_b else right[-1]
            result.macs += left[-2] * left[-1] * out_features
            result.counted_nodes += 1
            continue

        # ---- Conv / ConvTranspose / ConvInteger / QLinearConv ----
        weight_dims = initializer_dims.get(weight_name)
        if weight_dims is None and weight_name in shapes:
            weight_dims = tuple(int(d) for d in shapes[weight_name])
        if out_shape is None or len(out_shape) != 4 or not all(isinstance(v, int) for v in out_shape):
            result.unknown_nodes += 1
            continue
        if weight_dims is None or len(weight_dims) != 4:
            result.unknown_nodes += 1
            continue

        _, out_channels, out_h, out_w = [int(v) for v in out_shape]
        kernel_h, kernel_w = int(weight_dims[2]), int(weight_dims[3])
        groups = int(attributes["group"].i) if "group" in attributes else 1
        # Conv 权重形状是 [out, in/group, kh, kw]；ConvTranspose 是 [in, out/group, kh, kw]
        in_channels = weight_dims[1] * groups if node.op_type != "ConvTranspose" else weight_dims[0]

        result.macs += int(out_channels) * int(out_h) * int(out_w) * kernel_h * kernel_w * int(in_channels)
        result.counted_nodes += 1
    return result


def torch_reference_gflops(weights: Path, imgsz: int = 640) -> Optional[float]:
    """用 ultralytics/thop 算同一结构的 FLOPs，用于交叉校验（可选，失败不影响主流程）。

    项目既有表格里的 GFLOPs 就是这个口径，两者一致才说明本模块没算错。
    结果缓存：算一次要几秒（要加载 torch + 建模型），而整个测试台只需要一个参考值。
    """
    if not Path(weights).is_file():
        return None
    return _torch_reference_gflops_cached(str(weights), imgsz)


@lru_cache(maxsize=4)
def _torch_reference_gflops_cached(weights: str, imgsz: int) -> Optional[float]:
    try:
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import get_flops

        model = YOLO(weights).model
        return round(float(get_flops(model, imgsz)), 3)
    except Exception:  # noqa: BLE001
        return None


def collect_static_metrics(target, imgsz: int = 640, cross_check: bool = True) -> Dict:
    """把一个目标的 ①②④⑤ 四项静态指标一次性算出来（体积/参数量/算力 + 结构）。"""
    path = target.resolve()
    metrics: Dict = {
        "size_mb": file_size_mb(path),
        "params_m": "",
        "params_total_m": "",
        "weight_mb": "",
        "bits_per_param": "",
        "gflops": "",
        "gflops_macs": "",
        "gflops_source": "",
        "gflops_note": "",
        "channels": "",
        "kpt_channels": "",
        "io_dtype_in": "",
        "io_dtype_out": "",
        "pipeline_compatible": "",
        "quantize_nodes": "",
        "op_summary": "",
    }

    if not path.is_file():
        metrics["error"] = f"文件不存在: {target.path}"
        return metrics

    # 引擎本身不含 I/O 元数据（且格式随 TRT 版本变），
    # 参数量/算力统一从「来源 ONNX」读，并在 gflops_source 里写明，避免张冠李戴。
    source = path
    if target.kind == "engine":
        candidate = Path(target.source_onnx) if target.source_onnx else None
        if candidate is not None and not candidate.is_absolute():
            candidate = target.resolve().parent / candidate.name
        if candidate is not None and candidate.is_file():
            source = candidate
            metrics["gflops_source"] = f"来源ONNX:{candidate.name}"
        else:
            metrics["gflops_source"] = "引擎内不可读（未提供来源 ONNX）"

    if source.suffix.lower() == ".onnx":
        info = read_onnx_info(source)
        metrics.update(
            {
                "params_m": round(info.params / 1e6, 3),
                "params_total_m": round(info.all_initializer_elements / 1e6, 3),
                "weight_mb": round(info.weight_bytes / 1024 / 1024, 3),
                "bits_per_param": info.bits_per_param,
                "channels": info.channels,
                "kpt_channels": info.kpt_count,
                "io_dtype_in": info.input_dtype,
                "io_dtype_out": info.output_dtype,
                "pipeline_compatible": bool(info.io_is_float32),
                "quantize_nodes": info.quantize_nodes,
                "op_summary": summarize_ops(info.op_counts),
                "opset": info.opset,
            }
        )
        if cross_check:
            flops = onnx_gflops(source, imgsz)
            metrics["gflops"] = flops.gflops
            metrics["gflops_macs"] = flops.macs_g
            metrics["gflops_unknown_nodes"] = flops.unknown_nodes
            metrics["gflops_counted_nodes"] = flops.counted_nodes
            if metrics["gflops_source"] == "":
                metrics["gflops_source"] = "ONNX图MAC×2"
            # 交叉校验：ONNX 图乘加 vs ultralytics/thop（同结构应有同样的量级）
            reference = torch_reference_gflops(REFERENCE_PT, imgsz)
            if reference:
                drift = abs(flops.gflops - reference) / reference * 100
                metrics["gflops_reference"] = reference
                metrics["gflops_drift_pct"] = round(drift, 1)
                metrics["gflops_note"] = "与 thop 一致" if drift < 5 else f"⚠️ 与 thop 相差 {drift:.1f}%"
    elif source.suffix.lower() == ".pt":
        params = ""
        try:
            from ultralytics import YOLO

            model = YOLO(str(source)).model
            params = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
        except Exception:  # noqa: BLE001
            pass
        metrics["params_m"] = params
        metrics["weight_mb"] = metrics["size_mb"]
        metrics["bits_per_param"] = 32
        metrics["io_dtype_in"] = "torch.float32"
        metrics["io_dtype_out"] = "torch.float32"
        metrics["pipeline_compatible"] = ""     # PyTorch 走 ultralytics，不适用本项检查
        metrics["gflops"] = torch_reference_gflops(source, imgsz) or ""
        metrics["gflops_source"] = "ultralytics/thop"
    return metrics


def summarize_ops(op_counts: Dict[str, int]) -> str:
    """把算子构成压成一行，论文/报告里常要这一句。"""
    if not op_counts:
        return ""
    ordered = sorted(op_counts.items(), key=lambda item: (-item[1], item[0]))
    return " ".join(f"{name}×{count}" for name, count in ordered[:8])


# ---------------------------------------------------------------------------
# 引擎的 I/O 张量信息（精度比对要按这个 dtype 造输入）
# ---------------------------------------------------------------------------
def read_engine_io(layer_info_json: Path) -> Optional[Dict]:
    """从 trtexec --exportLayerInfo 的 JSON 里取引擎的输入/输出张量信息。

    为什么需要它：TensorRT 引擎的输入 dtype 由构建时的 ONNX 图决定
    （TRT 11 是 strongly-typed），要拿真实张量喂进去做精度比对，
    就必须知道它是 Half 还是 Float、shape 是多少。

    为什么**不做**「逐层精度构成」统计：那要求引擎在构建时用
    --profilingVerbosity=detailed，而仓库里这两个引擎是默认参数建的
    （导出的 Layers 只有名字，没有精度列）。与其编一个数字，不如不做。
    """
    try:
        payload = json.loads(Path(layer_info_json).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None

    tensors = payload.get("I/O Tensors") if isinstance(payload, dict) else None
    if not isinstance(tensors, list):
        return None

    result: Dict = {"inputs": [], "outputs": []}
    for item in tensors:
        if not isinstance(item, dict):
            continue
        entry = {
            "name": item.get("Name", ""),
            "dtype": item.get("DataType", ""),      # Float | Half | Int8 ...
            "shape": item.get("Dimensions", []),
        }
        if str(item.get("IOMode", "")).lower() == "input":
            result["inputs"].append(entry)
        else:
            result["outputs"].append(entry)
    return result if result["inputs"] or result["outputs"] else None


def engine_input_dtype_name(engine_io: Optional[Dict]) -> str:
    """把引擎的 DataType（Float/Half）转成 numpy 风格名字。"""
    if not engine_io or not engine_io.get("inputs"):
        return ""
    mapping = {"Float": "float32", "Half": "float16", "Int8": "int8", "Bool": "bool"}
    return mapping.get(str(engine_io["inputs"][0].get("dtype", "")), str(engine_io["inputs"][0].get("dtype", "")))


# ---------------------------------------------------------------------------
# 输出辅助
# ---------------------------------------------------------------------------
def format_static_report(name: str, metrics: Dict, baseline_metrics: Optional[Dict] = None) -> List[str]:
    lines = [f"[{name}] 静态指标"]
    lines.append(
        f"  体积      : {metrics.get('size_mb')} MB"
        + (
            f"（相对基线 {_delta_pct(metrics.get('size_mb'), baseline_metrics.get('size_mb'))}）"
            if baseline_metrics and baseline_metrics.get("size_mb") else ""
        )
    )
    lines.append(
        f"  参数量    : {metrics.get('params_m')} M"
        f" | 权重 {metrics.get('weight_mb')} MB | 等效位宽 {metrics.get('bits_per_param')} bit/参数"
    )
    lines.append(
        f"  算力      : {metrics.get('gflops')} GFLOPs（={metrics.get('gflops_macs')} GMAC×2，{metrics.get('gflops_source')}）"
        + (f" | {metrics.get('gflops_note')}" if metrics.get("gflops_note") else "")
        + (
            f" | 未推导出形状的节点 {metrics.get('gflops_unknown_nodes')}"
            if metrics.get("gflops_unknown_nodes") else ""
        )
    )
    if metrics.get("io_dtype_in"):
        lines.append(
            f"  I/O       : {metrics.get('io_dtype_in')} → {metrics.get('io_dtype_out')}"
            f" | 可直接被项目后端加载: {'是' if metrics.get('pipeline_compatible') else '否'}"
        )
    if metrics.get("quantize_nodes"):
        lines.append(f"  量化节点  : {metrics.get('quantize_nodes')} 个（QuantizeLinear/DequantizeLinear，QDQ 图）")
    if metrics.get("op_summary"):
        lines.append(f"  算子构成  : {metrics.get('op_summary')}")
    return lines


def _delta_pct(value, base) -> str:
    try:
        value = float(value)
        base = float(base)
        if not base:
            return "-"
        return f"{(value - base) / base * 100:+.1f}%"
    except (TypeError, ValueError):
        return "-"


def delta_pct(value, base) -> str:
    """对外暴露的百分比差值格式化（速度/精度/体积都用它，保证口径一致）。"""
    return _delta_pct(value, base)
