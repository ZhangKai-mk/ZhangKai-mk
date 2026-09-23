"""量化模型测试台 —— 待测目标注册表（**这就是可扩展点**）。

============================================================================
这个文件解决什么问题
============================================================================
量化不是一个模型，而是一族模型：
    fp32 ONNX（基线） / fp16 ONNX / INT8 动态 / INT8 静态(QDQ) /
    TensorRT fp16 引擎 / TensorRT INT8 引擎 / 原始 .pt ……
每加一种量化产物，如果都要改一遍测试脚本，就永远测不完。

所以这里把「一个待测产物」抽象成一条注册项：

    QuantTarget(name, path, kind, precision, task, kpt_shape, source_onnx, note)

新增一种量化产物有两种方式：

    ① 显式登记（推荐：能写清说明、能指定对照基线）
          在下面的 TARGETS 里加一行即可，全流程代码不用动。

    ② 自动发现（省事：把文件丢进目录就能测）
          把 .onnx / .engine 放进 `ai-service/models/change/`，
          精度会从文件名推断（fp16 / int8 / qdq / fp32），
          并在 `--list` 里标注“（自动发现）”。

run_quant_experiment.py 只认 target 名字，体积/速度/精度/参数量/算力
五项测量全部复用同一套代码 —— 保证「除了被量化这一处，其它条件完全一致」。

============================================================================
口径提醒（这两条决定了数据能不能用）
============================================================================
1. **量化不减少参数量、也不减少 FLOPs。**
   参数量是「多少个数字」，量化改的是「每个数字几 bit」。所以
   「参数量减少」的正确问法是「参数字节数 / 等效位宽」——本测试台同时记录两者。
2. **精度必须和 fp32 基线在同一批“冻结”的图片上比。**
   实时流上比两个模型是无效的（画面在变、人在走）；本测试台只跑静态图，
   并用 IoU 配对目标（不能按 x 坐标排序配对，会错配两个人）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
CHANGE_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent

# 量化产物的默认目录。你的量化实验都放在这里，
# 所以「自动发现」默认只扫这一个目录，不去扫 models/（那里是结构变体的产物）。
QUANT_ARTIFACT_DIR = AI_SERVICE_DIR / "models" / "change"

# 默认对照基线：fp32 ONNX（部署形态的原始模型）
DEFAULT_BASELINE = "pose_fp32"

# 默认精度评测图片目录（与 npsavez.py 的校准图同源，485 张）
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "output3"


@dataclass(frozen=True)
class QuantTarget:
    """一个待测的模型产物。

    kind:
        onnx     —— onnxruntime 跑（含 INT8 QDQ / fp16）
        engine   —— TensorRT 序列化引擎，用 /usr/bin/trtexec 跑
        pytorch  —— 原始 .pt，用 ultralytics 跑（用于体积/参数量/精度的参照）
    precision:
        纯标注用途（fp32 / fp16 / int8 / mixed / unknown），不参与任何计算，
        但会写进 CSV，方便你按精度分组看结论。
    """

    name: str
    path: str                                  # 相对 ai-service/ 或绝对路径
    kind: str = "onnx"                         # onnx | engine | pytorch
    precision: str = "fp32"                    # fp32 | fp16 | int8 | mixed | unknown
    task: str = "pose"                         # pose | detect
    kpt_shape: Optional[tuple] = (17, 3)       # 仅 pose 用；None = 由模型自动推断
    baseline: str = DEFAULT_BASELINE           # 这一行相对谁算「变化 %」
    source_onnx: str = ""                      # engine 用：来源 ONNX（参数量/算力从它读）
    note: str = ""
    discovered: bool = False                   # 是否由自动发现登记

    def resolve(self) -> Path:
        """把 path 解析成绝对路径（优先按 ai-service/ 解析，其次按本目录）。"""
        candidate = Path(self.path)
        if candidate.is_absolute():
            return candidate
        for base in (AI_SERVICE_DIR, CHANGE_DIR, PROJECT_ROOT):
            resolved = base / self.path
            if resolved.exists():
                return resolved
        return AI_SERVICE_DIR / self.path

    def exists(self) -> bool:
        return self.resolve().is_file()

    def kpt_count(self) -> Optional[int]:
        return int(self.kpt_shape[0]) if self.kpt_shape else None


# ===========================================================================
# 注册表
# ===========================================================================
# 这四行就是你现有的产物。想加一种新的量化产物（例如 INT8 引擎），
# 在这里加一行，或者直接把文件拷进 models/change/ 让它自动发现。
TARGETS: Dict[str, QuantTarget] = {
    # ---------------- ONNX 家族（onnxruntime 跑，CPU 是部署口径） ----------------
    "pose_fp32": QuantTarget(
        name="pose_fp32",
        path="models/change/yolov8n-pose.onnx",
        kind="onnx",
        precision="fp32",
        kpt_shape=(17, 3),
        note="基线：官方 yolov8n-pose 导出的 fp32 ONNX（部署形态）",
    ),
    "pose_fp16_onnx": QuantTarget(
        name="pose_fp16_onnx",
        path="models/change/yolov8n-pose_fp16.onnx",
        kind="onnx",
        precision="fp16",
        kpt_shape=(17, 3),
        note="fp16 ONNX。⚠️ 该文件输入/输出是 float16，项目 onnx_backend 喂 float32 会被拒",
    ),
    "pose_fp16_onnx_safe": QuantTarget(
        name="pose_fp16_onnx_safe",
        path="models/change/quant/yolov8n-pose_fp16_io-fp32.onnx",
        kind="onnx",
        precision="fp16",
        kpt_shape=(17, 3),
        note="fp16 权重 + float32 入口/出口（keep_io_types），可被项目后端直接加载",
    ),
    "pose_int8_onnx": QuantTarget(
        name="pose_int8_onnx",
        path="models/change/quant/yolov8n-pose_int8_static.onnx",
        kind="onnx",
        precision="int8",
        kpt_shape=(17, 3),
        note="⚠️ INT8 静态量化（连 Pose 头一起量化）：体积最小、CPU 最快，"
             "但实测**检出为 0**（分数分支被打坏）。留着它就是为了留下这个反例",
    ),
    "pose_int8_exclhead": QuantTarget(
        name="pose_int8_exclhead",
        path="models/change/quant/yolov8n-pose_int8_static_exclHead.onnx",
        kind="onnx",
        precision="mixed",
        kpt_shape=(17, 3),
        note="INT8 静态量化（Pose 头保持 fp32）：实测可用，体积/速度收益小于朴素 INT8",
    ),
    "pose_int8_dyn_onnx": QuantTarget(
        name="pose_int8_dyn_onnx",
        path="models/change/quant/yolov8n-pose_int8_dynamic.onnx",
        kind="onnx",
        precision="int8",
        kpt_shape=(17, 3),
        note="INT8 动态量化（weight-only，不需要校准数据）",
    ),
    # ---------------- TensorRT 引擎（trtexec 跑，GPU 口径） ----------------
    "pose_fp32_engine": QuantTarget(
        name="pose_fp32_engine",
        path="models/change/yolov8n-pose_fp32.engine",
        kind="engine",
        precision="fp32",
        kpt_shape=(17, 3),
        source_onnx="models/change/yolov8n-pose.onnx",
        note="TensorRT fp32 引擎（strongly-typed，TF32 默认打开）",
    ),
    "pose_fp16_engine": QuantTarget(
        name="pose_fp16_engine",
        path="models/change/yolov8n-pose_fp16.engine",
        kind="engine",
        precision="fp16",
        kpt_shape=(17, 3),
        source_onnx="models/change/yolov8n-pose_fp16.onnx",
        note="TensorRT fp16 引擎（由 fp16 ONNX 构建，TRT11 精度取自图内张量类型）",
    ),
    # ---------------- 原始 PyTorch（参照：只看体积/参数/精度，不看纯网络耗时） ----------------
    "pose_pt": QuantTarget(
        name="pose_pt",
        path="models/change/yolov8n-pose.pt",
        kind="pytorch",
        precision="fp32",
        kpt_shape=(17, 3),
        note="原始 PyTorch 权重（体积/参数量/精度的参照；耗时口径与 ONNX 不同，不可直接横比）",
    ),
}


# ===========================================================================
# 自动发现：把新文件丢进目录即可测（可扩展的第二条路）
# ===========================================================================
def infer_precision(filename: str) -> str:
    name = filename.lower()
    if any(tag in name for tag in ("int8", "_i8", "qdq", "qint8", "uint8")):
        return "int8"
    if any(tag in name for tag in ("fp16", "_f16", "half")):
        return "fp16"
    if any(tag in name for tag in ("fp32", "_f32", "float")):
        return "fp32"
    if any(tag in name for tag in ("mixed", "mxfp", "fp8")):
        return "mixed"
    return "unknown"


def _guess_source_onnx(engine_path: Path) -> str:
    """给引擎找来源 ONNX（只用来说明参数量/算力，不影响测速）。"""
    for candidate in (
        engine_path.with_suffix(".onnx"),
        engine_path.with_name(engine_path.name.replace("_fp16", "").replace("_fp32", "")
                              .replace("_int8", "")).with_suffix(".onnx"),
    ):
        if candidate.is_file():
            return str(candidate)
    return ""


def discover(scan_dirs: Sequence[Path], known_names: Optional[set] = None) -> Dict[str, QuantTarget]:
    """扫描目录，把没登记过的 .onnx / .engine 补进注册表。"""
    found: Dict[str, QuantTarget] = {}
    registered_paths = {str(item.resolve()) for item in TARGETS.values()}
    known = known_names if known_names is not None else set()

    for directory in scan_dirs:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in (".onnx", ".engine") or not path.is_file():
                continue
            if str(path.resolve()) in registered_paths:
                continue
            name = path.stem.replace("-", "_").replace(".", "_")
            if name in TARGETS or name in found or name in known:
                name = f"{name}_auto"
            kind = "engine" if path.suffix.lower() == ".engine" else "onnx"
            found[name] = QuantTarget(
                name=name,
                path=str(path),
                kind=kind,
                precision=infer_precision(path.name),
                kpt_shape=(17, 3),
                source_onnx=_guess_source_onnx(path) if kind == "engine" else "",
                note="（自动发现：把文件放进 models/change/ 就会被测到）",
                discovered=True,
            )
    return found


def all_targets(scan_dirs: Optional[Sequence[Path]] = None, with_discovery: bool = True) -> Dict[str, QuantTarget]:
    """返回 注册表 + 自动发现 的完整目标表。"""
    targets = dict(TARGETS)
    if with_discovery:
        targets.update(discover(scan_dirs if scan_dirs is not None else [QUANT_ARTIFACT_DIR]))
    return targets


def get_target(name: str, scan_dirs: Optional[Sequence[Path]] = None) -> QuantTarget:
    targets = all_targets(scan_dirs)
    target = targets.get(name)
    if target is None:
        available = "、".join(sorted(targets))
        raise KeyError(f"未知量化目标 {name!r}。可用：{available}")
    return target


def describe_target(target: QuantTarget, baseline: str = DEFAULT_BASELINE) -> List[str]:
    """给 --list 用的人类可读描述。"""
    path = target.resolve()
    size = f"{path.stat().st_size / 1024 / 1024:.2f} MB" if path.is_file() else "❌ 文件不存在"
    lines = [
        f"  路径   : {target.path}  ({size})",
        f"  类型   : {target.kind} / {target.precision} / task={target.task}"
        + (f" / kpt={target.kpt_shape}" if target.kpt_shape else ""),
        f"  对照   : {target.baseline or baseline}",
    ]
    if target.source_onnx:
        lines.append(f"  来源ONNX: {target.source_onnx}")
    lines.append(f"  说明   : {target.note or '-'}")
    return lines
