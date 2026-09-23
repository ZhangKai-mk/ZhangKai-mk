"""TensorRT 引擎（.engine）推理后端 —— 通过 C++ 库执行前向。

============================================================================
为什么引擎交给 C++ 跑，而不是 Python
============================================================================
引擎文件带着**构建它的 TensorRT 版本的序列化号**，跑它的运行时必须与之相同。
本机实测的现状（2026-09-23）：

    /usr/bin/trtexec                     TRT 11.2（序列化版本 243）
    /usr/lib/x86_64-linux-gnu/libnvinfer 11.2.1  ← 与 trtexec 配套  ✅ 读得了引擎
    conda 里的 python tensorrt           11.3（序列化版本 244）      ❌ 读不了
        → Serialization assertion stdVersionRead == kSERIALIZATION_VERSION failed

也就是说：**你已经用 trtexec 建好的引擎，用 Python 是打不开的，用 C++ 可以直接打开。**
（我用 python tensorrt 11.3 重建过一份引擎，C++ 这边同样读不了 —— 反过来也成立。
  所以旧的那份 python 引擎已经删掉，避免"看着能用其实读不了"。）

因此本模块**不再直接 import tensorrt**，而是用 ctypes 调 ai-service/trt-cpp 里的
libtrt_pose.so（同样的 libnvinfer 11.2，与 trtexec 配套）。
顺带解决了两件事：
  1. 不需要 pycuda：显存缓冲由 torch 张量提供，只把 data_ptr() 传过去；
  2. C++ 侧内部有互斥锁，多路摄像头共用一个引擎时不会踩 TensorRT 执行上下文
     非线程安全的坑（与 onnxruntime 的 session 行为对齐）。

============================================================================
职责边界：C++ 只做前向，前后处理仍然只有一份实现
============================================================================
letterbox / BGR→RGB / 归一化 / 置信度过滤 / NMS / 关键点映射全部**继承**
OnnxPoseBackend（见 onnx_backend.py），本模块只覆盖构造与 `_run()`。
这样 ONNX 与 TensorRT 的差异里就只剩数值精度一个变量，
`check_backend.py --compare` 的结论才可信。

用法：
    cd ai-service
    python trt_pose_...                                             # 见下面 CLI
    python check_backend.py --weights models/change/yolov8n-pose_fp16.engine
    python check_backend.py --weights models/change/yolov8n-pose_fp16.engine \
                            --compare --reference models/yolov8n-pose.onnx

    # .env（切到引擎）
    #   INFERENCE_BACKEND=tensorrt
    #   YOLO_WEIGHTS=models/change/yolov8n-pose_fp16.engine

⚠️ 前提：先构建 C++ 库
        cd ai-service/trt-cpp && ./build.sh
⚠️ 引擎与 GPU 型号 + TensorRT 版本强绑定，换机器必须用 trtexec 重建。
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from detector import DEFAULT_IOU_THRESHOLD
from onnx_backend import OnnxPoseBackend

AI_SERVICE_DIR = Path(__file__).resolve().parent

# 与 include/trt_pose_engine.h 里的宏保持一致，改一边必须改另一边
TRT_POSE_MAX_DIMS = 8
TRT_POSE_MAX_NAME = 64
_DTYPE_FLOAT32 = 1
_DTYPE_FLOAT16 = 2
_DTYPE_NAMES = {_DTYPE_FLOAT32: "float32", _DTYPE_FLOAT16: "float16"}

# ctypes 的库搜索顺序。环境变量优先，方便把库装到别处（例如容器里）。
_LIBRARY_CANDIDATES = (
    "TRT_POSE_LIB",
    "trt-cpp/build/libtrt_pose.so",
    "libtrt_pose.so",
)


# ===========================================================================
# ctypes 绑定
# ===========================================================================
class _TensorInfo(ctypes.Structure):
    """对应 C 头里的 TrtPoseTensorInfo。字段顺序/类型必须严格一致。"""

    _fields_ = [
        ("name", ctypes.c_char * TRT_POSE_MAX_NAME),
        ("dims", ctypes.c_int * TRT_POSE_MAX_DIMS),
        ("ndims", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("elements", ctypes.c_longlong),
    ]

    def shape(self) -> List[int]:
        return [int(self.dims[index]) for index in range(int(self.ndims))]

    def dtype_name(self) -> str:
        return _DTYPE_NAMES.get(int(self.dtype), f"其它({int(self.dtype)})")


_library_cache: Optional[ctypes.CDLL] = None


def library_path() -> Path:
    """找出 libtrt_pose.so 的路径（不加载，只定位）。"""
    for candidate in _LIBRARY_CANDIDATES:
        if candidate == "TRT_POSE_LIB":
            override = os.getenv("TRT_POSE_LIB", "").strip()
            if override:
                return Path(override)
            continue
        path = AI_SERVICE_DIR / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(
        "找不到 libtrt_pose.so。先构建 C++ 库：\n"
        "    cd ai-service/trt-cpp && ./build.sh\n"
        "  或用 TRT_POSE_LIB=/path/to/libtrt_pose.so 指定位置。"
    )


def load_library() -> ctypes.CDLL:
    """加载并绑定 C ABI。结果缓存 —— dlopen 两次会得到两个互不相干的运行时。"""
    global _library_cache
    if _library_cache is not None:
        return _library_cache

    path = library_path()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(
            f"加载 {path} 失败：{error}\n"
            "  常见原因：C++ 库链接的 libnvinfer/CUDA 运行库找不到。\n"
            "  在 trt-cpp/build 目录下执行 `ldd libtrt_pose.so | grep 'not found'` 查看。"
        ) from error

    library.trt_pose_header_version.restype = ctypes.c_char_p
    library.trt_pose_library_version.restype = ctypes.c_char_p
    library.trt_pose_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    library.trt_pose_create.restype = ctypes.c_void_p
    library.trt_pose_destroy.argtypes = [ctypes.c_void_p]
    library.trt_pose_input_count.argtypes = [ctypes.c_void_p]
    library.trt_pose_input_count.restype = ctypes.c_int
    library.trt_pose_output_count.argtypes = [ctypes.c_void_p]
    library.trt_pose_output_count.restype = ctypes.c_int
    library.trt_pose_input_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_TensorInfo)]
    library.trt_pose_input_info.restype = ctypes.c_int
    library.trt_pose_output_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_TensorInfo)]
    library.trt_pose_output_info.restype = ctypes.c_int
    library.trt_pose_is_dynamic.argtypes = [ctypes.c_void_p]
    library.trt_pose_is_dynamic.restype = ctypes.c_int
    library.trt_pose_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.trt_pose_infer.restype = ctypes.c_int

    _library_cache = library
    return library


# ===========================================================================
# 推理后端
# ===========================================================================
class TensorRTPoseBackend(OnnxPoseBackend):
    """用 TensorRT 引擎做姿态推理；接口与 OnnxPoseBackend / PoseDetector 一致。

    注意：**不要**在这里重写 `_preprocess` / `_decode` / `detect`。
    三个后端的差异只允许体现在"谁来做前向"（`_run`）这一件事上，
    否则 `check_backend.py --compare` 的对比结论就不再可信。
    """

    def __init__(
        self,
        weights: str,
        device: Optional[str] = None,
        imgsz: Optional[int] = None,
        confidence_threshold: float = 0.35,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        kpt_shape: Optional[Sequence[int]] = None,
    ):
        import torch

        weights_path = Path(weights)
        # 相对路径按 ai-service 目录解析：.env 里写的是 "models/xxx.engine"，
        # 而服务由 run.sh 从项目根目录启动，不用 cwd 解析才不会踩路径坑。
        if not weights_path.is_absolute():
            candidate = AI_SERVICE_DIR / weights_path
            if candidate.is_file():
                weights_path = candidate
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"找不到引擎文件：{weights}\n"
                "  用 trtexec 建一个（与 C++ 侧同一版本的 TensorRT）：\n"
                "    cd ai-service/change && python quant_export.py --mode engine \\\n"
                "        --engine-source ../models/change/quant/yolov8n-pose_fp16_io-fp32.onnx"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TensorRT 引擎推理需要可用的 NVIDIA GPU，当前 torch.cuda.is_available() 为 False。"
            )

        self.weights = str(weights_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device or "cuda:0"
        self.ort_version = None
        self.num_threads = 0
        self.active_providers = ["TensorrtExecutionProvider"]
        self.requested_providers = ["TensorrtExecutionProvider"]

        self._library = load_library()
        self.trt_version = self._library.trt_pose_library_version().decode()
        self.trt_header_version = self._library.trt_pose_header_version().decode()

        # ---- 创建引擎句柄（C++ 侧反序列化 + 建执行上下文）----
        error = ctypes.create_string_buffer(4096)
        handle = self._library.trt_pose_create(
            str(weights_path).encode(), error, len(error)
        )
        if not handle:
            raise RuntimeError(
                f"引擎加载失败：{weights_path}\n{error.value.decode(errors='replace')}"
            )
        self._handle = ctypes.c_void_p(handle)
        self.dynamic = bool(self._library.trt_pose_is_dynamic(self._handle))

        # ---- 读 I/O 描述 ----
        input_info = _TensorInfo()
        if not self._library.trt_pose_input_info(self._handle, 0, ctypes.byref(input_info)):
            self._release()
            raise RuntimeError("读引擎输入描述失败")
        input_shape = tuple(input_info.shape())
        self.input_name = input_info.name.decode()
        self.input_dtype = np.float16 if int(input_info.dtype) == _DTYPE_FLOAT16 else np.float32

        output_count = int(self._library.trt_pose_output_count(self._handle))
        output_infos: List[_TensorInfo] = []
        output_shapes: List[tuple] = []
        for index in range(output_count):
            info = _TensorInfo()
            if not self._library.trt_pose_output_info(self._handle, index, ctypes.byref(info)):
                self._release()
                raise RuntimeError(f"读引擎输出描述失败（index {index}）")
            output_infos.append(info)
            output_shapes.append(tuple(info.shape()))
        self.output_names = [info.name.decode() for info in output_infos]
        self._output_dtypes = [
            np.float16 if int(info.dtype) == _DTYPE_FLOAT16 else np.float32 for info in output_infos
        ]

        # ---- imgsz 以**引擎**为准，而不是以配置为准 ----
        # 引擎输入形状在构建期就定死了；配置里写 1280 而引擎是 640 时，
        # 只会得到"形状不符"的执行错误。这里直接采用引擎的值，不一致就提示，
        # 免得调参时改了 .env 却以为生效了。
        engine_imgsz = int(input_shape[2]) if len(input_shape) == 4 else int(imgsz or 640)
        self.imgsz = engine_imgsz
        self.input_shape = input_shape
        if imgsz and int(imgsz) != engine_imgsz:
            print(
                f"⚠️  配置 imgsz={imgsz} 与引擎输入尺寸 {engine_imgsz} 不一致，"
                f"已按引擎的 {engine_imgsz} 执行（引擎形状编译期固定，无法临时改）"
            )

        # ---- 通道数严格校验：复用 onnx_backend 的同一份规则 ----
        # 这条校验是"防止把检测模型当姿态模型装上去、睡岗永远不报警"的唯一防线，
        # 三个后端必须用同一份实现（所以它被抽成了与框架无关的方法）。
        self.detect_only = False
        self.extra_class_channels = 0
        self.keypoint_count, self.output_channels, self.transposed = self._resolve_output_shape(
            [(name, list(shape)) for name, shape in zip(self.output_names, output_shapes)],
            kpt_shape,
        )
        if self.detect_only:
            print(
                "⚠️  当前加载的是纯检测引擎（K=0）：只会输出人员框，\n"
                "    睡岗判定依赖关键点，不会触发。仅用于结构对比/耗时验证。"
            )

        # ---- 显存缓冲（torch 张量，免装 pycuda）----
        import torch as _torch

        torch_dtype = _torch.float16 if self.input_dtype == np.float16 else _torch.float32
        self._input_buffer = _torch.empty(input_shape, dtype=torch_dtype, device=self.device)
        self._output_buffers = [
            _torch.empty(
                shape,
                dtype=_torch.float16 if dtype == np.float16 else _torch.float32,
                device=self.device,
            )
            for shape, dtype in zip(output_shapes, self._output_dtypes)
        ]

    # ------------------------------------------------------------------
    def _release(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._library.trt_pose_destroy(handle)
            self._handle = None

    def __del__(self) -> None:  # noqa: D105 - 释放 C++ 侧资源
        try:
            self._release()
        except Exception:  # noqa: BLE001 - 解释器退出阶段要忽略一切异常
            pass

    # ------------------------------------------------------------------
    # 唯一被覆盖的推理环节
    # ------------------------------------------------------------------
    def _run(self, blob: np.ndarray) -> List[np.ndarray]:
        """把输入交给 C++ 库执行，取回输出。

        数据通路：numpy(CPU) → torch 张量(GPU) → C++ enqueueV3 → torch → numpy。
        显存地址用 torch 张量的 data_ptr()，**不需要 pycuda**。
        """
        import torch

        # 按引擎声明的输入类型转换，而不是硬编码 float32 ——
        # trtexec 从 fp16 ONNX 建的引擎（如 yolov8n-pose_fp16.engine）输入就是 float16，
        # 喂 float32 会直接执行失败。
        array = np.ascontiguousarray(blob, dtype=self.input_dtype)
        self._input_buffer.copy_(torch.from_numpy(array), non_blocking=False)

        output_pointers = (ctypes.c_void_p * len(self._output_buffers))(
            *[buffer.data_ptr() for buffer in self._output_buffers]
        )
        # 传当前流：拷贝与执行必须同流，否则可能出现"这次执行读到上次的输入"
        # —— 这类竞态不报错，只会偶尔算出莫名其妙的结果。
        stream = torch.cuda.current_stream(self._input_buffer.device).cuda_stream
        error = ctypes.create_string_buffer(4096)
        code = self._library.trt_pose_infer(
            self._handle,
            ctypes.c_void_p(self._input_buffer.data_ptr()),
            output_pointers,
            ctypes.c_void_p(stream),
            error,
            len(error),
        )
        if code != 0:
            raise RuntimeError(
                f"TensorRT 推理失败（code={code}）：{error.value.decode(errors='replace')}"
            )
        torch.cuda.current_stream(self._input_buffer.device).synchronize()

        # 统一转成 float32 再解码：fp16 引擎的输出是 float16，而 _decode 里的
        # 阈值比较/坐标缩放按 float32 写（int8/fp16 的乘加在 fp16 下会多一次舍入）。
        return [
            buffer.float().detach().cpu().numpy() for buffer in self._output_buffers
        ]

    def describe(self) -> Dict[str, Any]:
        """返回后端信息，用于启动日志与指标上报（字段与其它后端对齐）。"""
        import torch

        return {
            "backend": "tensorrt",
            "tensorrt_version": self.trt_version,
            "tensorrt_header_version": self.trt_header_version,
            "device": self.device,
            "gpu": torch.cuda.get_device_name(self.device),
            "weights": self.weights,
            "imgsz": self.imgsz,
            "input_dtype": self.input_dtype.__name__,
            "input_shape": list(self.input_shape),
            "dynamic": self.dynamic,
            "kpt_shape": [self.keypoint_count, 3] if self.keypoint_count else None,
            "output_channels": self.output_channels,
            "detect_only": self.detect_only,
            "impl": "C++ libtrt_pose (ctypes)",
        }


# ===========================================================================
# CLI：查看引擎、检查可加载性
# ===========================================================================
def check_engine(path: Path) -> bool:
    """只做"能不能被本机运行时读出来"的检查，不分配显存、不推理。"""
    library = load_library()
    error = ctypes.create_string_buffer(4096)
    handle = library.trt_pose_create(str(path).encode(), error, len(error))
    if not handle:
        print(f"  ✗ {path.name}")
        for line in error.value.decode(errors="replace").splitlines():
            print(f"      {line}")
        return False

    input_info = _TensorInfo()
    library.trt_pose_input_info(handle, 0, ctypes.byref(input_info))
    outputs = []
    for index in range(int(library.trt_pose_output_count(handle))):
        info = _TensorInfo()
        if library.trt_pose_output_info(handle, index, ctypes.byref(info)):
            outputs.append(f"{info.shape()} {info.dtype_name()}")
    size_mb = path.stat().st_size / 1024 / 1024
    print(
        f"  ✔ {path.name:36s} {size_mb:7.2f} MB  "
        f"输入 {input_info.shape()} {input_info.dtype_name()}  输出 {' / '.join(outputs)}"
    )
    library.trt_pose_destroy(handle)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TensorRT 引擎后端（C++ 执行）：列出/检查引擎；推理走后端类",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="列出 models/change 下的引擎并检查可加载性")
    parser.add_argument("--check", default="", help="只检查指定的引擎")
    parser.add_argument("--bench", default="", help="加载引擎并打印 I/O 信息（等价于 C++ 的 trt_pose_bench）")
    args = parser.parse_args()

    try:
        library = load_library()
    except (FileNotFoundError, RuntimeError) as error:
        print(f"✗ {error}", file=sys.stderr)
        return 1

    print(f"C++ 库     : {library_path()}")
    print(f"libnvinfer : {library.trt_pose_library_version().decode()}"
          f"（头文件 {library.trt_pose_header_version().decode()}）")

    if args.check:
        path = Path(args.check)
        if not path.is_file():
            print(f"✗ 文件不存在：{path}", file=sys.stderr)
            return 1
        return 0 if check_engine(path) else 1

    if args.bench:
        path = Path(args.bench)
        if not path.is_file():
            print(f"✗ 文件不存在：{path}", file=sys.stderr)
            return 1
        backend = TensorRTPoseBackend(weights=str(path))
        for key, value in backend.describe().items():
            print(f"  {key:22s}: {value}")
        return 0

    # 默认（含 --list）：扫 models/change 下的引擎
    engine_dir = AI_SERVICE_DIR / "models" / "change"
    engines = sorted(engine_dir.glob("*.engine"))
    print(f"\n引擎目录   : {engine_dir}")
    if not engines:
        print("  （没有引擎）用 trtexec 建：")
        print("    cd ai-service/change && python quant_export.py --mode engine "
              "--engine-source ../models/change/quant/yolov8n-pose_fp16_io-fp32.onnx")
        return 0
    failed = 0
    for path in engines:
        if not check_engine(path):
            failed += 1
    print()
    print(f"{len(engines) - failed}/{len(engines)} 个引擎可被本机运行时加载"
          "（不可加载的基本都是别的 TensorRT 版本建的）")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    raise SystemExit(main())
