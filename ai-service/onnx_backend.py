"""纯 ONNX Runtime 姿态推理后端（不依赖 PyTorch / ultralytics）。

============================================================================
为什么要自己实现，而不是直接用 ultralytics 加载 .onnx
============================================================================
1. **部署体积**：PyTorch 运行时 2~3GB，onnxruntime 只有几十 MB。
   部署到工控机时这是决定性差异 —— 少装 2.5GB 的运行库，
   镜像更小、启动更快、依赖冲突更少。

2. **可控性**：ultralytics 内部固定创建 ORT 会话，无法从外部设置线程数。
   而 CPU 推理性能几乎完全取决于 `intra_op_num_threads`：
   线程数配错可能差 2~3 倍。部署到 4 核工控机时这个参数必须能调。

3. **可审计**：预处理（letterbox）、解码、NMS 全部显式写出来，
   现场出问题时能逐段排查，而不是"黑盒调用"。

============================================================================
输出格式（YOLOv8/v11 pose ONNX）
============================================================================
输入:  images      [1, 3, 640, 640]  float32, RGB, 归一化到 0~1
输出:  output0     [1, 5 + 3K, A]
       5 = 4(bbox: cx,cy,w,h) + 1(置信度)，之后是 K 个关键点 × 3(x, y, conf)
       A = 80×80 + 40×40 + 20×20 = 8400（imgsz=640 时三个尺度的网格点总数）
       K = 关键点个数：COCO 为 17（通道 56），本项目的精简模型为 7（通道 26）
       坐标单位是 **letterbox 之后的输入图坐标**，需要再映射回原图。

⚠️ 通道数必须严格校验，不能只判断 ">= 56"：
    检测模型（COCO 80 类）的通道数是 4+80 = 84，也满足 ">= 56"，
    于是 80 个类别分数会被读成关键点。症状极其隐蔽 ——
    类别分普遍≈0，被 KEYPOINT_MIN_CONF 过滤成"关键点不可见"，
    睡岗规则永远返回 keypoints_insufficient，
    表现为"服务一切正常，就是从来不报警"。
    所以这里要求 通道数 == 5 + 3K，否则直接拒绝启动。

注意：本实现只做解码与 NMS，不做跟踪。跟踪（ByteTrack 等）在需要
"不重复计数"时才引入，属于另一个层次的复杂度。
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# NMS 的 IoU 阈值默认值，与姿态模块保持**单一来源**（见 detector.DEFAULT_IOU_THRESHOLD）。
# 为什么可以这么导入：detector 模块级只依赖 cv2/numpy，不引入 onnxruntime/torch，
# 所以不会破坏“纯 ONNX 部署环境不装 PyTorch”这个前提。
# 反过来 **detector 绝不能在模块级导入本模块** —— 那样只有 torch 的 PyTorch 环境
# 会因为找不到 onnxruntime 而直接崩掉。
from detector import DEFAULT_IOU_THRESHOLD

# 与 ultralytics 保持一致：letterbox 的填充色用 114（灰），
# 不一致会导致边缘目标检测结果偏移。
LETTERBOX_PAD_VALUE = 114

# 各执行提供者对应的共享库文件名（用于预检可用性）
_PROVIDER_LIBRARIES = {
    "CUDAExecutionProvider": "libonnxruntime_providers_cuda.so",
    "TensorrtExecutionProvider": "libonnxruntime_providers_tensorrt.so",
    "MIGraphXExecutionProvider": "libonnxruntime_providers_migraphx.so",
    "ROCMExecutionProvider": "libonnxruntime_providers_rocm.so",
}


def usable_providers() -> List[str]:
    """回一份"真的能用"的执行提供者列表。

    为什么必须自己预检，而不是直接信 get_available_providers()：
        onnxruntime 只要看到 libonnxruntime_providers_cuda.so 这个文件存在，
        就报告 CUDAExecutionProvider "可用"。但那个 .so 本身还依赖
        libcublas.so.12 / libcudart.so.12 等外部库；这些缺失时它照样报告可用，
        真正创建会话时才失败，并打印一大段 TensorRT/CUDA 的报错。
        部署到工控机后看到这种红字报错，很容易被误判成程序有 bug。

        所以这里用 ctypes 试着加载一次，加载不了就直接排除，
        让启动日志干净且准确 —— 这比"看起来可用但一直报错"好得多。
    """
    import ctypes
    import os

    import onnxruntime as ort

    base_dir = os.path.join(os.path.dirname(ort.__file__), "capi")
    result: List[str] = []

    for name in ort.get_available_providers():
        library = _PROVIDER_LIBRARIES.get(name)
        if library:
            path = os.path.join(base_dir, library)
            if not os.path.exists(path):
                continue
            try:
                ctypes.CDLL(path)
            except OSError:
                # 依赖库缺失（例如 CUDA 版本不匹配），跳过
                continue
        result.append(name)

    if "CPUExecutionProvider" not in result:
        result.append("CPUExecutionProvider")
    return result


def parse_kpt_shape(value: Optional[str]) -> Optional[Tuple[int, int]]:
    """解析 "17,3" / "17x3" / "7 3" 形式的关键点形状配置。

    配置成 None / 空串时返回 None，表示"从模型输出自动推断"。
    """
    if value is None:
        return None
    text = str(value).strip().lower().replace("x", ",").replace(" ", ",")
    if not text:
        return None
    parts = [item for item in text.split(",") if item]
    if len(parts) != 2:
        raise ValueError(f"ONNX_KPT_SHAPE 格式应为 '7,3'，收到：{value!r}")
    try:
        count, dims = int(parts[0]), int(parts[1])
    except ValueError as error:
        raise ValueError(f"ONNX_KPT_SHAPE 必须是整数，收到：{value!r}") from error
    if count < 0:
        raise ValueError(f"关键点个数不能为负数，收到：{count}")
    if count == 0:
        # 0 是**显式**声明“纯检测模型”的写法（ONNX_KPT_SHAPE=0）。
        # 不做这个声明时，检测模型的输出通道数会被当成关键点通道而直接拒绝，
        # 这正是我们想要的“宁可启动报错”的保护。
        return 0, dims
    return count, dims


class OnnxPoseBackend:
    """基于 onnxruntime 的姿态估计后端，接口与 PoseDetector 对齐。"""

    def __init__(
        self,
        weights: str,
        providers: Optional[Sequence[str]] = None,
        num_threads: Optional[int] = None,
        imgsz: int = 640,
        confidence_threshold: float = 0.35,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        kpt_shape: Optional[Sequence[int]] = None,
    ):
        import onnxruntime as ort

        self.weights = weights
        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        # ---- 会话配置 ----
        options = ort.SessionOptions()
        if num_threads and num_threads > 0:
            # intra_op：单个算子内部（如卷积）的并行线程数，对 CPU 推理影响最大
            options.intra_op_num_threads = num_threads
            # inter_op：算子之间的并行度。推理是串行的，设 1 通常更稳
            options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # ---- 执行提供者选择 ----
        available = usable_providers()
        if providers:
            selected = [p for p in providers if p in available]
            if not selected:
                selected = ["CPUExecutionProvider"]
        else:
            # 自动：优先 GPU，不可用则 CPU
            selected = []
            for candidate in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
                if candidate in available:
                    selected.append(candidate)
            selected.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(weights, options, providers=selected)
        # 记录真正生效的提供者。注意：请求 CUDA 但库缺失时，
        # ORT 会静默降级到 CPU，所以必须回读实际值而不能只看请求值。
        self.active_providers = self.session.get_providers()
        self.requested_providers = selected
        self.num_threads = num_threads or 0
        self.ort_version = ort.__version__

        # 关键点个数与输出通道数的严格校验。不通过直接抛异常 ——
        # 宁可启动就报错，也不要"看起来正常但睡岗永远不生效"。
        self.detect_only = False
        self.extra_class_channels = 0
        self.keypoint_count, self.output_channels, self.transposed = self._resolve_kpt_shape(
            kpt_shape
        )
        if self.detect_only:
            # 醒目提醒：能跑，但睡岗判定用不了
            print(
                "⚠️  当前加载的是纯检测模型（K=0）：只会输出人员框，\n"
                "    睡岗判定依赖关键点，不会触发。仅用于结构对比/耗时验证。"
            )

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [item.name for item in self.session.get_outputs()]

        # 属性对齐：让上层代码无需区分后端
        self.device = "cuda" if any("CUDA" in p or "Tensorrt" in p for p in self.active_providers) else "cpu"

    # ------------------------------------------------------------------
    # 输出结构校验
    # ------------------------------------------------------------------
    def _resolve_kpt_shape(
        self, kpt_shape: Optional[Sequence[int]]
    ) -> Tuple[int, int, bool]:
        """从 onnxruntime 会话的输出形状推断 (K, 输出通道数, 是否转置)。"""
        return self._resolve_output_shape(
            [(item.name, list(item.shape)) for item in self.session.get_outputs()],
            kpt_shape,
        )

    def _resolve_output_shape(
        self,
        outputs: Sequence[Tuple[str, Sequence[Any]]],
        kpt_shape: Optional[Sequence[int]],
    ) -> Tuple[int, int, bool]:
        """返回 (关键点个数 K, 输出通道数 C, 是否为 [1, A, C] 布局)。

        通道数关系：C = 4(cx,cy,w,h) + 1(conf) + 3K(每个关键点的 x,y,conf)

        为什么参数是「(名字, 形状) 列表」而不是 onnxruntime 的对象：
            onnxruntime 会话与 TensorRT 引擎拿输出形状的 API 完全不同
            （前者 get_outputs()[i].shape，后者 engine.get_tensor_shape(name)），
            但**通道数校验规则必须一模一样**。这条校验是「防止把检测模型当姿态
            模型装上去、睡岗永远不报警」的唯一防线，所以抽成与框架无关的方法，
            tensorrt_backend.py 直接复用同一份规则。
        """
        if len(outputs) != 1:
            names = ", ".join(f"{name}{shape}" for name, shape in outputs)
            raise RuntimeError(
                f"姿态模型应当只有 1 个输出，实际有 {len(outputs)} 个：{names}。"
                "请用 `model.export(format='onnx', dynamo=False)` 重新导出"
                "（dynamo=True 或 nms=True 会改变输出结构）。"
            )

        shape = list(outputs[0][1])
        if len(shape) != 3:
            raise RuntimeError(
                f"输出张量形状应为 [batch, 通道, 锚点]，实际是 {shape}。"
                "请确认导出的是未做 NMS 的原始输出。"
            )

        configured = (
            kpt_shape
            if kpt_shape is not None
            else parse_kpt_shape(os.getenv("ONNX_KPT_SHAPE"))
        )
        configured_count = int(configured[0]) if configured else None
        # 每个关键点在输出里占几列：通常 3（x, y, conf）。
        # kpt_shape 写成 [K, 2] 的模型导出后是 2 列/点，这里一并支持。
        per_point = int(configured[1]) if configured and int(configured[1]) in (2, 3) else 3

        static_dims = {index: shape[index] for index in (1, 2) if isinstance(shape[index], int)}

        # 只要"通道维"是静态的就能校验；锚点维动态（随 imgsz 变化）完全正常，
        # 不能因此把合法模型拒掉。
        for index in (1, 2):
            channels = static_dims.get(index)
            if channels is None:
                continue
            if configured_count is not None:
                # K=0 = 显式声明"这是纯检测模型"。
                #
                # 为什么允许：做结构对比实验（换激活 / 检测头改 DW）时用的是
                # 普通检测模型（只有框），需要放在**同一条真实管线上**测推流/推理耗时。
                #
                # 为什么必须显式声明（ONNX_KPT_SHAPE=0）而不能默默接受：
                # 一旦默默接受，"把检测模型当姿态模型加载"这个最难发现的故障就又回来了。
                #
                # 解码上它是安全的：检测输出同样是 cx,cy,w,h + 各类别分数，
                # 第 5 列（下标 4）正好是第 0 类 = person 的得分，
                # 所以本后端可以把它当作"只检 person"的检测器用。
                if configured_count == 0:
                    if channels < 5:
                        raise RuntimeError(
                            f"声明了 K=0（纯检测），但输出通道只有 {channels}，"
                            "至少需要 5（4 个框 + 1 个置信度）。"
                        )
                    self.detect_only = True
                    self.extra_class_channels = max(0, channels - 5)
                    return 0, channels, index == 2
                if channels == 5 + configured_count * per_point:
                    return configured_count, channels, index == 2
            elif channels >= 5 + 3 and (channels - 5) % 3 == 0:
                return (channels - 5) // 3, channels, index == 2

        if not static_dims:
            raise RuntimeError(
                f"输出张量的通道和锚点两维都是动态的：{shape}，无法校验通道数。"
                "请用 model.export(..., dynamic=False) 重新导出"
                "（本项目后端固定 batch=1 推理，不需要动态形状）。"
            )

        # 走到这里说明校验失败，给出能直接照做的排查信息
        channels = static_dims.get(1) or next(iter(static_dims.values()))
        hint = f"模型的输出是 {shape}，通道数 {channels} 不满足 5 + 3K。"
        class_count = channels - 4
        if class_count in (1, 2, 3, 20, 80) or (class_count > 0 and class_count <= 128):
            hint += (
                f" 其中 {channels} = 4 + {class_count}，看起来是**检测模型**"
                f"（{class_count} 表示类别数），它没有关键点分支。"
            )
        if configured_count is not None:
            hint += (
                f" 你通过 ONNX_KPT_SHAPE 声明了 {configured_count} 个关键点，"
                f"对应通道数应为 {5 + configured_count * per_point}。"
            )
        else:
            hint += (
                " 姿态模型的通道数应为 5+3K：COCO 17 点是 56，本项目精简模型（7 点）是 26。"
                " 请改用 pose 权重导出；若模型确实是姿态模型，可用 ONNX_KPT_SHAPE=K,3 显式声明。"
            )
        raise RuntimeError(hint)

    # ------------------------------------------------------------------
    # 预处理
    # ------------------------------------------------------------------
    def _letterbox(self, frame: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """等比缩放并填充到 imgsz×imgsz。

        为什么必须 letterbox 而不是直接 resize：
            直接拉伸会改变目标的长宽比，导致关键点几何关系（肩宽、头肩相对位置）
            全部失真 —— 而睡岗判定正是依赖这些几何比例的。
        """
        height, width = frame.shape[:2]
        scale = min(self.imgsz / width, self.imgsz / height)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = self.imgsz - new_w
        pad_h = self.imgsz - new_h
        # 与 ultralytics 一致：填充放在左上，其余补在右下
        left, top = pad_w // 2, pad_h // 2
        right, bottom = pad_w - left, pad_h - top

        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(LETTERBOX_PAD_VALUE,) * 3,
        )
        return canvas, scale, left, top

    def _preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        canvas, scale, pad_left, pad_top = self._letterbox(frame)
        # BGR -> RGB（OpenCV 读进来是 BGR，模型训练时是 RGB）
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))          # HWC -> CHW
        blob = np.ascontiguousarray(blob[None])       # 加 batch 维
        return blob, scale, pad_left, pad_top

    def _run(self, blob: np.ndarray) -> List[np.ndarray]:
        """执行一次前向，返回与 output_names 同序的输出张量列表。

        单独抽成一个方法，是为了让 TensorRT 引擎后端（tensorrt_backend.py）
        只覆盖这一个方法就能复用全部的 letterbox / 解码 / NMS / 关键点映射。
        这是「换后端不改变判定结果」这个验收前提的**唯一**可靠做法：
        两边的预处理与后处理必须是同一份代码，否则比较出来的差异
        分不清是精度问题还是实现问题。
        """
        return self.session.run(self.output_names, {self.input_name: blob})

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------
    def _decode(self, output: np.ndarray, scale: float, pad_left: int, pad_top: int,
                width: int, height: int) -> List[Dict[str, Any]]:
        """把 [1, 5+3K, A] 解码为归一化坐标的检测结果 + 关键点。"""
        # [1, 56, 8400] -> [8400, 56]
        predictions = output[0]
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.transpose(1, 0)

        if predictions.shape[1] < 5:
            return []

        confidences = predictions[:, 4]
        mask = confidences >= self.confidence_threshold
        if not np.any(mask):
            return []

        predictions = predictions[mask]
        confidences = confidences[mask]

        # cx, cy, w, h -> x1, y1, x2, y2（单位：letterbox 输入图坐标）
        cx, cy, bw, bh = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        # NMS。cv2.dnn.NMSBoxes 要求 xywh 且按置信度排序
        boxes_for_nms = np.stack([x1, y1, bw, bh], axis=1).tolist()
        scores = confidences.tolist()
        keep = cv2.dnn.NMSBoxes(
            boxes_for_nms, scores, self.confidence_threshold, self.iou_threshold
        )
        if len(keep) == 0:
            return []
        keep = np.array(keep).flatten()

        # 关键点：第 5 列开始，每 3 个数一个点（x, y, conf）。
        # K 在初始化时已严格校验（通道数 == 5 + 3K），这里可以放心按 K 切片。
        keypoint_count = self.keypoint_count
        keypoints_all: Optional[np.ndarray] = None
        if keypoint_count > 0:
            keypoints_all = predictions[:, 5 : 5 + 3 * keypoint_count].reshape(
                -1, keypoint_count, 3
            )

        results: List[Dict[str, Any]] = []
        for index in keep:
            px1 = (x1[index] - pad_left) / scale
            py1 = (y1[index] - pad_top) / scale
            px2 = (x2[index] - pad_left) / scale
            py2 = (y2[index] - pad_top) / scale

            # 裁剪到原图范围，避免归一化后出现 <0 或 >1
            px1 = float(np.clip(px1, 0, width))
            py1 = float(np.clip(py1, 0, height))
            px2 = float(np.clip(px2, 0, width))
            py2 = float(np.clip(py2, 0, height))

            keypoints: Optional[List[List[float]]] = None
            if keypoints_all is not None:
                raw = keypoints_all[index]
                keypoints = [
                    [
                        float(np.clip((point[0] - pad_left) / scale / width, 0.0, 1.0)),
                        float(np.clip((point[1] - pad_top) / scale / height, 0.0, 1.0)),
                        float(point[2]),
                    ]
                    for point in raw
                ]

            results.append(
                {
                    "label": "person",
                    "confidence": float(confidences[index]),
                    "bbox": [px1 / width, py1 / height, px2 / width, py2 / height],
                    "keypoints": keypoints,
                }
            )
        return results

    # ------------------------------------------------------------------
    # 对外接口（与 PoseDetector 保持一致）
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray, metrics=None) -> List[Dict[str, Any]]:
        from detector import classify_posture

        height, width = frame.shape[:2]
        if width == 0 or height == 0:
            return []

        started = time.perf_counter()
        blob, scale, pad_left, pad_top = self._preprocess(frame)
        preprocess_ms = (time.perf_counter() - started) * 1000

        infer_started = time.perf_counter()
        outputs = self._run(blob)
        inference_ms = (time.perf_counter() - infer_started) * 1000

        decode_started = time.perf_counter()
        detections = self._decode(outputs[0], scale, pad_left, pad_top, width, height)
        postprocess_ms = (time.perf_counter() - decode_started) * 1000

        total_ms = (time.perf_counter() - started) * 1000
        if metrics is not None:
            metrics.inference_total.add(total_ms)
            metrics.inference_preprocess.add(preprocess_ms)
            metrics.inference_network.add(inference_ms)
            metrics.inference_postprocess.add(postprocess_ms)

        for item in detections:
            item["posture"] = classify_posture(item.get("keypoints"), item["bbox"])
        return detections

    def describe(self) -> Dict[str, Any]:
        """返回后端信息，用于启动日志与指标上报。"""
        return {
            "backend": "onnxruntime",
            "onnxruntime_version": self.ort_version,
            "requested_providers": self.requested_providers,
            "active_providers": self.active_providers,
            "device": self.device,
            "num_threads": self.num_threads or "auto",
            "imgsz": self.imgsz,
            # 关键点个数是验收时最先要确认的一项：
            # 7 点与 17 点模型的关键点索引不通用，装错模型不会报错但结果全错。
            "kpt_shape": [self.keypoint_count, 3] if self.keypoint_count else None,
            "output_channels": self.output_channels,
            # K=0 时只能检人，睡岗不会触发（前端会把它标出来）
            "detect_only": self.detect_only,
        }
