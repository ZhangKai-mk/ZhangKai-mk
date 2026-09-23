"""多模型任务的基类与上下文。

============================================================================
设计目标：加一个任务不用动框架
============================================================================
一个"任务"= 一个模型 + 一段前后处理 + 一个 JSON 结果。所以基类只规定四件事：

    name / title        标识与中文名（写进指标与前端）
    available + reason  可用性（**必须能解释"为什么不可用"**，见下）
    run(frame, context) 单帧分析，返回可 JSON 序列化的 dict
    describe()          自描述（给 /metrics 与自检脚本用）

新增一个任务：继承 BaseTask，在 `registry.py` 的 TASK_SPECS 里登记一行。

============================================================================
为什么基类强制"可用性 + 原因"
============================================================================
多模型项目最常见的故障是**静默降级**：模型没下载成功、依赖没装、
权重放错目录 —— 服务照常启动，任务悄悄不产出结果，现场只能看到"这个功能没用"。
所以本框架要求每个任务在构造时就给出:
    available=False + reason="人话解释 + 怎么办"
并由 `describe()` / `/metrics` / `check_tasks.py` 三处暴露出来。

============================================================================
线程模型
============================================================================
每路摄像头一个线程，**共享同一个任务实例**（模型只加载一次，省内存）。
所以任务实现里不能保存"与摄像头相关"的状态 —— 需要按摄像头隔离的状态
（跟踪轨迹、ReID 底库）一律用 `context.camera_id` 做键，并用锁保护。
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from tasks.settings import TaskSettings


@dataclass
class TaskContext:
    """单帧分析需要的上下文（由实时链路或自检脚本填充）。"""

    camera_id: str = "unknown"
    frame_index: int = 0
    timestamp: float = field(default_factory=time.time)
    # 主链路已经算出来的检测结果（姿态/人体框）。
    # 为什么要传进来：跟踪与 ReID 需要人体框，复用主链路结果可以**避免重复推理**
    # —— 多跑一遍检测在 CPU 上就是白花一倍的算力。
    detections: Optional[List[Dict[str, Any]]] = None
    # 上游任务的结果（例如 track 的轨迹会喂给 reid 用）。runner 会按依赖顺序填充。
    outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class BaseTask:
    """所有任务的父类。"""

    name: str = "base"
    title: str = "任务"

    def __init__(self, settings: TaskSettings) -> None:
        self.settings = settings
        self.available = True
        self.reason = ""
        self._error_count = 0
        self._lock = threading.Lock()
        self._loaded = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def load(self) -> None:
        """加载模型。构造时不加载，避免"服务启动要等 5 个模型下载"。

        由 runner 在**启动预热**阶段调用（与既有做法一致：预热能避免首帧卡顿）。
        """

    def close(self) -> None:
        """释放资源（进程退出时调用）。"""

    def mark_unavailable(self, reason: str) -> None:
        self.available = False
        self.reason = reason

    # ------------------------------------------------------------------
    # 子类实现
    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "available": self.available,
            "reason": self.reason,
            "fps": self.settings.fps_for(self.name),
        }

    # ------------------------------------------------------------------
    # 统一执行入口：计时 + 错误计数（子类不要覆盖它）
    # ------------------------------------------------------------------
    def execute(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        """跑一次任务。异常一律吞掉并转成 `error` 字段 —— 一个任务挂掉不能拖垮整条链路。"""
        if not self.available:
            return {"skipped": True, "reason": self.reason}
        started = time.perf_counter()
        try:
            payload = self.run(frame, context)
        except Exception as error:  # noqa: BLE001
            with self._lock:
                self._error_count += 1
                count = self._error_count
            message = f"{type(error).__name__}: {error}"
            # 前几次打全，之后只在第 1/10/100... 次提示，避免坏摄像头把日志刷爆
            if count in (1, 10, 100) or count % 500 == 0:
                print(f"⚠️ 任务 {self.name} 执行失败（第 {count} 次）：{message}")
            return {"error": message, "error_count": count}
        latency_ms = (time.perf_counter() - started) * 1000
        payload = dict(payload or {})
        payload["latency_ms"] = round(latency_ms, 2)
        return payload


# ---------------------------------------------------------------------------
# 通用小工具（多个任务共用）
# ---------------------------------------------------------------------------
def ort_inference_device() -> str:
    """给 **onnxruntime** 模型选设备（ReID / 跟踪器内部编码器等）。

    ⚠️ 不能只看 `torch.cuda.is_available()`：
        本机 torch 是 cu132，而 onnxruntime 的 CUDA provider 是按 CUDA 12 编译的
        （缺 libcublasLt.so.12），两者能跑的设备**不是同一套**。
        直接用 "cuda:0" 的后果是：ORT 先打一屏吓人的错误日志，
        然后**静默回退 CPU** —— 看日志以为“GPU 在用”，实际是 CPU。
        项目里 `onnx_backend.usable_providers()` 已经解决过这个问题（预检 .so），
        这里复用同一套判断。
    """
    try:
        import onnx_backend

        if "CUDAExecutionProvider" in onnx_backend.usable_providers():
            return "cuda:0"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def crop_person(frame: np.ndarray, bbox: Sequence[float], margin: float = 0.0) -> Optional[np.ndarray]:
    """按归一化框裁剪出目标区域（bbox 为归一化 xyxy）。

    margin 用来外扩：ReID/跟踪裁人时多留一点身体，比只裁框内更稳。
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
    if x2 <= x1 or y2 <= y1:
        return None
    if margin:
        pad_x = (x2 - x1) * margin / 2.0
        pad_y = (y2 - y1) * margin / 2.0
        x1, y1, x2, y2 = x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y

    left = max(0, min(width - 1, int(round(x1 * width))))
    top = max(0, min(height - 1, int(round(y1 * height))))
    right = max(1, min(width, int(round(x2 * width))))
    bottom = max(1, min(height, int(round(y2 * height))))
    if right - left < 2 or bottom - top < 2:
        return None
    return frame[top:bottom, left:right]


def encode_png_base64(image: np.ndarray, quality: int = 80) -> str:
    """把图像编码成 base64 JPEG（用 JPEG 而不是 PNG：深度伪彩图 PNG 会大 5~10 倍）。"""
    import cv2

    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def pixelate(image: np.ndarray, blocks: int = 8) -> np.ndarray:
    """马赛克：缩小到 blocks×blocks 再放大回去（不可逆，用于隐私打码）。"""
    import cv2

    height, width = image.shape[:2]
    if height < 2 or width < 2:
        return image
    blocks = max(2, min(blocks, height, width))
    small = cv2.resize(image, (blocks, blocks), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def blur_region(image: np.ndarray, strength: int = 15) -> np.ndarray:
    """高斯模糊（强度必须是奇数）。"""
    import cv2

    kernel = max(3, int(strength) | 1)
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def mask_faces_in_frame(frame: np.ndarray, faces: Sequence[Dict[str, Any]],
                        mode: str = "blur", strength: int = 15,
                        padding: float = 1.3) -> np.ndarray:
    """把检测到的人脸区域打码/模糊（就地修改传入帧的副本）。

    为什么打码要服务端做而不是前端画：
        告警截图也走服务端生成 —— 只在前端打码等于"直播看不到、截图里全都有"，
        这种"看起来打了码"的状态比完全不打码更危险。
    """
    if not faces:
        return frame
    height, width = frame.shape[:2]
    for face in faces:
        bbox = face.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(value) for value in bbox]
        pad_x = (x2 - x1) * (padding - 1.0) / 2.0
        pad_y = (y2 - y1) * (padding - 1.0) / 2.0
        left = max(0, int((x1 - pad_x) * width))
        top = max(0, int((y1 - pad_y) * height))
        right = min(width, int((x2 + pad_x) * width))
        bottom = min(height, int((y2 + pad_y) * height))
        if right - left < 2 or bottom - top < 2:
            continue
        patch = frame[top:bottom, left:right]
        frame[top:bottom, left:right] = pixelate(patch, 8) if mode == "pixelate" \
            else blur_region(patch, strength)
    return frame
