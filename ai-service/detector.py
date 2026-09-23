#   YOLO 姿态推理 + 睡岗/离岗行为判定
#
# ============================================================================
# 为什么必须用姿态模型（yolov8n-pose）而不是普通检测模型（yolov8n）？
# ============================================================================
# 普通检测模型只输出 "person" 这个框。一个人正常坐着、低头、趴桌子，
# 框的位置和大小几乎一样，模型无法区分 —— 所以**检测框里根本没有"睡觉"这个信息**。
#
# 业界三种做法：
#   方案 A：训练多类别模型，人工标注 normal_person / sleeping_person。
#           需要采集标注数百到上千张睡姿图，且对"闭眼坐着"这类隐性睡姿效果差。
#   方案 B（本项目采用）：用姿态模型拿到 17 个人体关键点，再用几何规则判断：
#           头低于肩=趴桌、头几乎贴肩=伏案、双耳高度差大=歪头。
#           无需额外标注数据，判定依据可解释，精度高。
#   方案 C：检测到人后裁剪上半身，接轻量分类网络（MobileNetV3）判断睡/醒。
#           精度最高但要训练部署第二个模型，工程复杂。
#
# ============================================================================
# 关于误报（工业现场最关心的问题）
# ============================================================================
# "弯腰捡东西""低头看手机"在单帧上和睡姿很像。所以：
#   1. 单帧只视为"疑似"，必须**持续**超过阈值秒数才真正报警（见 DurationAlarmGate）
#   2. 阈值全部可配置，现场可按岗位调整
# 这是避免工人正常动作触发误报的关键。

from __future__ import annotations

import math
import threading
import time
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# COCO 17 关键点索引
# ---------------------------------------------------------------------------
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12

# 完整 COCO 关键点个数。
# 本项目的精简模型只用前 7 个（鼻 0 / 双眼 1,2 / 双耳 3,4 / 双肩 5,6），
# 索引与 COCO 完全一致 —— 这样睡岗判定规则一行都不用改。
# 髋(11)/膝(13,14) 只服务于 classify_posture 的"躺卧/就坐"标签，
# 7 点模型下取不到，会安全退化成"站立"，属于预期行为而非缺陷。
COCO_KEYPOINT_COUNT = 17

# 关键点置信度低于该值视为不可用（遮挡/出画面）
KEYPOINT_MIN_CONF = 0.30

# ---------------------------------------------------------------------------
# NMS 的 IoU 阈值（配置项 YOLO_IOU）
# ---------------------------------------------------------------------------
# 含义：两个检测框重叠比例超过该值就视为同一个目标，只保留置信度高的那个。
#
# 为什么值得单独做成配置（旧版硬编码在 ONNX 后端里，外部无法调整）：
#   阈值偏小会把**真实的人**当成重复框删掉，人越密、遮挡越多越严重。
#   实测（教室场景 1920x1080，imgsz=1280，同一帧）：
#       iou=0.45 → 检出 21 人
#       iou=0.85 → 检出 26 人        （多检出 24%）
#   而 imgsz=640 时两者都是 8~9 人 —— 小目标压根没检出，谈不上被 NMS 删。
#   → 只有在分辨率提上来之后，NMS 阈值才会成为瓶颈，所以它必须能和 YOLO_IMGSZ 一起调。
#
# 为什么默认取 0.70：这是 ultralytics 自己的默认值。
#   旧版 ONNX 后端写死 0.45，而 PyTorch 后端实际用的是 ultralytics 的 0.70，
#   两个后端行为不一致，会让“ONNX 与 PyTorch 判定等价”这个验收前提在高分辨率下不再成立。
#   统一到 0.70 消除这个隐性差异。
DEFAULT_IOU_THRESHOLD = 0.70


# ===========================================================================
# 姿态判定（纯几何规则，可解释）
# ===========================================================================
def _visible(keypoints: Sequence[Sequence[float]], index: int) -> Optional[Tuple[float, float]]:
    """返回归一化坐标 (x, y)；关键点不可信时返回 None。"""
    if index >= len(keypoints):
        return None
    point = keypoints[index]
    if len(point) < 3:
        return None
    x, y, conf = float(point[0]), float(point[1]), float(point[2])
    if conf < KEYPOINT_MIN_CONF:
        return None
    return x, y


def evaluate_sleeping_posture(
    keypoints: Sequence[Sequence[float]],
    *,
    head_drop_ratio: float = 0.15,
    tilt_ratio: float = 0.35,
) -> Tuple[bool, str]:
    """根据关键点几何关系判断是否呈睡姿。

    返回 (是否睡姿, 判定依据)。依据会写入日志，方便现场调参和事后追溯。
    """
    nose = _visible(keypoints, NOSE)
    left_shoulder = _visible(keypoints, LEFT_SHOULDER)
    right_shoulder = _visible(keypoints, RIGHT_SHOULDER)

    # 鼻和双肩缺一不可，否则宁可判 unknown 也不要误报
    if nose is None or left_shoulder is None or right_shoulder is None:
        return False, "keypoints_insufficient"

    shoulder_y = mean([left_shoulder[1], right_shoulder[1]])
    shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
    if shoulder_width < 1e-6:
        return False, "shoulder_width_invalid"

    head_offset = shoulder_y - nose[1]

    # 规则 1：鼻子低于肩线 → 趴桌睡（最典型的睡姿）
    if head_offset <= 0:
        return True, "head_below_shoulder"

    # 规则 2：头几乎贴在肩上 → 伏案 / 点头睡
    if head_offset < head_drop_ratio * shoulder_width:
        return True, "head_dropped"

    # 规则 3：双耳高度差过大 → 头明显歪斜（瘫在椅子上）
    left_ear = _visible(keypoints, LEFT_EAR)
    right_ear = _visible(keypoints, RIGHT_EAR)
    if left_ear is not None and right_ear is not None:
        if abs(left_ear[1] - right_ear[1]) > tilt_ratio * shoulder_width:
            return True, "head_tilted"

    return False, "normal_posture"


def classify_posture(keypoints: Optional[Sequence[Sequence[float]]], bbox: Sequence[float]) -> str:
    """粗分姿态，用于前端显示与统计。"""
    if not keypoints:
        return "unknown"

    sleeping, _ = evaluate_sleeping_posture(keypoints)
    if sleeping:
        return "sleeping"

    x1, y1, x2, y2 = bbox
    width = max(abs(x2 - x1), 1e-6)
    height = max(abs(y2 - y1), 1e-6)
    if width / height > 1.4:
        return "lying"

    # 髋/膝只在完整 COCO 模型里存在。精简模型（7 点）取不到这两个点，
    # 于是自然退化成后面的 "standing"，而不是抛异常或给出错误标签 ——
    # 这里显式判断而不是依赖 _visible 的越界保护，是为了让"少一个标签"这件事
    # 在代码里看得见，不至于被后来的人当成 bug 去查。
    if len(keypoints) >= COCO_KEYPOINT_COUNT:
        hip = _visible(keypoints, LEFT_HIP) or _visible(keypoints, RIGHT_HIP)
        knee = _visible(keypoints, 13) or _visible(keypoints, 14)
        if hip is not None and knee is not None and knee[1] <= hip[1] + 0.02:
            return "sitting"
    return "standing"


# ===========================================================================
# 真实推理封装
# ===========================================================================
class PoseDetector:
    """封装 ultralytics YOLO 姿态模型。

    注意：模型加载要数秒，必须复用同一实例，不要每帧新建。
    predict 不是线程安全的，多路摄像头并发时必须加锁，否则会踩 torch 线程问题。
    """

    def __init__(
        self,
        weights: str = "models/yolov8n-pose.pt",
        device: Optional[str] = None,
        confidence_threshold: float = 0.35,
        image_size: int = 640,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    ):
        from ultralytics import YOLO

        self.weights = weights
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.iou_threshold = iou_threshold
        self._lock = threading.Lock()
        self.model = YOLO(weights)

        if device is None:
            try:
                import torch

                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device

    def describe(self) -> Dict[str, Any]:
        """返回后端信息，用于启动日志与指标上报。"""
        import torch

        return {
            "backend": "pytorch",
            "torch_version": torch.__version__,
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "imgsz": self.image_size,
            "iou_threshold": self.iou_threshold,
        }

    def detect(self, frame: np.ndarray, metrics=None) -> List[Dict[str, Any]]:
        """对单帧推理，返回**归一化坐标**的检测结果。

        metrics: 传入 CameraMetrics 时会记录耗时统计（可选，便于解耦）。
        """
        height, width = frame.shape[:2]
        if width == 0 or height == 0:
            return []

        started = time.perf_counter()
        with self._lock:
            results = self.model.predict(
                frame,
                device=self.device,
                conf=self.confidence_threshold,
                # 显式传入，不依赖 ultralytics 的默认值：
                # 以前 ONNX 后端写死 0.45、这里用默认 0.70，两个后端行为不一致。
                iou=self.iou_threshold,
                imgsz=self.image_size,
                verbose=False,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        if metrics is not None:
            metrics.inference_total.add(elapsed_ms)

        if not results:
            return []

        result = results[0]

        # ultralytics 会给出分段耗时（毫秒），比只看总耗时更有诊断价值：
        # 预处理慢 → 输入尺寸或 letterbox 有问题；网络慢 → 该换小模型或上 TensorRT。
        if metrics is not None:
            speed = getattr(result, "speed", None) or {}
            metrics.inference_preprocess.add(float(speed.get("preprocess", 0.0)))
            metrics.inference_network.add(float(speed.get("inference", 0.0)))
            metrics.inference_postprocess.add(float(speed.get("postprocess", 0.0)))

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        keypoints_data = None
        if result.keypoints is not None and result.keypoints.data is not None:
            keypoints_data = result.keypoints.data.cpu().numpy()

        detections: List[Dict[str, Any]] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        names = result.names or {}

        for index in range(len(xyxy)):
            x1, y1, x2, y2 = (float(value) for value in xyxy[index])
            # 裁剪到画面内，避免归一化后出现 <0 或 >1 的坐标
            x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
            y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
            normalized = [x1 / width, y1 / height, x2 / width, y2 / height]

            keypoints: Optional[List[List[float]]] = None
            if keypoints_data is not None and index < len(keypoints_data):
                keypoints = [
                    [float(point[0]) / width, float(point[1]) / height, float(point[2])]
                    for point in keypoints_data[index]
                ]

            detections.append(
                {
                    "label": names.get(classes[index], "person"),
                    "confidence": float(confidences[index]),
                    "bbox": normalized,
                    "posture": classify_posture(keypoints, normalized),
                    "keypoints": keypoints,
                }
            )
        return detections


# ===========================================================================
# 状态机：把"单帧疑似"升级为"持续告警"
# ===========================================================================
class DurationAlarmGate:
    """持续时长门限（抑制误报的核心部件）。

    只有条件**连续保持**超过 threshold_seconds 才判定告警；
    并且同一事件在 cooldown_seconds 内只会触发一次，避免刷屏。
    """

    def __init__(self, threshold_seconds: float = 10.0, cooldown_seconds: float = 30.0):
        self.threshold_seconds = threshold_seconds
        self.cooldown_seconds = cooldown_seconds
        self._active_since: Optional[float] = None
        self._last_fired: float = 0.0

    def update(self, condition: bool, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now

        if not condition:
            self._active_since = None
            return False

        if self._active_since is None:
            self._active_since = now
            return False

        if now - self._active_since < self.threshold_seconds:
            return False

        if now - self._last_fired < self.cooldown_seconds:
            return False

        self._last_fired = now
        return True

    @property
    def sustained_seconds(self) -> float:
        if self._active_since is None:
            return 0.0
        return time.time() - self._active_since


class StillnessTracker:
    """判定目标是否连续保持静止。

    为什么必须加这一层：
        低头看屏幕的人其实一直在小幅晃动 —— 打字、翻页、转头看键盘、抬手。
        只看"头肩几何关系"会把这些人误判为睡岗。
        而真正睡着的人头部几乎完全不动。所以"是否持续静止"是把
        「伏案工作」和「趴桌睡觉」区分开最有效的信号，也是压低误报的关键。

    实现要点：
        1. 参考点优先取鼻子（头部姿态最能反映睡没睡），
           取不到则用双肩中点，再退到检测框中心。
           **始终只维护 1 个参考点**，避免在"有关键点/无关键点"之间来回切换
           导致静止计时被反复清零、永远达不到阈值。
        2. 位移用肩宽归一化，消除"人离摄像头远近"造成的尺度差异 ——
           否则远处的人走 1 个像素就算动，近处的人动很多还不算动。
        3. 只要位移超过阈值就立刻重置计时，必须**连续**静止够久才算数。
    """

    def __init__(self, motion_threshold: float = 0.06, still_seconds: float = 10.0):
        self.motion_threshold = motion_threshold
        self.still_seconds = still_seconds
        self._last_point: Optional[Tuple[float, float]] = None
        self._last_scale: float = 0.0
        self._still_since: Optional[float] = None
        # 记录最近一次 update 使用的时间戳。
        # still_duration 必须基于这个时间戳而不是 time.time()，
        # 否则调用方传入自定义 now（例如离线回放或单元测试）时，
        # 判定用的是传入时间、而对外汇报的时长用的是真实时钟，两者会打架。
        self._last_update_at: float = 0.0
        self.last_motion: float = 0.0

    @staticmethod
    def _reference_point(
        keypoints: Optional[Sequence[Sequence[float]]],
        bbox: Sequence[float],
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        """返回 (参考点, 尺度基准)。二者都取不到时返回 (None, 0)。"""
        bbox_width = abs(bbox[2] - bbox[0]) if bbox and len(bbox) == 4 else 0.0
        fallback_scale = bbox_width if bbox_width > 1e-6 else 0.2

        if keypoints:
            nose = _visible(keypoints, NOSE)
            left = _visible(keypoints, LEFT_SHOULDER)
            right = _visible(keypoints, RIGHT_SHOULDER)
            shoulder_width = abs(left[0] - right[0]) if (left and right) else 0.0
            scale = shoulder_width if shoulder_width > 1e-6 else fallback_scale

            if nose is not None:
                return nose, scale
            if left is not None and right is not None:
                return ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0), scale

        if bbox and len(bbox) == 4:
            return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0), fallback_scale
        return None, 0.0

    def update(
        self,
        keypoints: Optional[Sequence[Sequence[float]]],
        bbox: Sequence[float],
        now: Optional[float] = None,
    ) -> bool:
        """喂入当前帧目标位置，返回"是否已连续静止够久"。"""
        now = time.time() if now is None else now
        self._last_update_at = now
        point, scale = self._reference_point(keypoints, bbox)

        if point is None:
            # 拿不到目标位置：保守判为"不静止"，宁可漏报也不要误报
            self._last_point = None
            self._still_since = None
            self.last_motion = 0.0
            return False

        if self._last_point is None:
            self._last_point = point
            self._last_scale = scale
            self._still_since = now
            self.last_motion = 0.0
            return False

        # 用上一帧的尺度做归一化，避免尺度本身变化引入伪位移
        motion = math.hypot(point[0] - self._last_point[0], point[1] - self._last_point[1])
        motion /= max(self._last_scale, 1e-6)

        self._last_point = point
        self._last_scale = scale
        self.last_motion = motion

        if motion > self.motion_threshold:
            # 动了，重新计时
            self._still_since = now
            return False

        if self._still_since is None:
            self._still_since = now
        return (now - self._still_since) >= self.still_seconds

    @property
    def still_duration(self) -> float:
        if self._still_since is None:
            return 0.0
        return max(0.0, self._last_update_at - self._still_since)

    def reset(self) -> None:
        self._last_point = None
        self._last_scale = 0.0
        self._still_since = None
        self.last_motion = 0.0


class OffDutyRegionDetector:
    """离岗判定：指定区域（ROI）内连续无人超过阈值。

    ROI 用归一化多边形坐标，便于前端在画面上拖拽配置后直接下发。
    roi 为空时退化为"整个画面无人"。
    """

    def __init__(
        self,
        roi: Optional[List[List[float]]] = None,
        threshold_seconds: float = 60.0,
        cooldown_seconds: float = 60.0,
    ):
        self.roi = roi or []
        self.gate = DurationAlarmGate(threshold_seconds=threshold_seconds, cooldown_seconds=cooldown_seconds)

    def _in_roi(self, bbox: Sequence[float]) -> bool:
        if not self.roi:
            return True
        # 用检测框底部中心（人的落脚点）判断，比几何中心更符合"人在不在岗位"
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = bbox[3]
        polygon = np.array(self.roi, dtype=np.float32)
        return cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0

    def update(self, detections: Iterable[Dict[str, Any]]) -> bool:
        persons_in_roi = 0
        for item in detections:
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            if self._in_roi(bbox):
                persons_in_roi += 1
        # 岗位没人 → 条件成立
        return self.gate.update(persons_in_roi == 0)


# ===========================================================================
# 截图标注与编码
# ===========================================================================
def annotate_frame(
    frame: np.ndarray,
    detections: Iterable[Dict[str, Any]],
    *,
    banner: str = "",
    highlight_sleeping: bool = True,
) -> np.ndarray:
    """在截图上绘制检测框与标签，让截图能自解释"为什么报警"。

    注意：cv2.putText 不支持中文（会显示成 ???），所以图上文字统一用英文/数字，
    中文说明放在数据库字段和前端界面里。
    """
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    for item in detections:
        bbox = item.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (
            int(bbox[0] * width),
            int(bbox[1] * height),
            int(bbox[2] * width),
            int(bbox[3] * height),
        )
        posture = str(item.get("posture") or "unknown")
        is_sleeping = posture == "sleeping"
        color = (0, 0, 255) if (is_sleeping and highlight_sleeping) else (0, 200, 0)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{item.get('label', 'person')} {float(item.get('confidence', 0.0)):.2f} {posture}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - text_h - 8)), (x1 + text_w + 6, y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, max(text_h + 3, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if banner:
        cv2.rectangle(canvas, (0, 0), (width, 34), (0, 0, 0), -1)
        cv2.putText(canvas, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return buffer.tobytes()


# ===========================================================================
# 推理后端工厂：一行配置就能切换 PyTorch / ONNX
# ===========================================================================
def create_detector(
    weights: str = "models/yolov8n-pose.pt",
    backend: str = "auto",
    device: Optional[str] = None,
    num_threads: Optional[int] = None,
    providers: Optional[Sequence[str]] = None,
    imgsz: int = 640,
    confidence_threshold: float = 0.35,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    kpt_shape: Optional[Sequence[int]] = None,
):
    """按配置创建推理后端，返回对象都实现统一接口 detect(frame, metrics=None)。

    backend:
        auto      —— 按权重文件扩展名自动判断
                     （.onnx → ONNX Runtime，.engine → TensorRT，其余 → PyTorch）
        pytorch   —— 强制用 PyTorch（需要 GPU 且装了 torch）
        onnx      —— 强制用 ONNX Runtime（部署到无 PyTorch 的工控机时用这个）
        tensorrt  —— 强制用 TensorRT 引擎（.engine；最快，但引擎与 GPU/TRT 版本绑定）

    iou_threshold:
        NMS 的 IoU 阈值（配置项 YOLO_IOU）。**必须两个后端都传**，
        否则 ONNX 与 PyTorch 的检出结果会不一致，
        “换后端不影响判定”这个前提就不成立了。

    kpt_shape:
        关键点形状，如 (7, 3)。留 None 时按 ONNX_KPT_SHAPE 环境变量取值，
        都没有则从模型输出通道数自动推断。三个后端都会据此严格校验模型，
        通道数对不上会直接抛错 —— 防止把检测模型当成姿态模型加载。

    为什么用工厂而不是让调用方自己判断：
        拉流、告警、指标上报都不应该关心底层是哪个框架。
        把差异收口在这一个函数里，加 TensorRT 就只是下面多一个 if 分支
        （这也是当初把这条注释写在这里的原因）。
    """
    resolved = backend
    if backend == "auto":
        suffix = str(weights).lower()
        if suffix.endswith(".onnx"):
            resolved = "onnx"
        elif suffix.endswith(".engine"):
            resolved = "tensorrt"
        else:
            resolved = "pytorch"

    if resolved == "tensorrt":
        # 延迟导入：纯 ONNX/CPU 的部署环境不装 tensorrt，不能因此崩在模块导入期
        from tensorrt_backend import TensorRTPoseBackend

        return TensorRTPoseBackend(
            weights=weights,
            imgsz=imgsz,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            kpt_shape=kpt_shape,
        )

    if resolved == "onnx":
        # 延迟导入：纯 ONNX 部署环境里不需要装 onnxruntime 之外的推理框架
        from onnx_backend import OnnxPoseBackend

        return OnnxPoseBackend(
            weights=weights,
            providers=providers,
            num_threads=num_threads,
            imgsz=imgsz,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            kpt_shape=kpt_shape,
        )

    return PoseDetector(
        weights=weights,
        device=device,
        confidence_threshold=confidence_threshold,
        image_size=imgsz,
        iou_threshold=iou_threshold,
    )


# ===========================================================================
# 兼容旧接口（保持既有调用与测试可用）
# ===========================================================================
class Detector:
    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold

    def analyze_detections(self, detections: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        valid = []
        for item in detections or []:
            if not isinstance(item, dict):
                continue
            score = float(item.get("confidence", 0.0) or 0.0)
            if score < self.confidence_threshold:
                continue
            valid.append(item)

        person_count = sum(1 for item in valid if str(item.get("class_name") or item.get("class", "")).lower() == "person")
        return {
            "person_count": person_count,
            "detections": valid,
            "status": "ok" if person_count >= 0 else "warning",
        }

    def is_sleeping(self, keypoints: Optional[Dict[str, Dict[str, float]]] = None, *, head_y: Optional[float] = None, shoulder_y: Optional[float] = None, vertical_motion: Optional[float] = None) -> bool:
        if keypoints:
            nose = keypoints.get("nose")
            left_shoulder = keypoints.get("left_shoulder")
            right_shoulder = keypoints.get("right_shoulder")
            if nose and left_shoulder and right_shoulder:
                shoulder_y = mean([left_shoulder.get("y", 0.0), right_shoulder.get("y", 0.0)])
                if nose.get("y", 0.0) >= shoulder_y:
                    return True

        if head_y is not None and shoulder_y is not None:
            return head_y >= shoulder_y

        if vertical_motion is not None:
            return abs(vertical_motion) < 0.02

        return False


class OffDutyDetector:
    def __init__(self, roi: Optional[List[tuple]] = None, empty_threshold_sec: int = 60):
        self.roi = roi or []
        self.empty_threshold_sec = empty_threshold_sec
        self.empty_since = None

    def update(self, person_count: int, now: float):
        if person_count <= 0:
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= self.empty_threshold_sec:
                return {"type": "off_duty", "duration_sec": now - self.empty_since}
        else:
            self.empty_since = None
        return None

