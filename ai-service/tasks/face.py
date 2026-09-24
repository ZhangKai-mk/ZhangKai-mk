"""人脸检测任务（**只做检测与可选打码，不做身份识别**）。

============================================================================
⚠️ 为什么这个任务刻意不做"人脸识别"（认出是谁）
============================================================================
本项目的讲解稿里有一条明确的设计立场（`docs/项目讲解稿.md`）：
    「为什么不用人脸识别判断闭眼？—— 隐私阻力大，骨架只看姿态，
      不采集人脸信息，也不受光照和口罩影响。」
工业现场装人脸识别的合规阻力很大（人脸属于敏感个人信息，需要单独告知同意）。

所以这个任务只回答两个问题：
    1. 画面里有哪些人脸（bbox + 置信度）
    2. **要不要把它们打码**（`FACE_MASK=1` 时服务端直接模糊/马赛克）

打码这件事必须服务端做：告警截图是服务端生成的，
只在前端打码等于"直播看不到、截图里全都有"，比完全不打码更危险。

============================================================================
三种检测后端，按可用性自动降级
============================================================================
    yunet     —— OpenCV 自带的 DNN 人脸检测器（cv2.FaceDetectorYN），精度最好、
                 模型只有 340KB。缺点：模型文件要从 opencv_zoo 下载（本机
                 raw.githubusercontent.com 不通，通常拿不到，需要手工拷进来）。
    mediapipe —— pip 安装即自带 .tflite 模型，完全离线可用。缺点：包较大。
    haar      —— **随 opencv 一起安装的级联分类器**，零下载、永远可用，
                 但侧脸/遮挡/小脸漏检明显。作为"至少有个结果"的兜底。

后端顺序由 `FACE_BACKEND=auto|yunet|mediapipe|haar` 决定，`auto` 按上面的顺序探测。
`describe()` 与 `/api/v1/analysis/tasks` 里会写明**实际用的是哪个后端**——
"以为在用 yunet，其实在跑 haar" 是这类任务最典型的隐性偏差。
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tasks.base import BaseTask, TaskContext, mask_faces_in_frame
from tasks.settings import TaskSettings, resolve_weight

# YuNet 官方模型地址（拿不到也没关系，会自动降级）
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


class FaceTask(BaseTask):
    name = "face"
    title = "人脸检测（可选打码）"

    def __init__(self, settings: TaskSettings) -> None:
        super().__init__(settings)
        self.backend = ""
        self.detector = None
        self.reason = "尚未加载"
        self._image_size: Tuple[int, int] = (0, 0)
        # 推理锁：**必须有**。
        # 每路摄像头一个线程，但探测器实例是全局共享的，而
        # `cv2.FaceDetectorYN` 不是线程安全的（内部复用输入/输出缓冲）。
        # 不加锁的表现（本机实测）：多路同时进人脸检测时
        # `OpenCV(5.0.0) dnn/src/net_impl2.cpp:1319: error: (-215:Assertion failed)
        #  buf.shape() == m.shape() in function 'forwardGraph'`，任务直接失败。
        # 更隐蔽的是 `setInputSize` 与 `detect` 之间的竞态：A 摄像头刚把输入尺寸
        # 设成自己的，B 摄像头就拿 B 的帧去检测 —— 不报错，但框会**错位**。
        # 人脸只有 0.5fps，串行化点开销可以忽略（实测 P50 ≈ 190ms，占用率 \u003c 60%）。
        self._infer_lock = threading.Lock()

    # ------------------------------------------------------------------
    def load(self) -> None:
        requested = self.settings.face_backend
        order = {
            "auto": ("yunet", "mediapipe", "haar"),
            "yunet": ("yunet",),
            "mediapipe": ("mediapipe",),
            "haar": ("haar",),
        }.get(requested, ("yunet", "mediapipe", "haar"))

        attempts: List[str] = []
        for candidate in order:
            ok, detail = self._try_backend(candidate)
            attempts.append(f"{candidate}: {detail}")
            if ok:
                self.backend = candidate
                self.available = True
                self.reason = ""
                self._loaded = True
                print(f"  人脸检测后端：{candidate}（{detail}）")
                return

        self.mark_unavailable("没有人脸检测后端可用 → " + "；".join(attempts))

    def _try_backend(self, name: str) -> Tuple[bool, str]:
        try:
            if name == "yunet":
                return self._load_yunet()
            if name == "mediapipe":
                return self._load_mediapipe()
            if name == "haar":
                return self._load_haar()
        except Exception as error:  # noqa: BLE001
            return False, f"{type(error).__name__}: {error}"
        return False, "未知后端"

    # ---------------- yunet ----------------
    def _load_yunet(self) -> Tuple[bool, str]:
        import cv2

        if not hasattr(cv2, "FaceDetectorYN"):
            return False, "当前 opencv 没有 FaceDetectorYN（需要 4.5.4+）"
        path = resolve_weight(self.settings.face_model)
        if not path.exists():
            downloaded = self._download_yunet(path)
            if not downloaded:
                return False, f"模型缺失且下载失败（{path.name}）"
        self.detector = cv2.FaceDetectorYN.create(
            str(path), "", (320, 320), self.settings.face_min_score, 0.3, 5000,
        )
        return True, f"模型 {path.name}"

    @staticmethod
    def _download_yunet(path) -> bool:
        """尽力下载 YuNet 模型；失败返回 False（调用方会降级到 mediapipe/haar）。"""
        import urllib.error
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(YUNET_URL, timeout=20) as response:
                payload = response.read()
        except (urllib.error.URLError, TimeoutError, OSError):
            return False
        if len(payload) < 100_000:      # 下到的是 HTML 错误页而不是模型
            return False
        path.write_bytes(payload)
        return True

    # ---------------- mediapipe ----------------
    def _load_mediapipe(self) -> Tuple[bool, str]:
        import mediapipe as mp

        self.detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=self.settings.face_min_score,
        )
        return True, f"mediapipe {getattr(mp, '__version__', '')}"

    # ---------------- haar ----------------
    def _load_haar(self) -> Tuple[bool, str]:
        import cv2

        cascade_path = ""
        data = getattr(cv2, "data", None)
        if data is not None and hasattr(data, "haarcascades"):
            import os

            cascade_path = os.path.join(data.haarcascades, "haarcascade_frontalface_default.xml")
        if not cascade_path or not os.path.exists(cascade_path):
            return False, "opencv 未附带 haar 级联文件"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            return False, "级联文件加载失败"
        return True, "opencv 自带 haar（精度最低，但零下载）"

    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        if self.detector is None:
            return {"skipped": True, "reason": self.reason}

        # 整个"设输入尺寸 + 前向"必须在锁内（锁的理由见 __init__）
        with self._infer_lock:
            if self.backend == "yunet":
                faces = self._detect_yunet(frame)
            elif self.backend == "mediapipe":
                faces = self._detect_mediapipe(frame)
            else:
                faces = self._detect_haar(frame)

        payload: Dict[str, Any] = {
            "backend": self.backend,
            "count": len(faces),
            "faces": faces,
            "masked": False,
        }
        if self.settings.face_mask and faces:
            # 打码后的帧由 runner 缓存给告警截图用；这里只报告"已经打码了"
            payload["masked"] = True
            payload["mask"] = {"mode": self.settings.face_mask_mode,
                               "strength": self.settings.face_mask_strength}
        return payload

    # ---------------- 各后端的检测实现（统一输出归一化 xyxy）----------------
    def _detect_yunet(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        import cv2

        height, width = frame.shape[:2]
        if self._image_size != (width, height):
            self.detector.setInputSize((width, height))   # 尺寸变了必须重设，否则检出全错位
            self._image_size = (width, height)
        _, raw = self.detector.detect(frame)
        faces: List[Dict[str, Any]] = []
        if raw is None:
            return faces
        for row in raw:
            x, y, w, h = [float(value) for value in row[:4]]
            score = float(row[-1])
            faces.append({
                "bbox": [round(max(0.0, x / width), 4), round(max(0.0, y / height), 4),
                         round(min(1.0, (x + w) / width), 4), round(min(1.0, (y + h) / height), 4)],
                "score": round(score, 4),
            })
        return faces

    def _detect_mediapipe(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        import cv2

        height, width = frame.shape[:2]
        result = self.detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces: List[Dict[str, Any]] = []
        for detection in (result.detections or []):
            box = detection.location_data.relative_bounding_box
            x1 = max(0.0, box.xmin)
            y1 = max(0.0, box.ymin)
            x2 = min(1.0, box.xmin + box.width)
            y2 = min(1.0, box.ymin + box.height)
            if x2 <= x1 or y2 <= y1:
                continue
            faces.append({
                "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                "score": round(float(detection.score[0]), 4),
            })
        return faces

    def _detect_haar(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        import cv2

        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)      # 逆光/偏暗场景下显著提升召回
        boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24),
        )
        faces: List[Dict[str, Any]] = []
        for x, y, w, h in boxes:
            faces.append({
                "bbox": [round(x / width, 4), round(y / height, 4),
                         round((x + w) / width, 4), round((y + h) / height, 4)],
                # haar 不给置信度，用固定值占位并注明，避免前端出现"深信度"的错觉
                "score": 0.0,
                "score_note": "haar 不提供置信度",
            })
        return faces

    # ------------------------------------------------------------------
    def mask(self, frame: np.ndarray, faces: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
        """对给定帧打码（供告警截图使用）。faces 为空时用最近一次的检测结果。"""
        if not self.settings.face_mask:
            return frame
        targets = faces if faces is not None else getattr(self, "_last_faces", [])
        return mask_faces_in_frame(frame, targets, mode=self.settings.face_mask_mode,
                                   strength=self.settings.face_mask_strength,
                                   padding=self.settings.face_padding)

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "backend": self.backend or self.settings.face_backend,
            "mask": self.settings.face_mask,
            "mask_mode": self.settings.face_mask_mode,
            "identity_recognition": False,   # 显式声明：不做身份识别
            "model": self.settings.face_model if self.backend == "yunet" else self.backend,
        })
        return info
