"""姿态识别任务：把项目既有的姿态/睡岗能力接进多模型框架。

============================================================================
与既有代码的关系：**不重复造轮子，也不重复推理**
============================================================================
姿态检测本来就是本项目的主链路（`detector.create_detector` + 17 关键点 + 几何规则），
所以这个任务有两种取数方式：

    1. 实时链路里：直接用 `context.detections`
       —— 那是主链路这一帧**已经算好**的结果，复用它的意义是
          "多模型不额外花一份检测算力"（CPU 上一次 1280 的检测要 190ms）。
    2. 独立运行（自检脚本、按需分析）：自己 `create_detector` 跑一遍。

两种方式产出的结构完全一致，所以前端与后端不需要区分。

============================================================================
关键点要不要上报？
============================================================================
默认**不报**（`POSE_INCLUDE_KEYPOINTS=0`）：17 点 × 3 值 × 64 人 ≈ 12KB/帧，
4fps × 5 路 ≈ 240KB/s，只为了画骨架而把内网打满不划算。
需要画骨架时把它设成 1（或直接看视频页的检测框叠加，那里本来就有关键点）。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np

from tasks.base import BaseTask, TaskContext
from tasks.settings import TaskSettings


class PoseTask(BaseTask):
    name = "pose"
    title = "姿态识别"

    def __init__(self, settings: TaskSettings, detector: Any = None) -> None:
        super().__init__(settings)
        self.detector = detector
        self._owns_detector = detector is None
        self.reason = "" if detector is not None else "尚未加载"

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.detector is not None:
            # 主链路已经加载好了，直接复用（同一份模型实例，省内存也省显存）
            self.available = True
            self.reason = ""
            self._loaded = True
            return
        try:
            from detector import create_detector

            threads = os.getenv("ONNX_NUM_THREADS", "").strip()
            providers = os.getenv("ONNX_PROVIDERS", "").strip()
            kpt_shape_env = os.getenv("ONNX_KPT_SHAPE", "").strip()
            kpt_shape = None
            if "," in kpt_shape_env:
                left, right = kpt_shape_env.split(",", 1)
                kpt_shape = (int(left), int(right))

            self.detector = create_detector(
                weights=os.getenv("YOLO_WEIGHTS", self.settings.yolo_weights),
                backend=os.getenv("INFERENCE_BACKEND", "auto"),
                num_threads=int(threads) if threads else None,
                providers=[item.strip() for item in providers.split(",") if item.strip()] or None,
                imgsz=int(os.getenv("YOLO_IMGSZ", "640")),
                confidence_threshold=float(os.getenv("YOLO_CONF", "0.35")),
                iou_threshold=float(os.getenv("YOLO_IOU", "0.70")),
                kpt_shape=kpt_shape,
            )
            self.available = True
            self.reason = ""
            self._loaded = True
        except Exception as error:  # noqa: BLE001
            self.detector = None
            self.mark_unavailable(
                f"姿态模型加载失败（{type(error).__name__}: {error}）→ "
                f"检查 YOLO_WEIGHTS={os.getenv('YOLO_WEIGHTS', '')} 是否存在"
            )

    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        if context.detections is not None:
            detections = context.detections
            source = "main_pipeline"
        elif self.detector is not None:
            detections = self.detector.detect(frame)
            source = "task"
        else:
            return {"skipped": True, "reason": self.reason}

        postures: Dict[str, int] = {}
        sleeping: List[Dict[str, Any]] = []
        keypoints: List[Dict[str, Any]] = []
        for index, detection in enumerate(detections):
            posture = str(detection.get("posture") or "unknown")
            postures[posture] = postures.get(posture, 0) + 1
            if posture == "sleeping":
                sleeping.append({
                    "index": index,
                    "bbox": detection.get("bbox"),
                    "confidence": detection.get("confidence"),
                })
            if self.settings.pose_include_keypoints and detection.get("keypoints"):
                keypoints.append({"index": index, "bbox": detection.get("bbox"),
                                  "points": detection.get("keypoints")})

        payload: Dict[str, Any] = {
            "source": source,
            "count": len(detections),
            "postures": postures,
            "sleeping_candidates": len(sleeping),
            "sleeping": sleeping[:8],          # 最多带 8 个，避免 payload 膨胀
        }
        if self.settings.pose_include_keypoints:
            payload["keypoints"] = keypoints
        return payload

    def close(self) -> None:
        # 只关闭自己创建的 detector；主链路那份由 stream_puller 负责
        if self._owns_detector and self.detector is not None:
            closer = getattr(self.detector, "close", None)
            if callable(closer):
                closer()

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info["include_keypoints"] = self.settings.pose_include_keypoints
        if self.detector is not None and hasattr(self.detector, "describe"):
            info["detector"] = self.detector.describe()
        return info
