"""深度估计任务（YOLO-Depth / ultraalytics `-depth` 权重）。

============================================================================
这个任务给项目带来什么
============================================================================
原本只有「人有没有睡/在不在岗」这类**二维**结论。加上单目深度之后可以回答：
    · 画面里的人是"近处还是远处"（远近分布、最近的人有多远）
    · 有没有人越过了某个距离门限（配合工位/危险区，可做"越界提示"）
    · 监控画面被遮挡/镜头被挪动的粗筛（深度分布突变 —— 正常教室不会突然全变近景）

============================================================================
为什么用 ultralytics 的 depth 任务而不是 Depth-Anything / MiDaS
============================================================================
1. 本机 HuggingFace **完全不可达**（实测 000），Depth-Anything / MiDaS 的权重拿不到；
   ultralytics 的 `-depth` 权重走自家 assets CDN（GitHub），实测可下载。
2. 与项目既有技术栈同源（ultralytics），不用再引入第二套推理框架。
3. 输出就是**米**（不是相对视差），便于直接设阈值。

============================================================================
两个实现细节
============================================================================
1. **无效像素必须剔除**：深度图里天空/过曝/过远区域会给出 0 或 inf，
   不剔除会让"平均距离"算出无意义的数字。这里统一用 `0 < d < inf` 过滤。
2. **伪彩图要压缩再上报**：1920×1080 的伪彩 PNG 有 2~3MB，5 路 × 1fps 会把
   内网打满。所以默认缩到 160×90 再存 JPEG（约 3~8KB），前端放大显示即可。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from tasks.base import BaseTask, TaskContext, encode_png_base64
from tasks.settings import TaskSettings, resolve_weight


class DepthTask(BaseTask):
    name = "depth"
    title = "深度估计"

    def __init__(self, settings: TaskSettings) -> None:
        super().__init__(settings)
        self.model = None
        self.reason = "尚未加载"
        # 推理锁：**必须有**。每路摄像头一个线程共享同一个 YOLO 实例，
        # 而 ultralytics 的 `model.predict()` 把 predictor/args/输入形状都挂在
        # model 对象上（不是纯函数），两个线程同时进会互相覆盖对方的中间状态：
        # 轻则耗时抖动，重则输入尺寸串号（深度图与画面尺度不一致）。
        # 同文件的人脸任务就因为这个类的竞态真实报错过（见 tasks/face.py）。
        # depth 是 1fps，串行化点开销可忽略（实测 P50 ≈ 120ms）。
        self._infer_lock = threading.Lock()

    # ------------------------------------------------------------------
    def load(self) -> None:
        from ultralytics import YOLO

        configured = self.settings.depth_weights
        path = resolve_weight(configured)
        try:
            if path.exists():
                self.model = YOLO(str(path))
            else:
                # 权重不在本地时，交给 ultralytics 按资产名下载（实测 GitHub 会偶发超时，
                # 它内部有重试；下不到就走下面的 except，标成不可用而不是让服务起不来）
                self.model = YOLO(Path(configured).name)
                if getattr(self.model, "ckpt_path", None):
                    path = Path(self.model.ckpt_path)
            task = getattr(self.model, "task", "")
            if task != "depth":
                self.mark_unavailable(
                    f"{path.name} 的任务类型是 {task!r}，不是 depth —— 请用 -depth 权重"
                    "（如 yolo26n-depth.pt）"
                )
                self.model = None
                return
            self._loaded = True
            self.available = True
            self.reason = ""
        except Exception as error:  # noqa: BLE001
            self.model = None
            self.mark_unavailable(
                f"加载深度权重失败（{type(error).__name__}: {error}）。"
                f"解决：手动下载 ultralytics 的 -depth 权重放到 {path}，"
                "或把 DEPTH_WEIGHTS 指向已有文件"
            )

    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        if self.model is None:
            return {"skipped": True, "reason": self.reason}

        result = None
        # 锁的范围只包住前向（锁的理由见 __init__）：
        # 后处理/热力图编码是纯 numpy，不碰共享状态，放在锁外减少持锁时间。
        with self._infer_lock:
            result = self.model.predict(frame, imgsz=self.settings.depth_imgsz,
                                        verbose=False, device=self._device())[0]
        depth_map = result.depth
        if depth_map is None:
            return {"error": "模型没有返回深度图（权重不是 depth 任务？）"}
        data = depth_map.data
        depth = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data, dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)

        valid = np.isfinite(depth) & (depth > 0)
        if not np.any(valid):
            return {"error": "深度图没有有效像素（画面过曝/全黑？）"}

        values = depth[valid]
        near_m = self.settings.depth_near_meters
        far_m = self.settings.depth_far_meters
        total = float(values.size)
        payload: Dict[str, Any] = {
            "unit": "meter",
            "resolution": [int(depth.shape[1]), int(depth.shape[0])],
            "meters": {
                "min": round(float(np.percentile(values, 1)), 2),
                "p50": round(float(np.percentile(values, 50)), 2),
                "p95": round(float(np.percentile(values, 95)), 2),
                "max": round(float(values.max()), 2),
            },
            "ratio": {
                "near": round(float(np.count_nonzero(values <= near_m)) / total, 4),
                "mid": round(float(np.count_nonzero((values > near_m) & (values < far_m))) / total, 4),
                "far": round(float(np.count_nonzero(values >= far_m)) / total, 4),
            },
            "valid_ratio": round(float(total) / depth.size, 4),
            "thresholds": {"near_m": near_m, "far_m": far_m},
        }

        # 结合主链路的检测框，给出"每个人的距离"—— 深度真正的用法在这里
        persons = self._persons_depth(depth, valid, context)
        if persons:
            payload["persons"] = persons
            payload["nearest_person_m"] = round(min(item["depth_m"] for item in persons), 2)

        if self.settings.depth_heatmap:
            heatmap = self._heatmap(depth, valid)
            if heatmap is not None:
                encoded = encode_png_base64(heatmap, quality=70)
                if encoded:
                    payload["heatmap_jpeg_base64"] = encoded
                    payload["heatmap_size"] = list(self.settings.depth_heatmap_size)
        return payload

    # ------------------------------------------------------------------
    def _persons_depth(self, depth: np.ndarray, valid: np.ndarray,
                       context: TaskContext) -> List[Dict[str, Any]]:
        """取每个人框**下部中间**区域的中位深度当作"这个人的距离"。

        为什么取下部：上半部分常常是背景（窗户/墙），下半部分对应人的身体/座椅，
        更接近目标的真实距离。这是单目深度的常规技巧。
        """
        detections = context.detections or []
        if not detections:
            return []
        height, width = depth.shape[:2]
        persons: List[Dict[str, Any]] = []
        for index, detection in enumerate(detections):
            bbox = detection.get("bbox") or []
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(value) for value in bbox]
            # 归一化 → 像素，取框的下半部分 + 横向中间 60%
            left = int(max(0, min(width - 1, (x1 + (x2 - x1) * 0.2) * width)))
            right = int(max(left + 1, min(width, (x1 + (x2 - x1) * 0.8) * width)))
            top = int(max(0, min(height - 1, (y1 + (y2 - y1) * 0.55) * height)))
            bottom = int(max(top + 1, min(height, y2 * height)))
            patch = depth[top:bottom, left:right]
            mask = valid[top:bottom, left:right]
            if patch.size == 0 or not np.any(mask):
                continue
            persons.append({
                "index": index,
                "bbox": [round(value, 4) for value in bbox],
                "depth_m": round(float(np.median(patch[mask])), 2),
            })
        return persons

    def _heatmap(self, depth: np.ndarray, valid: np.ndarray) -> Optional[np.ndarray]:
        """把深度图转成伪彩小图（近=红/暖色，远=蓝/冷色）。

        用 2%~98% 分位数做归一化而不是 min~max：单目深度偶尔有极端离群值，
        用 min~max 会让整张图挤在一个色带上，看着"全是同一个距离"。
        """
        import cv2

        low, high = np.percentile(depth[valid], 2), np.percentile(depth[valid], 98)
        span = max(high - low, 1e-6)
        normalized = np.clip((depth - low) / span, 0.0, 1.0)
        # 距离近 → 值大 → 暖色。先反转，再用 TURBO（冷暖对比明显，适合值班人员一眼判断）
        gray = ((1.0 - normalized) * 255.0).astype(np.uint8)
        gray[~valid] = 0
        colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        width, height = self.settings.depth_heatmap_size
        return cv2.resize(colored, (int(width), int(height)), interpolation=cv2.INTER_AREA)

    def _device(self) -> Optional[str]:
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return None

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "model": self.settings.depth_weights,
            "imgsz": self.settings.depth_imgsz,
            "heatmap": self.settings.depth_heatmap,
        })
        return info
