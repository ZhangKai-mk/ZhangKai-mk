"""目标跟踪任务：给每个目标分配稳定的 track_id（跨帧保持同一编号）。

============================================================================
为什么需要跟踪（不是为了"画个好看的颜色"）
============================================================================
1. **睡岗判定更稳**：现在主链路是"取置信度最高的疑似目标"逐帧判断，
   人一走动或互相遮挡就会换目标。有了 track_id 才能说"**3 号**这个人持续静止 12 秒"。
2. **告警去重**：同一个人的一次睡岗只该报一次，而不是每帧一次。
3. **ReID 的输入**：跨镜重识别必须知道"这一串帧里是同一个人"，靠的就是轨迹。
4. **行为统计**：停留时长、移动轨迹、越界判断，都要先有轨迹。

============================================================================
两种后端（同一份报出结构）
============================================================================
    builtin      —— 自研：IoU + 速度外推匹配（匈牙利算法），零额外依赖、零额外模型算力。
                    输入直接用主链路已经算出来的人体框，**不增加一次检测**。
                    缺点：没有卡尔曼滤波和外观特征，遮挡后容易断轨。
    ultralytics  —— 直接用 ultralytics 的 ByteTrack / BoT-SORT / OC-SORT / DeepOCSORT。
                    质量明显更好（卡尔曼 + 匈牙利 + 低分框二次匹配；BoT-SORT 还能开外观 ReID）。
                    实现上**不额外加载检测模型**：把主链路的框转成 ultralytics 的 Boxes
                    再喂给它，因此既拿到了工业级跟踪器，又没多花一份检测算力。

⚠️ 一个必须处理的坑：ultralytics 的跟踪器状态**存在 predictor 对象里**。
   如果所有摄像头共用一个 `model.track()`，轨迹会跨摄像头串到一起（3 号人会同时在两路出现）。
   所以这里**每个摄像头一个 tracker 实例**，用 `camera_id` 做键，并用锁保护。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from tasks.base import BaseTask, TaskContext, ort_inference_device
from tasks.settings import TaskSettings, resolve_weight


# ===========================================================================
# builtin 后端：单目标轨迹 + IoU/速度匹配
# ===========================================================================
@dataclass
class BuiltinTrack:
    track_id: int
    bbox: np.ndarray                     # 归一化 xyxy
    score: float
    posture: str = "unknown"
    keypoints: Optional[List] = None
    hits: int = 1
    missed: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    centers: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=30))

    def predict(self, dt: float) -> np.ndarray:
        """按速度外推当前位置（人走动时能显著提高匹配率）。"""
        return self.bbox + self.velocity * max(dt, 0.0)

    def update(self, bbox: np.ndarray, score: float, dt: float,
               posture: str = "unknown", keypoints: Optional[List] = None) -> None:
        if dt > 1e-3:
            # 速度用指数平滑：单帧抖动不至于把外推带跑偏
            instant = (bbox - self.bbox) / dt
            self.velocity = 0.6 * self.velocity + 0.4 * instant
        self.bbox = bbox
        self.score = score
        self.posture = posture
        if keypoints is not None:
            self.keypoints = keypoints
        self.hits += 1
        self.missed = 0
        self.last_seen = time.time()
        self.centers.append((float((bbox[0] + bbox[2]) / 2), float((bbox[1] + bbox[3]) / 2)))


class _BuiltinCameraTracker:
    """单路摄像头的 builtin 跟踪器（自带锁，可被多线程安全调用）。"""

    def __init__(self, settings: TaskSettings) -> None:
        self.settings = settings
        self.tracks: List[BuiltinTrack] = []
        self.next_id = 1
        self.lock = threading.Lock()
        self.total_created = 0
        self.total_lost = 0

    def update(self, detections: List[Dict[str, Any]], now: float) -> Dict[str, Any]:
        with self.lock:
            candidates = [(index, item) for index, item in enumerate(detections)
                          if len(item.get("bbox") or []) == 4]
            assignments: Dict[int, int] = {}          # 轨迹下标 -> 检测下标
            used_dets: set = set()

            if self.tracks and candidates:
                predicted = [track.predict(now - track.last_seen) for track in self.tracks]
                det_boxes = [np.asarray(item["bbox"], dtype=np.float64) for _, item in candidates]
                cost = np.ones((len(predicted), len(det_boxes)), dtype=np.float64)
                for row, pred in enumerate(predicted):
                    for col, box in enumerate(det_boxes):
                        cost[row, col] = 1.0 - _iou(pred, box)
                try:
                    from scipy.optimize import linear_sum_assignment

                    rows, cols = linear_sum_assignment(cost)
                    pairs = list(zip(rows.tolist(), cols.tolist()))
                except Exception:  # noqa: BLE001 - scipy 缺失时退回贪心匹配
                    pairs = _greedy_pairs(cost)
                for row, col in pairs:
                    if 1.0 - cost[row, col] >= self.settings.track_match_iou:
                        assignments[row] = col
                        used_dets.add(col)

            # ---- 已匹配：更新轨迹 ----
            now_ts = time.time()
            for row, col in assignments.items():
                track = self.tracks[row]
                detection = candidates[col][1]
                dt = max(now_ts - track.last_seen, 1e-3)
                track.update(np.asarray(detection["bbox"], dtype=np.float64),
                             float(detection.get("confidence") or 0.0), dt,
                             str(detection.get("posture") or "unknown"),
                             detection.get("keypoints"))

            # ---- 未匹配的检测：新建轨迹 ----
            for col, (_, detection) in enumerate(candidates):
                if col in used_dets:
                    continue
                bbox = np.asarray(detection["bbox"], dtype=np.float64)
                track = BuiltinTrack(
                    track_id=self.next_id,
                    bbox=bbox,
                    score=float(detection.get("confidence") or 0.0),
                    posture=str(detection.get("posture") or "unknown"),
                    keypoints=detection.get("keypoints"),
                )
                track.centers.append((float((bbox[0] + bbox[2]) / 2), float((bbox[1] + bbox[3]) / 2)))
                self.tracks.append(track)
                self.next_id += 1
                self.total_created += 1

            # ---- 未匹配的轨迹：计丢失，超时删除 ----
            alive: List[BuiltinTrack] = []
            assigned_rows = set(assignments)
            for row, track in enumerate(self.tracks):
                if row in assigned_rows:
                    alive.append(track)
                    continue
                track.missed += 1
                # 丢失期间也按速度外推，避免"人短暂被遮挡后换个 id"
                track.bbox = track.predict(now_ts - track.last_seen)
                if now_ts - track.last_seen <= self.settings.track_max_lost:
                    alive.append(track)
                else:
                    self.total_lost += 1
            self.tracks = alive

            confirmed = [track for track in self.tracks if track.hits >= self.settings.track_min_hits]
            return {"confirmed": confirmed, "all": list(self.tracks)}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _greedy_pairs(cost: np.ndarray) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    used_rows: set = set()
    used_cols: set = set()
    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for row, col in order:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        pairs.append((int(row), int(col)))
    return pairs


# ===========================================================================
# ultralytics 后端（ByteTrack / BoT-SORT / OC-SORT / DeepOCSORT）
# ===========================================================================
class _UltralyticsCameraTracker:
    def __init__(self, settings: TaskSettings) -> None:
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml
        # ⚠️ 踩过：`TRACKER_MAP` 在 ultralytics.trackers.track 里，**不在**包顶层。
        #    写成 `from ultralytics.trackers import TRACKER_MAP` 会 ImportError，
        #    然后整条 ultralytics 后端被静默降级成 builtin（本任务不会静默，
        #    但排查时容易误以为是"跟踪器有问题"）。
        from ultralytics.trackers.track import TRACKER_MAP

        name = settings.track_tracker if settings.track_tracker in TRACKER_MAP else "bytetrack"
        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{name}.yaml")))
        if name in ("botsort", "deepocsort", "tracktrack"):
            # 把 ReID 权重交给跟踪器：它自己会在匹配时用外观特征（遮挡恢复更稳）
            reid_path = resolve_weight(settings.reid_weights)
            cfg.with_reid = bool(settings.track_weights) or reid_path.exists()
            if reid_path.exists():
                cfg.model = str(reid_path)
            # ⚠️ 设备必须显式指定：跟踪器内部的 ReID 编码器默认用 "cuda if available"，
            #    而本机 torch 的 CUDA 与 onnxruntime 的 CUDA provider 不是同一套，
            #    直接用 cuda 会刷一屏错误日志再静默回退 CPU。
            cfg.device = ort_inference_device()
        self.name = name
        self.cfg = cfg
        self.tracker = TRACKER_MAP[name](args=cfg)
        self.lock = threading.Lock()

    def update(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        import torch

        from ultralytics.engine.results import Boxes

        height, width = frame.shape[:2]
        boxes = [item for item in detections if len(item.get("bbox") or []) == 4]
        if not boxes:
            with self.lock:
                # 空帧也要喂给跟踪器，否则它的"丢失计帧"逻辑不推进，轨迹永远不老化
                self.tracker.update(Boxes(torch.zeros((0, 6)), (height, width)), frame)
            return []

        data = np.zeros((len(boxes), 6), dtype=np.float32)
        for index, item in enumerate(boxes):
            x1, y1, x2, y2 = [float(value) for value in item["bbox"]]
            data[index] = [x1 * width, y1 * height, x2 * width, y2 * height,
                           float(item.get("confidence") or 0.0), 0.0]
        with self.lock:
            try:
                output = np.asarray(self.tracker.update(
                    Boxes(torch.from_numpy(data), (height, width)), frame))
            except TypeError:
                # 部分跟踪器签名是 update(results)，不接受 img
                output = np.asarray(self.tracker.update(
                    Boxes(torch.from_numpy(data), (height, width))))

        tracks: List[Dict[str, Any]] = []
        if output.size == 0:
            return tracks
        for row in output:
            x1, y1, x2, y2 = [float(value) for value in row[:4]]
            track_id = int(row[4]) if output.shape[1] > 4 else -1
            score = float(row[5]) if output.shape[1] > 5 else 0.0
            tracks.append({
                "track_id": track_id,
                "bbox": [round(max(0.0, x1 / width), 4), round(max(0.0, y1 / height), 4),
                         round(min(1.0, x2 / width), 4), round(min(1.0, y2 / height), 4)],
                "score": round(score, 4),
                "posture": "unknown",
            })
        _inherit_posture(tracks, detections)
        return tracks


def _inherit_posture(tracks: List[Dict[str, Any]], detections: List[Dict[str, Any]]) -> None:
    """给跟踪结果补上姿态标签（ultralytics 跟踪器只框不判姿态）。

    用 IoU 找最近的检测框继承 posture —— 这一步让"跟踪 + 姿态"能对上号，
    前端才能画出"3 号 · sleeping"这种标签。
    """
    for track in tracks:
        best_score = 0.4
        best_posture = "unknown"
        for detection in detections:
            bbox = detection.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            value = _iou(np.asarray(track["bbox"], dtype=np.float64),
                         np.asarray(bbox, dtype=np.float64))
            if value > best_score:
                best_score = value
                best_posture = str(detection.get("posture") or "unknown")
        track["posture"] = best_posture


# ===========================================================================
# 任务本体
# ===========================================================================
class TrackTask(BaseTask):
    name = "track"
    title = "目标跟踪"

    def __init__(self, settings: TaskSettings) -> None:
        super().__init__(settings)
        self._builtin: Dict[str, _BuiltinCameraTracker] = {}
        self._ultra: Dict[str, _UltralyticsCameraTracker] = {}
        self._state_lock = threading.Lock()
        self.active_backend = settings.track_backend
        self.reason = ""

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.settings.track_backend != "ultralytics":
            self.available = True
            self.reason = ""
            self._loaded = True
            return
        try:
            # 构造一个一次性实例，提前暴露配置问题（例如 tracker yaml 名字写错）
            _UltralyticsCameraTracker(self.settings)
            self.available = True
            self.reason = ""
            self._loaded = True
        except Exception as error:  # noqa: BLE001
            # 不静默降级：track 是 ReID 的上游，悄悄变成 builtin 会让人以为用的是 ByteTrack
            self.active_backend = "builtin"
            self.reason = (f"ultralytics 跟踪器不可用（{type(error).__name__}: {error}），"
                           f"已回退到 builtin")
            print(f"⚠️ {self.reason}")

    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        detections = context.detections or []
        now = context.timestamp or time.time()

        if self.active_backend == "ultralytics":
            tracker = self._ultra_for(context.camera_id)
            tracks = tracker.update(frame, detections)
            stats = {"backend": f"ultralytics/{tracker.name}", "confirmed": len(tracks),
                     "tentative": 0, "lost": 0}
        else:
            tracker = self._builtin_for(context.camera_id)
            result = tracker.update(detections, now)
            confirmed, all_tracks = result["confirmed"], result["all"]
            tracks = [_builtin_to_dict(track, now) for track in confirmed]
            stats = {
                "backend": "builtin",
                "confirmed": len(confirmed),
                "tentative": len(all_tracks) - len(confirmed),
                "lost": sum(1 for track in all_tracks if track.missed > 0),
                "created_total": tracker.total_created,
                "lost_total": tracker.total_lost,
            }

        return {
            "count": len(tracks),
            "tracks": tracks[:64],       # 与 MAX_REPORT_DETECTIONS 同量级，避免 payload 膨胀
            "stats": stats,
        }

    def _builtin_for(self, camera_id: str) -> _BuiltinCameraTracker:
        with self._state_lock:
            if camera_id not in self._builtin:
                self._builtin[camera_id] = _BuiltinCameraTracker(self.settings)
            return self._builtin[camera_id]

    def _ultra_for(self, camera_id: str) -> _UltralyticsCameraTracker:
        with self._state_lock:
            if camera_id not in self._ultra:
                self._ultra[camera_id] = _UltralyticsCameraTracker(self.settings)
            return self._ultra[camera_id]

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "backend": self.active_backend,
            "tracker": self.settings.track_tracker if self.active_backend == "ultralytics" else "builtin",
            "match_iou": self.settings.track_match_iou,
            "max_lost_sec": self.settings.track_max_lost,
            "min_hits": self.settings.track_min_hits,
        })
        return info


def _builtin_to_dict(track: BuiltinTrack, now: float) -> Dict[str, Any]:
    return {
        "track_id": track.track_id,
        "bbox": [round(float(value), 4) for value in track.bbox],
        "score": round(float(track.score), 4),
        "posture": track.posture,
        "age_sec": round(now - track.first_seen, 2),
        "hits": track.hits,
        "missed": track.missed,
        "moving": bool(np.linalg.norm(track.velocity[:2]) > 1e-4),
    }
