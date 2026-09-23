"""ReID（Person Re-Identification）任务：把"同一个人在不同帧/不同摄像头"关联起来。

============================================================================
ReID 在工业安防里解决什么
============================================================================
跟踪（track）解决的是"**同一次出现**里 id 不跳"。人一旦走出画面再回来、
或者走到另一路摄像头的视野里，跟踪器的 id 就断了。ReID 用**外观特征**回答：
    · 刚才在我这路消失的这个人，和现在出现在隔壁那路的那个人，是不是同一个？
    · 一个人今天在画面里出现过几次？每次停留多久？（不需要人脸，看衣着体态）

输出：给每个目标分配一个 `global_id`（跨摄像头、跨出现次数保持稳定），
并给出它与底库的相似度，便于现场核对"为什么认为是同一个人"。

============================================================================
编码器：两级方案
============================================================================
    主方案：ultralytics 的 ReID 模型（`yolo26n-reid.onnx`，512 维嵌入，实测可下载）。
            与项目同源，不额外引入框架。
    兜底：内置轻量外观描述子（HSV 分区直方图，128 维）。
            没有任何权重也能跑 —— 精度明显低于深度模型，但**行为可解释、永不下载失败**。
实际用的是哪一级，`describe()["encoder"]` 里会写明，避免"以为在用深度模型"。

⚠️ 隐私边界：ReID 只用**衣着/体态**这类外观特征，不涉及人脸。
   本任务与人脸任务彻底解耦（人脸任务也不做身份识别）。

============================================================================
三个实现要点
============================================================================
1. **按轨迹平滑**：同一 track 的特征做指数平滑后再入库，
   单帧的遮挡/侧身不会让底库被污染（否则同一人会分裂出多个 global_id）。
2. **底库带 TTL**：工业场景连续跑几个月，不清理的底库会无限增长。
   超过 `REID_GALLERY_TTL_SEC` 没再出现的条目会被清掉。
3. **多路共用一份底库**：跨镜匹配的前提就是"所有摄像头看同一本底库"，
   所以底库挂在任务实例上（多线程访问，必须加锁）。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tasks.base import BaseTask, TaskContext, crop_person, ort_inference_device
from tasks.settings import TaskSettings, resolve_weight


@dataclass
class GalleryEntry:
    global_id: int
    embedding: np.ndarray
    camera_id: str
    track_id: int
    last_seen: float
    first_seen: float
    hits: int = 1
    cameras: Set[str] = field(default_factory=set)

    def update(self, embedding: np.ndarray, camera_id: str, track_id: int, smooth: float) -> None:
        alpha = min(max(smooth, 0.0), 1.0)
        blended = alpha * self.embedding + (1.0 - alpha) * embedding
        norm = float(np.linalg.norm(blended))
        if norm > 1e-9:
            self.embedding = blended / norm
        self.camera_id = camera_id
        self.track_id = track_id
        self.last_seen = time.time()
        self.hits += 1
        self.cameras.add(camera_id)


class ReIDTask(BaseTask):
    name = "reid"
    title = "跨镜重识别（ReID）"

    def __init__(self, settings: TaskSettings) -> None:
        super().__init__(settings)
        self.encoder_name = ""
        self._encoder = None
        self._gallery: List[GalleryEntry] = []
        self._next_global_id = 1
        self._track_features: Dict[Tuple[str, int], Tuple[np.ndarray, float]] = {}
        self._gallery_lock = threading.Lock()
        self.reason = "尚未加载"

    # ------------------------------------------------------------------
    def load(self) -> None:
        path = resolve_weight(self.settings.reid_weights)
        if path.exists():
            try:
                from ultralytics.trackers.utils.reid import ReID

                self._encoder = ReID(str(path), device=self._device())
                self.encoder_name = f"ultralytics/{path.name}"
                self.available = True
                self.reason = ""
                self._loaded = True
                return
            except Exception as error:  # noqa: BLE001
                detail = f"{type(error).__name__}: {error}"
        else:
            detail = f"权重不存在（{path}）"

        # 兜底：内置描述子。不标成"不可用"——它确实能产出结果，只是精度低。
        self._encoder = None
        self.encoder_name = "builtin/hsv-histogram"
        self.available = True
        self._loaded = True
        self.reason = (f"ReID 深度模型不可用（{detail}）→ 已降级为内置外观描述子"
                       f"（可用但精度低，建议把 REID_WEIGHTS 指向有效的 .onnx）")
        print(f"⚠️ {self.reason}")

    # ------------------------------------------------------------------
    def run(self, frame: np.ndarray, context: TaskContext) -> Dict[str, Any]:
        targets, source = self._collect_targets(context)
        if not targets:
            return {"encoder": self.encoder_name, "count": 0, "matches": [],
                    "gallery_size": len(self._gallery), "source": source}

        crops: List[np.ndarray] = []
        kept: List[Dict[str, Any]] = []
        for target in targets:
            crop = crop_person(frame, target["bbox"], margin=0.05)
            if crop is None:
                continue
            crops.append(crop)
            kept.append(target)
        if not crops:
            return {"encoder": self.encoder_name, "count": 0, "matches": [],
                    "gallery_size": len(self._gallery), "source": source}

        features = self._embed(frame, kept, crops)
        matches = self._match(features, kept, context.camera_id)
        cross_camera = sum(1 for item in matches if item.get("cross_camera"))
        return {
            "encoder": self.encoder_name,
            "source": source,
            "count": len(matches),
            "identified": sum(1 for item in matches if not item["new"]),
            "new": sum(1 for item in matches if item["new"]),
            "cross_camera_count": cross_camera,
            "gallery_size": len(self._gallery),
            "matches": matches[:32],
        }

    # ------------------------------------------------------------------
    def _collect_targets(self, context: TaskContext) -> Tuple[List[Dict[str, Any]], str]:
        """取要识别的目标框。优先用跟踪结果（有 track_id，可做轨迹平滑）。"""
        track_output = context.outputs.get("track") or {}
        tracks = track_output.get("tracks") or []
        if tracks:
            targets = [{"bbox": item["bbox"], "track_id": int(item.get("track_id") or -1),
                        "score": item.get("score"), "posture": item.get("posture", "unknown")}
                       for item in tracks if len(item.get("bbox") or []) == 4]
            if targets:
                return targets, "track"
        detections = context.detections or []
        targets = [{"bbox": item["bbox"], "track_id": -1, "score": item.get("confidence"),
                    "posture": item.get("posture", "unknown")}
                   for item in detections if len(item.get("bbox") or []) == 4]
        return targets, "detections"

    def _embed(self, frame: np.ndarray, targets: List[Dict[str, Any]],
               crops: Sequence[np.ndarray]) -> np.ndarray:
        """批量提特征并 L2 归一化（归一化后余弦相似度就是点积，匹配更快）。

        ⚠️ 深度模型走**一次调用**：ultralytics 的 ReID 接口是 (整帧, 所有框)，
           它内部批量裁剪+前向。逐张调用会把同一个模型跑 N 次，人数多时慢好几倍。
        """
        if self._encoder is not None:
            height, width = frame.shape[:2]
            dets = np.array([
                [item["bbox"][0] * width, item["bbox"][1] * height,
                 max(2.0, (item["bbox"][2] - item["bbox"][0]) * width),
                 max(2.0, (item["bbox"][3] - item["bbox"][1]) * height)]
                for item in targets
            ], dtype=np.float32)
            raw = self._encoder(frame, dets)
            features = []
            for item in raw:
                if item is None:
                    features.append(np.zeros(512, dtype=np.float32))
                    continue
                features.append(np.asarray(item, dtype=np.float32).reshape(-1))
        else:
            features = [_builtin_descriptor(crop) for crop in crops]

        stacked = np.stack(features).astype(np.float32)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        return stacked / norms

    # ------------------------------------------------------------------
    def _match(self, features: np.ndarray, targets: List[Dict[str, Any]],
               camera_id: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        now = time.time()
        with self._gallery_lock:
            self._evict(now)
            for index, target in enumerate(targets):
                raw = features[index]
                key = (camera_id, int(target.get("track_id") or -1))
                # 轨迹内平滑：同一个 track 的多帧特征取加权平均后再比对
                smooth = self.settings.reid_smooth
                if target.get("track_id", -1) >= 0 and key in self._track_features:
                    previous, _ = self._track_features[key]
                    blended = smooth * previous + (1 - smooth) * raw
                    norm = float(np.linalg.norm(blended))
                    feature = blended / norm if norm > 1e-9 else raw
                else:
                    feature = raw
                if target.get("track_id", -1) >= 0:
                    self._track_features[key] = (feature, now)

                entry, similarity = self._best_match(feature)
                is_new = entry is None
                if is_new:
                    entry = GalleryEntry(
                        global_id=self._next_global_id,
                        embedding=feature,
                        camera_id=camera_id,
                        track_id=int(target.get("track_id") or -1),
                        last_seen=now,
                        first_seen=now,
                        cameras={camera_id},
                    )
                    self._gallery.append(entry)
                    self._next_global_id += 1
                else:
                    entry.update(feature, camera_id, int(target.get("track_id") or -1), smooth)

                results.append({
                    "track_id": int(target.get("track_id") or -1),
                    "global_id": entry.global_id,
                    "similarity": round(float(similarity), 4),
                    "new": bool(is_new),
                    "cross_camera": bool(is_new is False and entry.cameras != {camera_id}),
                    "cameras": sorted(entry.cameras),
                    "hits": entry.hits,
                    "bbox": [round(float(value), 4) for value in target["bbox"]],
                    "posture": target.get("posture", "unknown"),
                })
        return results

    def _best_match(self, feature: np.ndarray) -> Tuple[Optional[GalleryEntry], float]:
        """在底库里找最相似的一条（余弦相似度，特征已 L2 归一化 → 点积）。"""
        best_entry: Optional[GalleryEntry] = None
        best_score = -1.0
        for entry in self._gallery:
            score = float(np.dot(entry.embedding, feature))
            if score > best_score:
                best_score, best_entry = score, entry
        if best_entry is None or best_score < self.settings.reid_sim_threshold:
            return None, best_score
        return best_entry, best_score

    def _evict(self, now: float) -> None:
        ttl = self.settings.reid_gallery_ttl
        self._gallery = [entry for entry in self._gallery if now - entry.last_seen <= ttl]
        # 轨迹特征表也一起清理，否则长期运行会累积（每路 × 每个曾出现过的 track）
        stale = [key for key, (_, seen_at) in self._track_features.items() if now - seen_at > ttl]
        for key in stale:
            del self._track_features[key]

    # ------------------------------------------------------------------
    def identify(self, frame: np.ndarray, bbox: Sequence[float],
                 top_k: int = 3) -> Dict[str, Any]:
        """按需接口：给一张图 + 一个框，返回底库里最像的若干条（用于前端"这是谁"查询）。"""
        crop = crop_person(frame, bbox, margin=0.05)
        if crop is None:
            return {"ok": False, "reason": "框无效或过小"}
        feature = self._embed(frame, [{"bbox": list(bbox)}], [crop])[0]
        with self._gallery_lock:
            scored = sorted(
                ({"global_id": entry.global_id, "similarity": round(float(np.dot(entry.embedding, feature)), 4),
                  "cameras": sorted(entry.cameras), "last_seen": round(entry.last_seen, 1),
                  "hits": entry.hits} for entry in self._gallery),
                key=lambda item: -item["similarity"],
            )
        return {"ok": True, "encoder": self.encoder_name, "gallery_size": len(self._gallery),
                "match_threshold": self.settings.reid_sim_threshold,
                "matches": scored[:top_k]}

    def _device(self) -> str:
        """选择推理设备（复用 base.ort_inference_device 的说明与判断）。"""
        return ort_inference_device()

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "encoder": self.encoder_name,
            "weights": self.settings.reid_weights,
            "similarity_threshold": self.settings.reid_sim_threshold,
            "gallery_ttl_sec": self.settings.reid_gallery_ttl,
            "gallery_size": len(self._gallery),
            "uses_face": False,      # 显式声明：ReID 不使用人脸特征
        })
        return info


# ---------------------------------------------------------------------------
# 兜底描述子：HSV 分区直方图
# ---------------------------------------------------------------------------
def _builtin_descriptor(crop: np.ndarray, bins: int = 8) -> np.ndarray:
    """把人体裁图变成 128 维外观向量（上半身/下半身各 64 维 H-S 直方图）。

    为什么是"上下分区"：人最容易区分的是上半身（衣服颜色）与下半身（裤子颜色），
    整体做一个直方图会把两者混在一起，区分度明显下降。
    """
    import cv2

    resized = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    upper, lower = hsv[:64], hsv[64:]
    upper_hist = cv2.calcHist([upper], [0, 1], None, [bins, bins], [0, 180, 0, 256]).flatten()
    lower_hist = cv2.calcHist([lower], [0, 1], None, [bins, bins], [0, 180, 0, 256]).flatten()
    vector = np.concatenate([upper_hist, lower_hist]).astype(np.float32)
    total = float(vector.sum())
    if total > 0:
        vector /= total          # 归一化后对亮度变化、距离远近都不敏感
    return vector
