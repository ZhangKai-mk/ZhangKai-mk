"""多模型任务运行器：把"每路摄像头 × 每个任务 × 各自频率"这件事管起来。

============================================================================
它解决的三个问题
============================================================================
1. **抽样**：每个任务有自己的 FPS（深度 1fps、人脸 0.5fps……）。
   本运行器用"下一次允许运行的时间戳"做判断，不用定时器/线程 ——
   摄像头线程本来就在按帧率循环，顺手判断一下最省事，也不会引入额外的线程安全问题。
2. **依赖**：跟踪要人体框、ReID 要轨迹。按 `registry.TASK_ORDER` 顺序执行，
   上游结果通过 `TaskContext.outputs` 往下传。
3. **隔离**：任何一个任务抛异常都只影响它自己（`BaseTask.execute` 兜底），
   整条实时链路必须继续跑 —— 工业现场不能因为"深度模型挂了"就连检测框都没了。

============================================================================
与主链路的关系：只叠加，不改行为
============================================================================
主链路的姿态检测、睡岗双条件门限、告警截图全部保持不变；
多模型结果是**额外的**观测数据，走自己的上报通道（`POST /api/v1/analysis/{camera_id}`）。
所以即使 TASKS_ENABLED 里什么都没开，服务的行为与以前完全一致。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from tasks.base import BaseTask, TaskContext
from tasks.registry import TASK_ORDER, build_tasks, describe_tasks
from tasks.settings import TaskSettings, load_settings


class MultiModelRunner:
    """多模型任务运行器（所有摄像头共享一个实例）。"""

    def __init__(self, settings: Optional[TaskSettings] = None, detector: Any = None,
                 metrics: Any = None, verbose: bool = True) -> None:
        self.settings = settings or load_settings()
        self.metrics = metrics
        self._next_due: Dict[str, float] = {}          # (camera|task) -> 下一次允许运行的时间
        self._latest: Dict[str, Dict[str, Any]] = {}   # camera_id -> 最近一次完整结果
        self._last_faces: Dict[str, List[Dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._error_count: Dict[str, int] = {}

        self.tasks: Dict[str, BaseTask] = build_tasks(self.settings, detector, verbose=verbose)
        self.enabled = bool(self.tasks)
        self.started_at = time.time()
        if verbose:
            if self.enabled:
                print(f"多模型任务已启用：{'、'.join(self.tasks)}"
                      f"（上报间隔 {self.settings.report_interval}s）")
            else:
                print("多模型任务未启用（TASKS_ENABLED 为空或所有任务 FPS=0）")

    # ------------------------------------------------------------------
    # 预热：模型第一次前向包含图优化/显存分配，必须排除在耗时统计之外
    # ------------------------------------------------------------------
    def warmup(self, frame: Optional[np.ndarray] = None, camera_id: str = "warmup") -> Dict[str, Any]:
        if not self.enabled:
            return {}
        if frame is None:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        started = time.perf_counter()
        result = self.run(camera_id, frame, detections=[], force=True)
        elapsed = (time.perf_counter() - started) * 1000
        for name, payload in (result.get("tasks") or {}).items():
            if payload.get("error"):
                print(f"  ⚠️ 预热时任务 {name} 报错：{payload['error']}")
        # 预热结果不要留在缓存里（那是黑帧，前端会看到奇怪的统计）
        with self._lock:
            self._latest.pop(camera_id, None)
            self._next_due = {key: value for key, value in self._next_due.items()
                              if camera_id not in key}
        return {"warmup_ms": round(elapsed, 1), "result": result}

    # ------------------------------------------------------------------
    def run(self, camera_id: str, frame: np.ndarray,
            detections: Optional[List[Dict[str, Any]]] = None,
            timestamp: Optional[float] = None, force: bool = False) -> Dict[str, Any]:
        """跑这一帧该跑的任务，返回 {tasks: {...}}（只含本次真正执行的任务）。"""
        if not self.enabled:
            return {"tasks": {}}

        now = float(timestamp if timestamp is not None else time.time())
        context = TaskContext(camera_id=camera_id, timestamp=now,
                              detections=detections if detections is not None else None)
        outputs: Dict[str, Any] = {}

        for name in TASK_ORDER:
            task = self.tasks.get(name)
            if task is None:
                continue
            if not force and not self._is_due(camera_id, name, task, now):
                continue
            payload = task.execute(frame, context)
            outputs[name] = payload
            context.outputs[name] = payload
            self._record(camera_id, name, payload)

        result = {"camera_id": camera_id, "frame_ts": round(now, 3), "tasks": outputs}
        if outputs:
            with self._lock:
                # 累积保存**每个任务最近一次**的结果，而不是只存这一帧跑过的任务。
                # 为什么必须累积：任务频率不一样（人脸 0.5fps、跟踪 4fps），
                # 如果只存当前帧，上报时高频任务的结果会把低频任务"挤掉"，
                # 前端就会看到人脸/深度时有时无 —— 这是最难解释的一类"漂移"。
                entry = self._latest.get(camera_id)
                if entry is None:
                    entry = {"camera_id": camera_id, "tasks": {}, "task_ts": {}}
                    self._latest[camera_id] = entry
                entry["tasks"].update(outputs)
                for name in outputs:
                    entry["task_ts"][name] = round(now, 3)
                entry["frame_ts"] = round(now, 3)
            # 人脸框缓存给"告警截图打码"用：人脸任务频率低（0.5fps），
            # 告警那一帧不一定刚好跑过人脸任务，但几秒内的框位置仍然可用。
            faces = (outputs.get("face") or {}).get("faces")
            if faces:
                with self._lock:
                    self._last_faces[camera_id] = faces
        return result

    def _is_due(self, camera_id: str, name: str, task: BaseTask, now: float) -> bool:
        fps = self.settings.fps_for(name)
        if fps <= 0:
            return False
        key = f"{camera_id}|{name}"
        with self._lock:
            due_at = self._next_due.get(key, 0.0)
            if now < due_at:
                return False
            self._next_due[key] = now + 1.0 / fps
        return True

    def _record(self, camera_id: str, name: str, payload: Dict[str, Any]) -> None:
        latency = payload.get("latency_ms")
        if self.metrics is not None and latency is not None:
            try:
                self.metrics.camera(camera_id).task(name).add(float(latency))
            except Exception:  # noqa: BLE001 - 指标失败绝不能影响推理
                pass
        if payload.get("error"):
            with self._lock:
                self._error_count[name] = self._error_count.get(name, 0) + 1

    # ------------------------------------------------------------------
    # 对外查询
    # ------------------------------------------------------------------
    def latest(self, camera_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._latest.get(camera_id)

    def latest_all(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return dict(self._latest)

    def last_faces(self, camera_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._last_faces.get(camera_id) or [])

    def mask_faces(self, camera_id: str, frame: np.ndarray) -> np.ndarray:
        """按最近一次人脸检测结果给帧打码（供告警截图使用）。

        为什么要用"最近一次"而不是"这一帧的框"：
            人脸任务默认 0.5fps，告警往往发生在两帧人脸检测之间。
            人脸的尺度/位置在几秒内变化很小，用最近的框打码是**宁可多打、不可漏打**
            的正确取舍（漏打码的后果是隐私数据落到库里）。
        """
        task = self.tasks.get("face")
        if task is None or not getattr(task, "available", False):
            return frame
        if not self.settings.face_mask:
            return frame
        faces = self.last_faces(camera_id)
        if not faces:
            return frame
        try:
            return task.mask(frame, faces)   # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            return frame

    def identify(self, frame: np.ndarray, bbox: Sequence[float], top_k: int = 3) -> Dict[str, Any]:
        """按需 ReID 查询（给接口用）。任务未启用时明确返回原因，不静默给空结果。"""
        task = self.tasks.get("reid")
        if task is None:
            return {"ok": False, "reason": "ReID 任务未启用（TASKS_ENABLED 里加上 reid）"}
        if not getattr(task, "available", False):
            return {"ok": False, "reason": task.reason}
        return task.identify(frame, bbox, top_k=top_k)   # type: ignore[attr-defined]

    def describe(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            latest = dict(self._latest)
            errors = dict(self._error_count)
        return {
            "settings": self.settings.describe(),
            "tasks": describe_tasks(self.tasks, self.settings),
            "errors": errors,
            "uptime_seconds": round(now - self.started_at, 1),
            "cameras_reporting": sorted(latest.keys()),
        }

    def close(self) -> None:
        for task in self.tasks.values():
            try:
                task.close()
            except Exception:  # noqa: BLE001
                pass
