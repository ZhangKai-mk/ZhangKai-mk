"""运行指标采集：推理耗时 与 推流耗时。

============================================================================
为什么耗时统计不能只看"平均值"
============================================================================
工业现场关心的是**最差情况**，不是平均值。
平均 5ms 但偶尔 200ms 的抖动，会让画面一顿一顿，值班人员能明显看出来。
所以这里同时统计 P50 / P95 / 最大值，用来暴露抖动。
（P95 = 95% 的请求都快于这个值，是看长尾延迟的标准做法）

============================================================================
两类耗时的定义
============================================================================
1. 推理耗时：单帧从送进模型到拿到结果的耗时，进一步拆成
       preprocess（缩放/归一化/letterbox）
       inference （真正的网络前向计算）
       postprocess（NMS/解码）
   拆分很有用：如果 preprocess 占比高，说明输入尺寸或预处理方式有问题；
   如果 inference 高，才需要考虑换更小的模型或上 TensorRT。

2. 推流耗时：从 FFmpeg 进程启动，到该路流真正出现在 ZLMediaKit 里可播放为止。
   这个值受 RTSP 握手、关键帧等待（GOP 大小）影响，通常 1~5 秒。
   它直接决定"重启后多久能重新看到画面"，是运维最直观的指标。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


class RollingStats:
    """线程安全的滑动窗口统计。

    只保留最近 maxlen 个样本，避免长时间运行导致内存无限增长 ——
    工业场景动辄连续跑几个月，这点必须考虑。
    """

    def __init__(self, maxlen: int = 200):
        self._lock = threading.Lock()
        self._samples: Deque[float] = deque(maxlen=maxlen)
        self._count = 0
        self._last = 0.0

    def add(self, value: float) -> None:
        with self._lock:
            self._samples.append(float(value))
            self._count += 1
            self._last = float(value)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            samples: List[float] = list(self._samples)
            count = self._count
            last = self._last

        if not samples:
            return {"count": count, "last": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}

        ordered = sorted(samples)
        size = len(ordered)

        def percentile(ratio: float) -> float:
            index = min(size - 1, max(0, int(round(ratio * (size - 1)))))
            return ordered[index]

        return {
            "count": count,
            "last": round(last, 2),
            "avg": round(sum(ordered) / size, 2),
            "p50": round(percentile(0.50), 2),
            "p95": round(percentile(0.95), 2),
            "max": round(ordered[-1], 2),
        }


class CameraMetrics:
    """单路摄像头的全部指标。"""

    def __init__(self):
        self.inference_total = RollingStats()      # 单帧推理总耗时
        self.inference_network = RollingStats()    # 其中的网络前向耗时
        self.inference_preprocess = RollingStats()
        self.inference_postprocess = RollingStats()
        self.detected_persons = RollingStats()
        # 多模型任务：每个任务一块独立的耗时统计（depth/face/pose/track/reid）。
        # 用字典而不是硬编码字段：加新任务不用改指标代码。
        self._task_lock = threading.Lock()
        self._task_latency: Dict[str, RollingStats] = {}
        self._task_errors: Dict[str, int] = {}
        self.push_ready_ms: Optional[float] = None   # 最近一次推流就绪耗时
        self.push_started_at: Optional[float] = None
        self.push_ready_history: Deque[float] = deque(maxlen=20)
        self.stream_live = False
        self.last_error = ""

    def task(self, name: str) -> RollingStats:
        """取某个任务的耗时统计（不存在则创建）。线程安全。"""
        with self._task_lock:
            if name not in self._task_latency:
                self._task_latency[name] = RollingStats()
            return self._task_latency[name]

    def note_task_error(self, name: str) -> None:
        with self._task_lock:
            self._task_errors[name] = self._task_errors.get(name, 0) + 1

    def snapshot(self) -> Dict[str, Any]:
        with self._task_lock:
            task_items = list(self._task_latency.items())
            task_errors = dict(self._task_errors)
        history = list(self.push_ready_history)
        return {
            "inference": {
                "total_ms": self.inference_total.snapshot(),
                "network_ms": self.inference_network.snapshot(),
                "preprocess_ms": self.inference_preprocess.snapshot(),
                "postprocess_ms": self.inference_postprocess.snapshot(),
                "detected_persons": self.detected_persons.snapshot(),
            },
            "tasks": {
                name: {"latency_ms": stats.snapshot(), "errors": task_errors.get(name, 0)}
                for name, stats in task_items
            },
            "push": {
                "ready_ms": round(self.push_ready_ms, 1) if self.push_ready_ms is not None else None,
                "avg_ready_ms": round(sum(history) / len(history), 1) if history else None,
                "samples": len(history),
                "stream_live": self.stream_live,
            },
            "last_error": self.last_error,
        }


class MetricsRegistry:
    """全局指标注册表，按摄像头 id 组织。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._cameras: Dict[str, CameraMetrics] = {}
        self.started_at = time.time()

    def camera(self, camera_id: str) -> CameraMetrics:
        with self._lock:
            if camera_id not in self._cameras:
                self._cameras[camera_id] = CameraMetrics()
            return self._cameras[camera_id]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            items = list(self._cameras.items())
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "cameras": {camera_id: metrics.snapshot() for camera_id, metrics in items},
        }


class StreamMetricsMonitor(threading.Thread):
    """推流耗时监测：轮询 ZLMediaKit，测出"流何时真正可播放"。

    为什么用"流出现的时间"而不是 FFmpeg 的启动时间：
        FFmpeg 进程起来了不代表流已经可用 —— 还要等 RTSP 握手、等到第一个关键帧，
        ZLMediaKit 才会真正建流。只有"流在 ZLMediaKit 中出现"才意味着前端能播。
    轮询间隔的影响：
        这个指标以毫秒展示，所以轮询间隔直接决定分辨率。
        间隔 2 秒时，所有结果都会显示成近似 2000ms —— 那是量化误差，不是真实耗时。
        因此默认用 0.5 秒，把分辨率压到 500ms 以内。    """

    def __init__(
        self,
        registry: MetricsRegistry,
        camera_ids: List[str],
        zlm_url: str,
        secret: str,
        interval: float = 0.5,
        wait_timeout: float = 90.0,
    ):
        super().__init__(daemon=True)
        self.registry = registry
        self.camera_ids = camera_ids
        self.zlm_url = zlm_url.rstrip("/")
        self.secret = secret
        self.interval = interval
        # 等流上线的最长时间；超时则放弃这次测量（例如摄像头已损坏）
        self.wait_timeout = wait_timeout
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def _fetch_live_streams(self) -> Optional[set]:
        """返回 ZLMediaKit 中当前存在的流名集合；查询失败返回 None。"""
        url = f"{self.zlm_url}/index/api/getMediaList?secret={self.secret}"
        try:
            with urlopen(url, timeout=4) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, ValueError):
            return None
        if payload.get("code") != 0:
            return None
        return {item.get("stream") for item in (payload.get("data") or []) if item.get("stream")}

    def run(self) -> None:
        while not self._stop.wait(self.interval):
            live = self._fetch_live_streams()
            if live is None:
                # ZLMediaKit 查不到（未启动/网络问题），不要误判成"推流失败"
                continue
            now = time.time()
            for camera_id in self.camera_ids:
                metrics = self.registry.camera(camera_id)
                was_live = metrics.stream_live
                is_live = camera_id in live
                metrics.stream_live = is_live

                if metrics.push_started_at is None:
                    continue

                # 只在"真正的从无到有"时记录耗时。
                # 为什么不直接用"流存在"就记录：ZLMediaKit 在推流者断开后
                # 不会立刻销毁流，此时重启 FFmpeg 会立刻看到"流还在"，
                # 测出来的耗时接近 0，是假数据。必须等它先掉线再上线才算数。
                if is_live and not was_live:
                    elapsed_ms = (now - metrics.push_started_at) * 1000
                    metrics.push_ready_ms = elapsed_ms
                    metrics.push_ready_history.append(elapsed_ms)
                    metrics.push_started_at = None
                elif now - metrics.push_started_at > self.wait_timeout:
                    # 一直没等到流上线（摄像头坏了等），放弃这次测量，避免无限挂着
                    metrics.push_started_at = None
