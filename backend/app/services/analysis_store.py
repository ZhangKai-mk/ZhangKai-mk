"""多模型分析结果的实时缓存（内存，不落库）。

为什么和多模型结果一样不落库（与 `detection_store.py` 同理由）
    多模型结果是"高频、短生命周期"的观测数据：5 路 × 5 秒一次 ≈ 每秒 1 次写入，
    而且只有"最近一次"有意义（没人会去查 3 分钟前的深度分布）。
    落库会写出一张几乎只增不改的大表，而收益接近零。

⚠️ 内存 Store 意味着后端必须单进程运行（uvicorn 单 worker）。
    多 worker 时请求会被随机分到不同进程，前端会看到结果时有时无。

新鲜的判定为什么比检测框宽松
    检测框是 4~5Hz（200ms 一次），8 秒没更新基本可以断定推理停了；
    多模型任务里人脸是 0.5fps、上报间隔 5 秒，用 8 秒去判会让前端
    一直显示"已过期"并不断清空画面。所以这里放宽到 15 秒，
    并且**按任务各自的时间戳**给出 `task_age_seconds`，让前端按频率自行判断。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

# 超过这个时间没有新结果，就认为 AI 侧已经停止上报（见文件头说明为什么是 15 秒）
STALE_AFTER_SECONDS = 15.0

# 已知任务清单（与 AI 侧 `ai-service/tasks/registry.py` 的约定一致）。
# 为什么要在这里再写一份：AI 服务没起来时，前端仍要能显示"有这 5 个能力、当前未启用"，
# 而不是给用户一个空白面板。
KNOWN_TASKS: List[Dict[str, Any]] = [
    {"name": "depth", "title": "深度估计", "description": "单目深度：人与镜头的大致距离、近中远景占比"},
    {"name": "face", "title": "人脸检测（可选打码）", "description": "只检测与打码，不做身份识别（合规）"},
    {"name": "pose", "title": "姿态识别", "description": "17 关键点 + 坐/站/睡姿判定（睡岗链路的主依据）"},
    {"name": "track", "title": "目标跟踪", "description": "给每个人分配跨帧稳定的 track_id"},
    {"name": "reid", "title": "跨镜重识别（ReID）", "description": "外观特征跨摄像头关联同一个人（不使用人脸）"},
]


class AnalysisStore:
    """按 camera_id 保存"最近一次"多模型分析结果。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Dict[str, Dict[str, Any]] = {}

    def update(self, camera_id: str, payload: Dict[str, Any]) -> None:
        record = dict(payload)
        record["camera_id"] = camera_id
        record["received_at"] = time.time()
        with self._lock:
            self._latest[camera_id] = record

    def get(self, camera_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._latest.get(camera_id)
        if record is None:
            return None
        return self._decorate(record)

    def get_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._latest.values())
        return [self._decorate(record) for record in records]

    def task_catalog(self) -> List[Dict[str, Any]]:
        """任务清单：已知的 5 个任务 + 最近一次上报里带来的可用性信息。

        合并策略：以 KNOWN_TASKS 为骨架（保证顺序与中文名稳定），
        把 AI 侧上报的 `available/reason/backend/...` 覆盖上去。
        """
        reported: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            records = list(self._latest.values())
        for record in records:
            for item in record.get("task_meta") or []:
                name = item.get("name")
                if name:
                    reported.setdefault(name, {}).update(item)

        catalog: List[Dict[str, Any]] = []
        seen = set()
        for known in KNOWN_TASKS:
            name = known["name"]
            seen.add(name)
            merged = dict(known)
            merged.update({key: value for key, value in reported.get(name, {}).items()
                           if key not in ("name", "title")})
            merged["reported"] = name in reported
            catalog.append(merged)
        # AI 侧报了但我们不认识的任务（例如现场自己加了一个任务）也要透出来
        for name, item in reported.items():
            if name not in seen:
                catalog.append({"name": name, "title": item.get("title", name),
                                "description": "AI 侧上报的自定义任务", "reported": True, **item})
        return catalog

    @staticmethod
    def _decorate(record: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(record)
        now = time.time()
        received_at = float(record.get("received_at") or 0.0)
        age = now - received_at
        result["age_seconds"] = round(age, 2)
        result["stale"] = age > STALE_AFTER_SECONDS
        result["task_count"] = len(record.get("tasks") or {})

        # 每个任务自己的"落后多少"：整条记录的年龄 + 该任务相对本帧的滞后。
        # 例：记录刚到时 track 是 0.2 秒前的、depth 是 3 秒前的 —— 前端按任务频率判断，
        # 就不会因为"depth 比 track 旧"误判成过期。
        frame_ts = float(record.get("frame_ts") or 0.0)
        ages: Dict[str, float] = {}
        for name, task_ts in (record.get("task_ts") or {}).items():
            try:
                lag = max(0.0, frame_ts - float(task_ts))
            except (TypeError, ValueError):
                lag = 0.0
            ages[name] = round(age + lag, 2)
        result["task_age_seconds"] = ages
        result.pop("received_at", None)     # 不外泄内部字段
        return result


analysis_store = AnalysisStore()
