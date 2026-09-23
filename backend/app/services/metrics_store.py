"""运行指标的实时缓存。

为什么放内存不落库：
    指标是高频刷新的瞬时观测值（每 5 秒一整份快照），
    落库只会把数据库塞满历史垃圾数据，而运维真正关心的是"现在多少"。
    如果需要长期趋势，正确做法是接 Prometheus + Grafana，而不是写进业务库。
"""

import threading
import time
from typing import Any, Dict, Optional


class MetricsStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None

    def update(self, payload: Dict[str, Any]) -> None:
        record = dict(payload)
        record["received_at"] = time.time()
        with self._lock:
            self._latest = record

    def get(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._latest
        if record is None:
            return None
        result = dict(record)
        result["age_seconds"] = round(time.time() - float(record.get("received_at") or 0.0), 2)
        result.pop("received_at", None)
        return result


metrics_store = MetricsStore()
