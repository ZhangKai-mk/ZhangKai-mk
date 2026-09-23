"""最新检测结果的实时缓存。

为什么存在内存里而不用数据库？
    检测框是“高频、短生命周期”的数据：5 路摄像头 × 每秒 5 次 ≈ 每秒 25 次写入。
    如果落库，数据库会被无意义的瞬时数据淹没，而前端真正需要的只是“最近一帧的结果”。

    所以采用内存缓存 + 过期判断：
        - AI 服务写入最新结果
        - 前端按 5Hz 轮询读取
        - 超过 STALE_AFTER_SECONDS 未更新则标记 stale，前端应清空框而不是显示“冻结的旧框”
"""

import threading
import time
from typing import Any, Dict, List, Optional

# 超过这个时间没有新结果，就认为推理已停止
STALE_AFTER_SECONDS = 8.0


class DetectionStore:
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

    @staticmethod
    def _decorate(record: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(record)
        age = time.time() - float(record.get("received_at") or 0.0)
        result["age_seconds"] = round(age, 2)
        result["stale"] = age > STALE_AFTER_SECONDS
        result.pop("received_at", None)
        return result


detection_store = DetectionStore()
