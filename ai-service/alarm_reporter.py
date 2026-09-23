#   报警上报（调后端API或发Redis消息）

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class AlarmReporter:
    def __init__(self, base_url: str = "http://127.0.0.1:18000", redis_url: Optional[str] = None, timeout: int = 5):
        self.base_url = base_url.rstrip("/") if base_url else "http://127.0.0.1:18000"
        self.redis_url = redis_url
        self.timeout = timeout
        self.redis_client = None
        # 补录队列的 key。**必须与后端 config.ALARM_QUEUE_KEY 完全一致**，
        # 否则 AI 写进去的告警没人消费（后端永远轮询另一个 key）。
        # 默认值带项目前缀而不是裸 "alarm_queue"：共享 Redis 实例上裸 key 太容易撞名。
        self.alarm_queue_key = os.getenv("ALARM_QUEUE_KEY", "industrial:alarm_queue")
        self.http_client = self._build_http_client()

        if redis_url:
            try:
                import redis

                self.redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
            except Exception:
                self.redis_client = None

    def _build_http_client(self):
        try:
            import requests

            return requests.Session()
        except Exception:
            return None

    def _normalize_alarm(self, alarm_info: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(alarm_info)
        payload.setdefault("camera_id", payload.get("cameraId") or payload.get("camera_id") or "unknown")
        payload.setdefault("type", payload.get("alarm_type") or payload.get("type") or "unknown")
        payload.setdefault("message", payload.get("message") or "alarm triggered")
        payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        payload.setdefault("confidence", 0.0)
        return payload

    def _push_to_redis(self, payload: Dict[str, Any]) -> bool:
        if self.redis_client is None:
            return False

        try:
            self.redis_client.rpush(
                self.alarm_queue_key, json.dumps(payload, ensure_ascii=False)
            )
            return True
        except Exception:
            return False

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """向后端 POST 一个 JSON 请求，成功返回解析后的响应体，失败返回 None。"""
        url = f"{self.base_url}{path}"
        if self.http_client is not None:
            try:
                response = self.http_client.post(url, json=payload, timeout=self.timeout)
                if response is not None and getattr(response, "status_code", 500) < 400:
                    try:
                        return response.json()
                    except Exception:
                        return {}
            except Exception:
                return None

        # 没有 requests 时退回标准库
        try:
            body = json.dumps(payload).encode("utf-8")
            request = Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except (HTTPError, URLError, TimeoutError, ValueError):
            return None

    def report_alarm(self, alarm_info):
        payload = self._normalize_alarm(alarm_info)

        result = self._post_json("/api/v1/alarms", payload)
        if result is not None:
            # 把后端生成的告警 id 回填，便于截图与告警关联
            payload["id"] = result.get("id")
            return payload

        if self.redis_url and self._push_to_redis(payload):
            return payload

        print(json.dumps(payload, ensure_ascii=False))
        return payload

    def report_detection(self, camera_id: str, frame_payload: Dict[str, Any]) -> bool:
        """上报最新一帧的检测结果，供前端实时绘制检测框。

        这是高频调用（每路约 5 次/秒），失败时静默返回 False，
        不打印日志 —— 否则后端重启期间会把终端刷满。
        """
        return self._post_json(f"/api/v1/detections/{camera_id}", frame_payload) is not None

    def report_metrics(self, snapshot: Dict[str, Any]) -> bool:
        """上报运行指标（推理耗时 / 推流耗时），低频调用，失败静默。"""
        return self._post_json("/api/v1/metrics", snapshot) is not None

    def report_analysis(self, camera_id: str, payload: Dict[str, Any]) -> bool:
        """上报多模型分析结果（深度/人脸/跟踪/ReID），低频调用（默认 5 秒），失败静默。

        为什么单独一条通道、不塞进 `/detections`：
            · 检测框是 5Hz 的高频数据，多模型结果是 0.2~1Hz 的低频数据，
              混在一起会让低频端被迫按高频节奏传（白耗带宽）；
            · 两者生命周期不同：检测框过期（stale）要立刻清空，
              多模型结果的 TTL 应该更长（深度/ReID 本来就允许几秒延迟）。
        """
        return self._post_json(f"/api/v1/analysis/{camera_id}", payload) is not None

    def report_snapshot(
        self,
        camera_id: str,
        alarm_type: str,
        image_base64: str,
        message: str = "",
        confidence: float = 0.0,
        alarm_id: Optional[int] = None,
    ) -> Optional[int]:
        """把报警截图写入 MySQL，返回截图记录 id。"""
        payload = {
            "camera_id": camera_id,
            "alarm_type": alarm_type,
            "message": message,
            "confidence": confidence,
            "image_base64": image_base64,
        }
        if alarm_id is not None:
            payload["alarm_id"] = alarm_id

        result = self._post_json("/api/v1/snapshots", payload)
        if result is None:
            # 注意：这里绝对不能打印 payload，否则上百 KB 的 base64 会刷爆日志
            print(f"[{camera_id}] 截图入库失败（后端不可达或图片不合法）")
            return None
        return result.get("id")
