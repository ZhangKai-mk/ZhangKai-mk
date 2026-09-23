#   Redis 告警补录队列消费者（后端）
#
# ============================================================================
# 为什么需要这个模块（不写它的话 Redis 就是个只进不出的桶）
# ============================================================================
# ai-service/alarm_reporter.py 的上报顺序是：
#
#       POST /api/v1/alarms  ──成功──▶ 结束
#                │失败
#                ▼
#       RPUSH <queue>          ──成功──▶ 结束
#                │失败
#                ▼
#            打 stdout
#
# 也就是说 Redis 是"后端不可用时的兜底队列"。但在此之前**全项目没有任何消费者**，
# 启用 Redis 的净效果是告警堆在队列里越积越多、永远不进 MySQL。
# 本模块就是那个消费者：后端恢复后把队列里的告警补录进 MySQL，
# 并补发一次 MQTT（否则值班员只会看到"一条实时提醒都没弹过"）。
#
# ============================================================================
# 可靠性设计：为什么用两个 list 而不是 BLPOP
# ============================================================================
# BLPOP 是**取出即删除**。如果取出后进程崩溃 / 数据库写入失败，
# 这条告警就凭空消失了 —— 而补录队列存在的唯一意义就是"不丢告警"。
#
# 所以这里用"搬运 + 确认"两阶段：
#
#   1. LMOVE  queue  processing  LEFT RIGHT   ← 原子地把消息挪到"处理中"列表
#   2. 写 MySQL + 发 MQTT
#   3. LREM  processing  1  <原始报文>        ← 成功后才真正删除
#
# 任一步失败，消息都还留在 processing 里，下轮重试。
# 启动时先把 processing 里的残留搬回 queue（见 _requeue_orphans），
# 所以"进程被 kill -9"也不会丢。
#
# 代价是"至少一次"投递：同一条可能被处理两次 → 用
# AlarmService.find_recent_duplicate() 去重（见那里对 ±3 秒窗口的论证）。

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Any, Dict, Optional

from app.config import settings as default_settings
from app.database import SessionLocal
from app.services.alarm_service import AlarmService, alarm_to_payload, to_naive_utc
from app.services.mqtt_publisher import publisher


def parse_payload_timestamp(raw: Any) -> Optional[datetime]:
    """解析 AI 服务写入队列的 ISO 时间戳；无法解析时返回 None。

    注意 Python 3.11 之前 `fromisoformat` 不认结尾的 `Z`，所以这里要替换掉。
    本项目要求 >=3.11，但这个替换成本极低，留着更稳。
    """
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


class AlarmQueueConsumer:
    """在事件循环里跑的后台任务，把 Redis 队列补录进 MySQL。"""

    def __init__(self, app_settings=default_settings):
        self.settings = app_settings
        self.queue_key = app_settings.ALARM_QUEUE_KEY
        self.processing_key = app_settings.ALARM_QUEUE_PROCESSING_KEY
        self.batch = app_settings.ALARM_QUEUE_BATCH
        self.poll_seconds = app_settings.ALARM_QUEUE_POLL_SEC

        self._client = None
        self._task: Optional[asyncio.Task] = None
        self._stop: Optional[asyncio.Event] = None

        self.requeued_on_start = 0
        self.restored = 0
        self.deduplicated = 0
        self.discarded = 0
        self._last_error = ""
        # 日志节流：Redis 长时间不可用时会每 poll 周期报一次错，必须压住
        self._warn_interval = 30.0
        self._last_warn_at = 0.0

    # ------------------------------------------------------------------
    def _warn(self, message: str, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_warn_at < self._warn_interval:
            return
        self._last_warn_at = now
        print(f"[alarm-queue] {message}", flush=True)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> None:
        """在事件循环里创建后台任务。Redis 不可用时任务会自己空转重试，
        不会阻止后端启动 —— 补录是兜底能力，不能反过来成为启动前置条件。"""
        if not self.settings.REDIS_URL:
            print("[alarm-queue] 未配置 REDIS_URL，补录功能关闭", flush=True)
            return
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="alarm-queue-consumer")

    async def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        await self._close_client()

    async def _close_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    async def _connect(self) -> None:
        import redis.asyncio as aioredis

        client = aioredis.from_url(self.settings.REDIS_URL, decode_responses=True)
        await client.ping()
        self._client = client
        self._warn(
            f"已连接 Redis，监听队列 {self.queue_key}"
            f"（每 {self.poll_seconds:g}s 轮询，单轮上限 {self.batch} 条）",
            force=True,
        )

    async def _requeue_orphans(self) -> int:
        """把上次异常退出时残留在 processing 里的消息搬回 queue 头部。

        方向说明：从 processing 的**右端**取（最早搬进去的在左端，所以要先取右端），
        压入 queue 的**左端**，这样能还原成原本的顺序。
        """
        moved = 0
        while True:
            try:
                raw = await self._client.lmove(
                    self.processing_key, self.queue_key, "RIGHT", "LEFT"
                )
            except Exception as error:  # noqa: BLE001
                self._warn(f"搬回残留消息失败: {error}")
                break
            if raw is None:
                break
            moved += 1
        return moved

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    async def _run(self) -> None:
        assert self._stop is not None
        while not self._stop.is_set():
            try:
                if self._client is None:
                    await self._connect()
                    moved = await self._requeue_orphans()
                    if moved:
                        self.requeued_on_start += moved
                        self._warn(
                            f"启动恢复：把 {moved} 条残留消息从 {self.processing_key} 搬回队列",
                            force=True,
                        )
                await self._drain_once()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - 任何异常都不该让任务死掉
                self._last_error = str(error)
                self._warn(
                    f"Redis 不可用（将持续重试）: {error}；"
                    f"队列是兜底路径，告警仍会正常入库",
                )
                await self._close_client()

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                pass

    async def _drain_once(self) -> int:
        """单轮消费。返回成功补录的条数。"""
        handled = 0
        for _ in range(self.batch):
            raw = await self._client.lmove(
                self.queue_key, self.processing_key, "LEFT", "RIGHT"
            )
            if raw is None:
                break
            if not await self._handle(raw):
                # 处理失败：消息留在 processing 里下轮重试。
                # 立刻 break 而不是继续消费 —— 数据库/映射出问题时继续拉只会
                # 把 processing 越堆越多，且刷屏。
                break
            try:
                await self._client.lrem(self.processing_key, 1, raw)
            except Exception as error:  # noqa: BLE001
                # 删除失败本身不致命：最坏是下轮重复处理一次，去重会兜住
                self._warn(f"确认删除失败（可能重复补录，已由去重保护）: {error}")
            handled += 1
        return handled

    async def _handle(self, raw: str) -> bool:
        try:
            payload = json.loads(raw)
        except ValueError:
            # 畸形数据：留在队列里会永久阻塞（每轮都取到它、每轮都失败），
            # 所以按"丢弃"处理并留下告警日志。返回 True 让调用方 LREM 掉它。
            self.discarded += 1
            self._warn(
                f"队列中存在无法解析的报文，已丢弃以避免阻塞队列: {raw[:200]!r}",
                force=True,
            )
            return True
        if not isinstance(payload, dict):
            self.discarded += 1
            self._warn(f"队列报文不是 JSON 对象，已丢弃: {raw[:200]!r}", force=True)
            return True

        # 同步的 SQLAlchemy 调用会阻塞事件循环，必须丢到线程池。
        # 用 to_thread 而不是直接调用：这个消费者和后端的 HTTP 接口跑在
        # 同一个事件循环上，阻塞它 = 所有接口一起卡住。
        return await asyncio.to_thread(self._persist, payload)

    def _persist(self, payload: Dict[str, Any]) -> bool:
        """真正写库并补发 MQTT。返回 False 表示"可重试的失败"。"""
        camera_id = str(payload.get("camera_id") or "unknown")
        alarm_type = str(payload.get("type") or "unknown")
        when = to_naive_utc(parse_payload_timestamp(payload.get("timestamp")))

        db = SessionLocal()
        try:
            service = AlarmService(db)
            duplicate = service.find_recent_duplicate(camera_id, alarm_type, when)
            if duplicate is not None:
                # 说明这条告警在 HTTP 路径上其实已经入库成功了
                # （POST 成功但响应丢失），此时既不入库也不再发 MQTT ——
                # 因为入库那一刻已经发过一次了，再发就是重复弹窗。
                self.deduplicated += 1
                self._warn(
                    f"补录去重：{camera_id}/{alarm_type} 在 {when.isoformat()} 附近"
                    f"已有记录 id={duplicate.id}，跳过",
                    force=True,
                )
                return True

            record = service.create_alarm(
                camera_id=camera_id,
                alarm_type=alarm_type,
                message=str(payload.get("message") or ""),
                confidence=payload.get("confidence"),
                # 用上报方给出的时间，而不是"补录这一刻"——
                # 否则宕机期间发生的告警会全部盖成恢复时刻
                timestamp=when,
            )
            snapshot = alarm_to_payload(record)
            self.restored += 1
            self._warn(
                f"补录成功 id={record.id} {camera_id}/{alarm_type} @ {when.isoformat()}Z"
                f"（补录累计 {self.restored} 条）",
                force=True,
            )
        except Exception as error:  # noqa: BLE001
            self._last_error = str(error)
            self._warn(f"补录失败，消息保留待重试: {error}")
            return False
        finally:
            db.close()

        # 放到 session 关闭之后再发布：payload 已经是普通 dict，
        # 不会因为 session 关闭而失效（见 alarm_to_payload 的说明）
        publisher.publish_alarm(snapshot)
        return True

    # ------------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.settings.REDIS_URL),
            "connected": self._client is not None,
            "queue": self.queue_key,
            "processing": self.processing_key,
            "poll_seconds": self.poll_seconds,
            "requeued_on_start": self.requeued_on_start,
            "restored": self.restored,
            "deduplicated": self.deduplicated,
            "discarded": self.discarded,
            "last_error": self._last_error,
        }


consumer = AlarmQueueConsumer()
