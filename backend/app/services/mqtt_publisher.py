#   告警 MQTT 发布器（后端 → Mosquitto → 前端实时弹窗）
#
# ============================================================================
# 职责边界（这条想清楚再改）
# ============================================================================
#   MySQL   = 持久化，**不能丢**
#   MQTT    = 实时通知，**可以丢**
#
# 所以本模块的所有失败路径都只是"这一条实时提醒没发出去"，绝不向上抛异常。
# 告警本身已经在上一步写进 MySQL 了，列表页照样能看到，最多是少弹一次窗。
#
# 反过来，如果这里抛异常，会造成一个荒唐的后果：
#   **因为 MQTT 挂了，导致告警入库接口返回 500，AI 服务以为上报失败，
#     转而把告警扔进 Redis 补录队列 → 同一条告警被记两次。**
# 这个耦合必须在接口层就切断，而不是靠调用方记得 try/except。
#
# ============================================================================
# 为什么由后端发，而不是 AI 服务直接发给 Mosquitto？
# ============================================================================
# AI 直发延迟最低（省一次 HTTP），但会出现"前端已经弹出告警、数据库里却没有"的
# 时间窗 —— 值班员点进详情页 404。
# 由后端在**入库提交之后**发布，才能保证"前端看到的每一条告警都一定已在 MySQL 里"，
# 并且 payload 里带着真实的告警 id，前端可以直接拿去做详情页链接。

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

from app.config import settings as default_settings


def _iso_utc_z(value: Any) -> Optional[str]:
    """把 datetime 转成带 Z 的 ISO 字符串。

    ⚠️ 这个 Z 不是可选的：后端存的是 **naive UTC**（见 models/alarm.py 的
    datetime.utcnow），而 JS 的 `new Date("2026-09-20T10:00:00")` 会按**本地时区**解析。
    不带 Z 的话前端显示的时间会比真实时间差一整个时区（东八区就是差 8 小时）。
    这个坑在 SnapshotView.vue 上已经踩过一次。
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is not None:
        return value.astimezone(tz=None).isoformat()
    return value.isoformat() + "Z"


class MqttPublisher:
    """线程安全的 MQTT 发布器，自带重连与日志节流。"""

    def __init__(self, app_settings=default_settings):
        self.settings = app_settings
        self.topic = app_settings.MQTT_TOPIC
        self.qos = app_settings.MQTT_QOS
        # 默认 False：告警是事件流不是状态。若开 retain，
        # 前端一连上就会立刻收到最后一条历史告警 → 表现为"刚打开页面就弹旧告警"。
        self.retain = app_settings.MQTT_RETAIN

        self._client = None
        self._connected = False
        self._auth_failed = False
        self._error = ""
        self._lock = threading.Lock()
        # 发布计数，用于 /api/v1/metrics 或日志排查
        self._published = 0
        self._failed = 0
        self._last_published_at = 0.0
        # 日志节流：broker 挂掉时每次告警都打印会把日志刷满（告警虽低频，
        # 但 AI 服务重试 + 补录消费者会导致同一类错误反复出现）
        self._warn_interval = 30.0
        self._last_warn_at = 0.0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """连接 broker 并启动后台网络线程。失败不抛异常，只返回 False。"""
        if not self.settings.MQTT_ENABLED:
            self._error = "MQTT_ENABLED=0，已关闭"
            return False
        if not self.settings.mqtt_ready:
            self._error = (
                "缺少 MQTT_USERNAME / MQTT_PASSWORD（broker 的 allow_anonymous=false）"
            )
            return False

        try:
            import paho.mqtt.client as mqtt
        except ImportError as error:
            self._error = f"未安装 paho-mqtt: {error}"
            return False

        try:
            # paho-mqtt 2.0 起 CallbackAPIVersion 是必填参数；
            # 1.x 没有这个参数 → 直接传会 TypeError。所以按签名探测。
            try:
                client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2,
                    client_id=f"industrial-backend-{int(time.time())}",
                )
            except (AttributeError, TypeError):
                client = mqtt.Client(client_id=f"industrial-backend-{int(time.time())}")

            if self.settings.MQTT_USERNAME:
                client.username_pw_set(
                    self.settings.MQTT_USERNAME, self.settings.MQTT_PASSWORD
                )

            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            # 断线自动重连：1s 起步，封顶 30s。
            # 有退避才不会在 broker 没起来时打成死循环（本项目的 ffmpeg 转推
            # 退避、ZLM 重连退避都是同一个思路）。
            client.reconnect_delay_set(min_delay=1, max_delay=30)

            client.connect_async(self.settings.MQTT_HOST, self.settings.MQTT_PORT, keepalive=60)
            client.loop_start()
            self._client = client
            return True
        except Exception as error:  # noqa: BLE001 - MQTT 不可用不应阻止后端启动
            self._error = str(error)
            return False

    def stop(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:  # noqa: BLE001
            pass
        self._client = None
        self._connected = False

    # ------------------------------------------------------------------
    # paho 回调（运行在 paho 自己的网络线程里）
    # ------------------------------------------------------------------
    def _on_connect(self, client, userdata, flags, reason_code=0, properties=None):
        code = getattr(reason_code, "value", reason_code)
        ok = code == 0
        self._connected = ok

        if ok:
            self._auth_failed = False
            # 恢复正常重连节奏（下面认证失败时会把间隔拉长）
            try:
                client.reconnect_delay_set(min_delay=1, max_delay=30)
            except Exception:  # noqa: BLE001
                pass
            print(f"[mqtt] 已连接 {self.settings.MQTT_HOST}:{self.settings.MQTT_PORT}"
                  f"，发布主题 {self.topic} (QoS {self.qos})", flush=True)
            return

        # 认证失败是**永久性**故障：密码错了不会自己变对，按秒重试毫无意义，
        # 只会把日志刷满（实测：不处理时 40 秒刷 10 行）。
        # 所以做两件事：
        #   1. 把重连间隔从 1s 拉到 60s 起步（封顶 300s），不再撞 broker；
        #   2. 消息交给节流器，并且给出“下一步该干什么”的具体命令 ——
        #      只说“连接被拒绝”等于把排查成本全丢给后来的人。
        text = str(reason_code)
        is_auth = code in (4, 5) or "authoriz" in text.lower() or "authoris" in text.lower()
        if is_auth:
            self._auth_failed = True
            try:
                client.reconnect_delay_set(min_delay=60, max_delay=300)
            except Exception:  # noqa: BLE001
                pass

        hint = (
            "这是认证失败：Mosquitto 里可能还没有这个用户，或密码与 ai-service/.env 不一致。"
            "执行 sudo deploy/mqtt/setup-mqtt-auth.sh 创建账号与 ACL，"
            "然后**重启后端** —— 认证失败会把重连间隔拉到 60~300 秒，"
            "不重启的话最长要等 5 分钟才会自己重连上。"
            if is_auth
            else "检查 broker 是否在监听 1883。"
        )
        # 标记位只用于 describe()，这里不抛异常
        self._error = f"connect rejected: {text}"
        self._warn(f"连接被拒绝（reason={text}）。{hint}")

    def _on_disconnect(self, client, userdata, *args):
        self._connected = False

    # ------------------------------------------------------------------
    # 发布
    # ------------------------------------------------------------------
    def _warn(self, message: str) -> None:
        now = time.time()
        with self._lock:
            if now - self._last_warn_at < self._warn_interval:
                return
            self._last_warn_at = now
        print(f"[mqtt] {message}", flush=True)

    def build_alarm_payload(self, alarm: Dict[str, Any]) -> Dict[str, Any]:
        """构造前端要消费的 payload。

        带 `event` 字段是为了以后能在同一套订阅上扩展别的实时事件
        （例如 camera.offline），前端按 event 分发，不用换主题。
        """
        return {
            "event": "alarm.created",
            "id": alarm.get("id"),
            "camera_id": alarm.get("camera_id"),
            "type": alarm.get("type"),
            "message": alarm.get("message") or "",
            "confidence": alarm.get("confidence"),
            "timestamp": _iso_utc_z(alarm.get("timestamp")),
        }

    def publish_alarm(self, alarm: Dict[str, Any]) -> bool:
        """发布一条告警。**永不抛异常**，失败只返回 False。"""
        client = self._client
        if client is None:
            self._warn(f"未连接，本条告警未实时推送（已入库，可在列表页查看）: {self._error}")
            return False
        if not self._connected:
            self._failed += 1
            self._warn("当前未连接 broker，本条告警未实时推送（已入库）")
            return False

        payload = self.build_alarm_payload(alarm)
        try:
            body = json.dumps(payload, ensure_ascii=False)
            info = client.publish(self.topic, body, qos=self.qos, retain=self.retain)
            # rc != 0 表示本地排队就失败了（例如队列满）；rc == 0 只代表已交给
            # paho 的发送队列，**不代表 broker 已收到**（QoS 1 由 paho 负责重传）。
            if getattr(info, "rc", 0) != 0:
                self._failed += 1
                self._warn(f"publish 入队失败 rc={info.rc}")
                return False
            self._published += 1
            self._last_published_at = time.time()
            return True
        except Exception as error:  # noqa: BLE001 - 见文件头"职责边界"
            self._failed += 1
            self._warn(f"发布异常（已忽略，不影响入库）: {error}")
            return False

    # ------------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        """供启动日志 / 状态接口读取。"""
        return {
            "enabled": self.settings.MQTT_ENABLED,
            "ready": self.settings.mqtt_ready,
            "connected": self._connected,
            "auth_failed": self._auth_failed,
            "host": f"{self.settings.MQTT_HOST}:{self.settings.MQTT_PORT}",
            "topic": self.topic,
            "qos": self.qos,
            "retain": self.retain,
            "published": self._published,
            "failed": self._failed,
            "unpublished_hint": (
                "已入库但未实时推送" if self._failed else ""
            ),
            "error": self._error,
        }


# 全局单例：整个后端进程共用一个连接。
# paho 的 publish() 是线程安全的，且 loop_start() 已经开了后台网络线程，
# 所以这里不需要额外的锁保护发送；_lock 只用于日志节流计数。
publisher = MqttPublisher()
