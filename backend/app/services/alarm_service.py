from datetime import datetime, timedelta, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from app.models.alarm import AlarmRecord


def to_naive_utc(value: Optional[datetime]) -> datetime:
    """把可能带时区的 datetime 统一成 **naive UTC**。

    ⚠️ 这一步不是可选的。数据库列是 naive DateTime（见 models/alarm.py），
    而 AI 服务发来的 timestamp 是带 `+00:00` 的 ISO 字符串，
    Pydantic 会把它解析成 **aware** datetime。两种写法都会出错：
        - MySQL 的 DATETIME 不接受 aware → 驱动层报错或被静默转换；
        - 直接塞进去则会按字面量存，实际偏移一整个时区。

    HTTP 路径和 Redis 补录路径**必须走同一个换算**，否则会出现
    "补录进来的告警时间比正常入库的早 8 小时"这种极难解释的现象。
    """
    if value is None:
        return datetime.utcnow()
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    # 不带时区的一律按 UTC 解释（与本项目其他模块的约定一致）
    return value


def alarm_to_payload(record: AlarmRecord) -> dict:
    """把 ORM 记录转成 MQTT 发布所需的普通字典。

    为什么要转成 dict 而不是直接传 ORM 对象：ORM 对象与 Session 绑定，
    一旦 Session 关闭，之后访问任何字段都会抛 DetachedInstanceError。
    发布是异步的（在 paho 的线程里），传 dict 可以彻底避开这个时序问题。
    """
    return {
        "id": record.id,
        "camera_id": record.camera_id,
        "type": record.type,
        "message": record.message,
        "confidence": record.confidence,
        "timestamp": record.timestamp,
    }


class AlarmService:
    def __init__(self, db: Session):
        self.db = db

    def create_alarm(
        self,
        camera_id: str,
        alarm_type: str,
        message: str = "",
        confidence: Optional[float] = None,
        timestamp: Optional[datetime] = None,
    ) -> AlarmRecord:
        """写入一条告警。

        `timestamp` 之前是被**忽略**的（一律用 datetime.utcnow()），这对补录场景
        是错的：后端宕机 10 分钟后再把队列里的告警补进来，如果统一盖成"补录那一刻"，
        值班员看到的时间就变成了"告警发生在后端恢复的时刻"，
        而真实告警时间（人是什么时候趴下的）永久丢失。
        所以现在优先采用上报方给出的时间。
        """
        record = AlarmRecord(
            camera_id=camera_id,
            type=alarm_type,
            message=message,
            confidence=float(confidence) if confidence is not None else 0.0,
            timestamp=to_naive_utc(timestamp),
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def find_recent_duplicate(
        self,
        camera_id: str,
        alarm_type: str,
        when: datetime,
        window_seconds: float = 3.0,
    ) -> Optional[AlarmRecord]:
        """查找时间窗内是否已存在同源告警，用于补录去重。

        为什么需要去重：
            AI 服务的上报顺序是 [POST 后端] → 失败才 [写 Redis]。但"POST 成功、
            响应在路上丢了（超时/连接被重置）"这种情况，AI 侧看到的是失败，
            于是同一条告警既进了 MySQL 又进了 Redis → 消费者补录时就会记两次。

        为什么 ±3 秒窗口是安全的：
            同类告警在每路摄像头上都有 ALARM_COOLDOWN_SEC（默认 60 秒）冷却，
            所以 "同一路 + 同一类型 + 3 秒内出现两条" 在正常情况下不可能发生。
        """
        lower = when - timedelta(seconds=window_seconds)
        upper = when + timedelta(seconds=window_seconds)
        return (
            self.db.query(AlarmRecord)
            .filter(AlarmRecord.camera_id == camera_id)
            .filter(AlarmRecord.type == alarm_type)
            .filter(AlarmRecord.timestamp >= lower)
            .filter(AlarmRecord.timestamp <= upper)
            .order_by(AlarmRecord.timestamp.desc())
            .first()
        )

    def list_alarms(self, limit: int = 100) -> List[AlarmRecord]:
        return self.db.query(AlarmRecord).order_by(AlarmRecord.timestamp.desc()).limit(limit).all()

    def get_alarm(self, alarm_id: int) -> Optional[AlarmRecord]:
        return self.db.query(AlarmRecord).filter(AlarmRecord.id == alarm_id).first()
