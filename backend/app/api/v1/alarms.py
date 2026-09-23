from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.alarm import AlarmRecord
from app.schemas.alarm import Alarm, AlarmCreate
from app.services.alarm_service import AlarmService, alarm_to_payload
from app.services.mqtt_publisher import publisher

router = APIRouter(prefix="/api/v1", tags=["alarms"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/alarms", response_model=List[Alarm])
async def list_alarms(db: Session = Depends(get_db)):
    service = AlarmService(db)
    records = service.list_alarms()
    return [Alarm.model_validate(record) for record in records]


@router.post("/alarms", response_model=Alarm, status_code=status.HTTP_201_CREATED)
async def create_alarm(payload: AlarmCreate, db: Session = Depends(get_db)):
    service = AlarmService(db)
    record = service.create_alarm(
        camera_id=payload.camera_id,
        alarm_type=payload.type,
        message=payload.message,
        confidence=payload.confidence,
        # 以前这里没传 timestamp，导致上报方给出的真实告警时间被丢弃
        timestamp=payload.timestamp,
    )
    # ⚠️ 必须在 db.commit() **之后** 才发布 MQTT。
    # 顺序反了就会出现「前端已经弹出告警、点进详情页却 404」的窗口。
    # publisher 内部吞掉了所有异常（见其文件头的“职责边界”），
    # 所以这里不需要 try/except —— 而且**故意不写**：
    # 一旦这里能抛异常，就会变成"MQTT 挂了 → 告警接口 500 →
    # AI 服务改用 Redis 补录 → 同一条告警被记两次"。
    publisher.publish_alarm(alarm_to_payload(record))
    return Alarm.model_validate(record)


@router.get("/alarms/{alarm_id}", response_model=Alarm)
async def get_alarm(alarm_id: int, db: Session = Depends(get_db)):
    service = AlarmService(db)
    record = service.get_alarm(alarm_id)
    if not record:
        raise HTTPException(status_code=404, detail="Alarm not found")
    return Alarm.model_validate(record)
