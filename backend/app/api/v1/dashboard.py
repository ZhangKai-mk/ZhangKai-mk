from typing import Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.services.alarm_service import AlarmService
from app.services.camera_service import CameraService

router = APIRouter(prefix="/api/v1", tags=["dashboard"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/dashboard/summary")
async def dashboard_summary(db: Session = Depends(get_db)):
    alarm_service = AlarmService(db)
    camera_service = CameraService(db)

    cameras = camera_service.list_cameras()
    alarms = alarm_service.list_alarms(limit=20)
    online_count = sum(1 for camera in cameras if str(camera.status).lower() == "online")

    alarm_types = {}
    for alarm in alarms:
        alarm_types[alarm.type] = alarm_types.get(alarm.type, 0) + 1

    return {
        "total_cameras": len(cameras),
        "online_cameras": online_count,
        "total_alarms": alarm_service.db.query(alarm_service.__class__.__mro__[1]).count() if False else len(alarms),
        "recent_alarms": [
            {
                "id": alarm.id,
                "camera_id": alarm.camera_id,
                "type": alarm.type,
                "message": alarm.message,
                "confidence": alarm.confidence,
                "timestamp": alarm.timestamp.isoformat() if alarm.timestamp else None,
            }
            for alarm in alarms
        ],
        "alarm_types": alarm_types,
    }
