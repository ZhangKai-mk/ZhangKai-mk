from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class AlarmRecord(Base):
    __tablename__ = "alarms"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(64), nullable=False, index=True)
    type = Column(String(32), nullable=False, index=True)
    message = Column(Text, default="")
    confidence = Column(Float, default=0.0)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
