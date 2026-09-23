from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, String

from app.database import Base


class CameraRecord(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    location = Column(String(255), default="")
    ip = Column(String(64), default="")
    status = Column(String(32), default="online")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
