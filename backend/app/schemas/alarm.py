from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class AlarmBase(BaseModel):
    camera_id: str = Field(..., description="Camera identifier")
    type: str = Field(..., description="Alarm type")
    message: str = Field(default="", description="Alarm details")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    timestamp: Optional[datetime] = Field(default_factory=datetime.utcnow)


class AlarmCreate(AlarmBase):
    pass


class Alarm(AlarmBase):
    id: int

    class Config:
        from_attributes = True
