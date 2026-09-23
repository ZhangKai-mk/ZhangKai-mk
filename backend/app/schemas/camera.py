from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class CameraBase(BaseModel):
    camera_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    location: str = Field(default="")
    ip: str = Field(default="")
    status: str = Field(default="online")


class CameraCreate(CameraBase):
    pass


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    location: Optional[str] = None
    ip: Optional[str] = None
    status: Optional[str] = None


class Camera(CameraBase):
    id: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True
