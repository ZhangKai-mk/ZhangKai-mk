"""报警截图的请求/响应模型。

设计要点：
    - 图片通过 base64 字符串提交。相比 multipart 上传，它不需要额外依赖，
      在 AI 服务（Python）与后端之间序列化也更直接。
      代价是体积膨胀约 33%，所以单张截图会限制大小。
    - 列表接口只返回元数据（SnapshotMeta），绝不返回 BLOB，
      否则一次列表查询可能传输几十 MB 数据，直接拖垮前端。
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class SnapshotCreate(BaseModel):
    camera_id: str = Field(..., min_length=1, description="摄像头编号")
    alarm_type: str = Field(..., min_length=1, description="告警类型：sleeping / off_duty 等")
    message: str = Field(default="", max_length=512)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    alarm_id: Optional[int] = Field(default=None, description="关联的告警记录 id")
    # base64 编码的 JPEG（不含 data:image/jpeg;base64, 前缀也可，服务端会兼容处理）
    image_base64: str = Field(..., min_length=1, description="base64 编码的图片内容")


class SnapshotMeta(BaseModel):
    id: int
    alarm_id: Optional[int] = None
    camera_id: str
    alarm_type: str
    confidence: float = 0.0
    message: str = ""
    width: int = 0
    height: int = 0
    mime_type: str = "image/jpeg"
    image_size: int = 0
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class SnapshotListResponse(BaseModel):
    total: int
    items: List[SnapshotMeta]


class SnapshotCreated(BaseModel):
    id: int
    camera_id: str
    alarm_type: str
    image_size: int
    created_at: Optional[datetime] = None
