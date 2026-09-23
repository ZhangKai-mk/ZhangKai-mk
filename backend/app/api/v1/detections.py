"""实时检测结果 API（供前端绘制检测框）。

    POST /api/v1/detections/{camera_id}   AI 服务写入最新推理结果（5Hz 左右）
    GET  /api/v1/detections/{camera_id}   前端轮询获取
    GET  /api/v1/detections               获取全部摄像头的最新结果

注意：这里的数据不落库，原因见 services/detection_store.py 的说明。
"""

from typing import List

from fastapi import APIRouter, HTTPException

from app.schemas.detection import DetectionFrame, DetectionFrameView
from app.services.detection_store import detection_store

router = APIRouter(prefix="/api/v1", tags=["detections"])


@router.post("/detections/{camera_id}")
async def push_detection(camera_id: str, payload: DetectionFrame):
    detection_store.update(camera_id, payload.model_dump())
    return {"ok": True, "camera_id": camera_id, "count": len(payload.detections)}


@router.get("/detections/{camera_id}", response_model=DetectionFrameView)
async def get_detection(camera_id: str):
    record = detection_store.get(camera_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No detection data for this camera yet")
    return DetectionFrameView(**record)


@router.get("/detections", response_model=List[DetectionFrameView])
async def get_all_detections():
    return [DetectionFrameView(**record) for record in detection_store.get_all()]
