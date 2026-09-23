from typing import List

from fastapi import APIRouter

router = APIRouter(prefix="/api/v1", tags=["cameras"])

CAMERA_LIST = [
    {"id": "cam_01", "name": "监控点1", "location": "车间北门"},
    {"id": "cam_02", "name": "监控点2", "location": "装配线A"},
    {"id": "cam_03", "name": "监控点3", "location": "仓储区"},
]


@router.get("/cameras")
async def list_cameras():
    return CAMERA_LIST
