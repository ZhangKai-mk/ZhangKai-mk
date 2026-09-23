from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas.camera import Camera, CameraCreate, CameraUpdate
from app.services.camera_service import CameraService

router = APIRouter(prefix="/api/v1", tags=["devices"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/devices", response_model=List[Camera])
async def list_devices(
    online_only: bool = Query(False, description="Return only online cameras"),
    db: Session = Depends(get_db),
):
    service = CameraService(db)
    records = service.list_cameras(online_only=online_only)
    return [Camera.model_validate(record) for record in records]


@router.post("/devices", response_model=Camera, status_code=status.HTTP_201_CREATED)
async def create_device(payload: CameraCreate, db: Session = Depends(get_db)):
    service = CameraService(db)
    if service.get_camera(payload.camera_id):
        raise HTTPException(status_code=400, detail="Camera already exists")
    record = service.create_camera(
        camera_id=payload.camera_id,
        name=payload.name,
        location=payload.location,
        ip=payload.ip,
        status=payload.status,
    )
    return Camera.model_validate(record)


@router.get("/devices/{camera_id}", response_model=Camera)
async def get_device(camera_id: str, db: Session = Depends(get_db)):
    service = CameraService(db)
    record = service.get_camera(camera_id)
    if not record:
        raise HTTPException(status_code=404, detail="Device not found")
    return Camera.model_validate(record)


@router.patch("/devices/{camera_id}", response_model=Camera)
async def update_device(camera_id: str, payload: CameraUpdate, db: Session = Depends(get_db)):
    service = CameraService(db)
    record = service.update_camera(camera_id, **payload.model_dump(exclude_unset=True))
    if not record:
        raise HTTPException(status_code=404, detail="Device not found")
    return Camera.model_validate(record)


@router.delete("/devices/{camera_id}")
async def delete_device(camera_id: str, db: Session = Depends(get_db)):
    service = CameraService(db)
    if not service.delete_camera(camera_id):
        raise HTTPException(status_code=404, detail="Device not found")
    return {"ok": True, "camera_id": camera_id}
