"""报警截图 API。

接口设计说明：
    - 列表接口只返回元数据；图片必须通过 /snapshots/{id}/image 单独获取。
      这样列表页即使有几千条记录也只会传输很小的 JSON。
    - 图片响应设置缓存头，浏览器可以复用，减少重复读取 BLOB 的压力。
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas.snapshot import SnapshotCreate, SnapshotCreated, SnapshotListResponse, SnapshotMeta
from app.services.snapshot_service import SnapshotError, SnapshotService

router = APIRouter(prefix="/api/v1", tags=["snapshots"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.post("/snapshots", response_model=SnapshotCreated, status_code=status.HTTP_201_CREATED)
async def create_snapshot(payload: SnapshotCreate, db: Session = Depends(get_db)):
    """AI 服务在检测到离岗/睡岗时调用，把截图写入数据库。"""
    service = SnapshotService(db)
    try:
        record = service.create_snapshot(
            camera_id=payload.camera_id,
            alarm_type=payload.alarm_type,
            image_base64=payload.image_base64,
            message=payload.message,
            confidence=payload.confidence,
            alarm_id=payload.alarm_id,
        )
    except SnapshotError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return SnapshotCreated(
        id=record.id,
        camera_id=record.camera_id,
        alarm_type=record.alarm_type,
        image_size=record.image_size,
        created_at=record.created_at,
    )


@router.get("/snapshots", response_model=SnapshotListResponse)
async def list_snapshots(
    camera_id: Optional[str] = Query(None),
    alarm_type: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    service = SnapshotService(db)
    total, records = service.list_snapshots(
        camera_id=camera_id,
        alarm_type=alarm_type,
        limit=limit,
        offset=offset,
    )
    return SnapshotListResponse(
        total=total,
        items=[SnapshotMeta.model_validate(record) for record in records],
    )


@router.get("/snapshots/{snapshot_id}", response_model=SnapshotMeta)
async def get_snapshot(snapshot_id: int, db: Session = Depends(get_db)):
    service = SnapshotService(db)
    record = service.get_snapshot(snapshot_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return SnapshotMeta.model_validate(record)


@router.get("/snapshots/{snapshot_id}/image")
async def get_snapshot_image(snapshot_id: int, db: Session = Depends(get_db)):
    service = SnapshotService(db)
    result = service.get_image(snapshot_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    image_bytes, mime_type = result
    return Response(
        content=image_bytes,
        media_type=mime_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.delete("/snapshots/{snapshot_id}")
async def delete_snapshot(snapshot_id: int, db: Session = Depends(get_db)):
    service = SnapshotService(db)
    if not service.delete_snapshot(snapshot_id):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return {"ok": True, "id": snapshot_id}
