"""数据标注 API（前端视频页鼠标框选 → 数据集 → 训练）。

接口一览：
    GET    /api/v1/annotations/classes              允许的类别清单
    GET    /api/v1/annotations/schema               姿态方案（关键点名/骨架/形状）
    POST   /api/v1/annotations/prelabel             AI 预标注（转发给 AI 服务）
    POST   /api/v1/annotations/import-snapshots     把告警截图批量导入标注队列
    POST   /api/v1/annotations/frames               保存"一帧 + 若干框（+关键点）"
    GET    /api/v1/annotations/frames               列表（仅元数据，不含图片）
    GET    /api/v1/annotations/frames/{id}          单帧详情（含框与关键点）
    GET    /api/v1/annotations/frames/{id}/image    单帧图片
    PUT    /api/v1/annotations/frames/{id}/boxes    整帧重标注（覆盖）
    DELETE /api/v1/annotations/frames/{id}          删除一帧
    GET    /api/v1/annotations/stats                 统计（帧/框/关键点/各类别）
    POST   /api/v1/annotations/export               导出 YOLO 数据集（detect / pose）

为什么图片接口单独拆出来：
    与 snapshots 同样的理由 —— 列表里带 BLOB 会让一次翻页传输几十 MB。
    列表只给元数据，缩略图由浏览器按需并发拉取（并可缓存）。
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas.annotation import (
    AnnotationSchema,
    AnnotationStats,
    BoxesUpdate,
    BoxOut,
    ClassesResponse,
    ExportRequest,
    ExportResponse,
    FrameCreate,
    FrameDetail,
    FrameListResponse,
    FrameMeta,
    FrameSaved,
    ImportFromSnapshotsRequest,
    ImportFromSnapshotsResponse,
    KeypointSchema,
    PrelabelRequest,
    PrelabelResponse,
)
from app.services.annotation_service import (
    AnnotationError,
    AnnotationService,
    get_classes,
    get_kpt_schema,
)
from app.services.prelabel_service import PrelabelService

router = APIRouter(prefix="/api/v1", tags=["annotations"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _to_detail(service: AnnotationService, frame, dropped: list) -> FrameSaved:
    return FrameSaved(
        **FrameMeta.model_validate(frame).model_dump(),
        boxes=[BoxOut.model_validate(box) for box in service.get_boxes_with_keypoints(frame.id)],
        dropped=dropped,
    )


@router.get("/annotations/classes", response_model=ClassesResponse)
async def list_classes():
    """允许的标注类别。前端下拉框直接用它渲染，避免前后端各写一份名单。"""
    return ClassesResponse(classes=get_classes())


@router.get("/annotations/schema", response_model=AnnotationSchema)
async def get_schema():
    """当前的姿态方案（关键点名、骨架、kpt_shape、翻转映射）。

    前端靠它画骨架（不把关键点顺序写死在前端），
    这也是前后端与导出脚本之间唯一的"关键点定义来源"。
    """
    return AnnotationSchema(classes=get_classes(), pose=KeypointSchema(**get_kpt_schema()))


@router.post("/annotations/prelabel", response_model=PrelabelResponse)
async def prelabel(payload: PrelabelRequest):
    """用 AI 服务上现成的姿态模型给冻结帧生成关键点初值。

    没有传图片校验：图片会直接转发给 AI 服务，由它用 cv2 解码并拒绝非法内容，
    没必要在这里再解码一遍（一张 1080p JPEG 解码也要几毫秒）。
    """
    result = PrelabelService().prelabel(payload.image_base64, conf=payload.conf)
    return PrelabelResponse(**result)


@router.post("/annotations/import-snapshots", response_model=ImportFromSnapshotsResponse)
async def import_snapshots(payload: ImportFromSnapshotsRequest, db: Session = Depends(get_db)):
    """把告警截图（含误报难例）导入标注队列，可选自动预标注。"""
    service = AnnotationService(db)
    result = service.import_from_snapshots(
        limit=payload.limit,
        camera_id=payload.camera_id,
        alarm_type=payload.alarm_type,
        prelabel=payload.prelabel,
    )
    return ImportFromSnapshotsResponse(**result)


@router.post(
    "/annotations/frames",
    response_model=FrameSaved,
    status_code=status.HTTP_201_CREATED,
)
async def create_frame(payload: FrameCreate, db: Session = Depends(get_db)):
    """保存一帧标注。boxes 允许为空（负样本）。"""
    service = AnnotationService(db)
    try:
        frame, dropped = service.create_frame(
            camera_id=payload.camera_id,
            image_base64=payload.image_base64,
            raw_boxes=payload.boxes,
            note=payload.note,
        )
    except AnnotationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _to_detail(service, frame, dropped)


@router.get("/annotations/frames", response_model=FrameListResponse)
async def list_frames(
    camera_id: Optional[str] = Query(None),
    only_empty: bool = Query(False, description="只列出无框的负样本"),
    only_pose: bool = Query(False, description="只列出标了关键点的帧"),
    limit: int = Query(60, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    service = AnnotationService(db)
    total, records, kpt_counts = service.list_frames(
        camera_id=camera_id,
        only_empty=only_empty,
        only_pose=only_pose,
        limit=limit,
        offset=offset,
    )
    items = []
    for record in records:
        meta = FrameMeta.model_validate(record)
        # kpt_count 不是数据库列（加列需要迁移），在列表里聚合回填
        meta.kpt_count = kpt_counts.get(record.id, 0)
        items.append(meta)
    return FrameListResponse(total=total, items=items)


@router.get("/annotations/frames/{frame_id}", response_model=FrameDetail)
async def get_frame(frame_id: int, db: Session = Depends(get_db)):
    service = AnnotationService(db)
    frame = service.get_frame(frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    return FrameDetail(
        **FrameMeta.model_validate(frame).model_dump(),
        boxes=[BoxOut.model_validate(box) for box in service.get_boxes_with_keypoints(frame_id)],
    )


@router.get("/annotations/frames/{frame_id}/image")
async def get_frame_image(frame_id: int, db: Session = Depends(get_db)):
    service = AnnotationService(db)
    result = service.get_image(frame_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    image_bytes, mime_type = result
    return Response(
        content=image_bytes,
        media_type=mime_type,
        # 帧内容一旦写入就不会变（重标注只改框），可以放心长缓存
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.put("/annotations/frames/{frame_id}/boxes", response_model=FrameSaved)
async def update_boxes(
    frame_id: int, payload: BoxesUpdate, db: Session = Depends(get_db)
):
    service = AnnotationService(db)
    try:
        frame, dropped = service.replace_boxes(
            frame_id, payload.boxes, note=payload.note
        )
    except AnnotationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found")
    return _to_detail(service, frame, dropped)


@router.delete("/annotations/frames/{frame_id}")
async def delete_frame(frame_id: int, db: Session = Depends(get_db)):
    service = AnnotationService(db)
    if not service.delete_frame(frame_id):
        raise HTTPException(status_code=404, detail="Frame not found")
    return {"ok": True, "id": frame_id}


@router.get("/annotations/stats", response_model=AnnotationStats)
async def get_stats(db: Session = Depends(get_db)):
    service = AnnotationService(db)
    return AnnotationStats(**service.stats())


@router.post("/annotations/export", response_model=ExportResponse)
async def export_dataset(payload: ExportRequest, db: Session = Depends(get_db)):
    """把库里的标注导出成 YOLO 数据集文件树。

    同步执行的代价：几千张图会阻塞几秒。规模再大应该改成后台任务 + 进度查询，
    但当前量级（人工标注一天也就几百张）同步导出体验更直接。
    """
    service = AnnotationService(db)
    try:
        result = service.export_yolo(
            output_dir=payload.output_dir,
            task=payload.task,
            val_percent=payload.val_percent,
            include_empty=payload.include_empty,
            clean=payload.clean,
        )
    except AnnotationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ExportResponse(**result)
