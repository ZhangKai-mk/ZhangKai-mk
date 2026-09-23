"""报警截图的业务逻辑。

安全与健壮性要点：
    1. 绝不直接信任上传的字节。先 base64 解码，再用 Pillow 校验它确实是图片，
       并读出真实宽高。否则攻击者可以上传任意内容（甚至可执行文件）塞进数据库。
    2. 限制单张截图大小，避免单次请求打爆内存或超出 MEDIUMBLOB 上限。
    3. 列表查询使用 load_only 只取元数据列，绝对不要把 BLOB 拉进内存。
"""

import base64
import binascii
import io
from typing import List, Optional, Tuple

from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session, load_only

from app.models.snapshot import MAX_IMAGE_BYTES, SnapshotRecord

# 允许的图片格式白名单
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "BMP": "image/bmp",
    "WEBP": "image/webp",
}


class SnapshotError(Exception):
    """截图数据不合法。"""


def decode_and_validate_image(image_base64: str) -> Tuple[bytes, int, int, str]:
    """把 base64 解码为图片字节，并返回 (字节, 宽, 高, mime 类型)。"""
    # 兼容前端可能带上 data URL 前缀的情况
    if "," in image_base64 and image_base64.strip().startswith("data:"):
        image_base64 = image_base64.split(",", 1)[1]

    try:
        raw = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise SnapshotError(f"图片 base64 解码失败: {error}") from error

    if not raw:
        raise SnapshotError("图片内容为空")
    if len(raw) > MAX_IMAGE_BYTES:
        raise SnapshotError(f"图片过大（{len(raw)} 字节），上限为 {MAX_IMAGE_BYTES} 字节")

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()  # 校验文件结构完整性
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = (probe.format or "").upper()
            width, height = probe.size
    except (UnidentifiedImageError, OSError) as error:
        raise SnapshotError(f"不是有效的图片文件: {error}") from error

    if fmt not in ALLOWED_FORMATS:
        raise SnapshotError(f"不支持的图片格式: {fmt or '未知'}")

    return raw, width, height, FORMAT_TO_MIME[fmt]


class SnapshotService:
    def __init__(self, db: Session):
        self.db = db

    def create_snapshot(
        self,
        camera_id: str,
        alarm_type: str,
        image_base64: str,
        message: str = "",
        confidence: float = 0.0,
        alarm_id: Optional[int] = None,
    ) -> SnapshotRecord:
        raw, width, height, mime_type = decode_and_validate_image(image_base64)

        record = SnapshotRecord(
            camera_id=camera_id,
            alarm_type=alarm_type,
            message=message[:512],
            confidence=confidence,
            alarm_id=alarm_id,
            width=width,
            height=height,
            mime_type=mime_type,
            image_size=len(raw),
            image=raw,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def list_snapshots(
        self,
        camera_id: Optional[str] = None,
        alarm_type: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[int, List[SnapshotRecord]]:
        # 只加载元数据列，避免把 BLOB 全部读进内存
        meta_columns = [
            SnapshotRecord.id,
            SnapshotRecord.alarm_id,
            SnapshotRecord.camera_id,
            SnapshotRecord.alarm_type,
            SnapshotRecord.confidence,
            SnapshotRecord.message,
            SnapshotRecord.width,
            SnapshotRecord.height,
            SnapshotRecord.mime_type,
            SnapshotRecord.image_size,
            SnapshotRecord.created_at,
        ]
        query = self.db.query(SnapshotRecord)
        if camera_id:
            query = query.filter(SnapshotRecord.camera_id == camera_id)
        if alarm_type:
            query = query.filter(SnapshotRecord.alarm_type == alarm_type)

        total = query.count()
        records = (
            query.options(load_only(*meta_columns))
            .order_by(SnapshotRecord.created_at.desc(), SnapshotRecord.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return total, records

    def get_image(self, snapshot_id: int) -> Optional[Tuple[bytes, str]]:
        """按需单独取图片本体。"""
        record = (
            self.db.query(SnapshotRecord)
            .filter(SnapshotRecord.id == snapshot_id)
            .first()
        )
        if record is None:
            return None
        return record.image, record.mime_type or "image/jpeg"

    def get_snapshot(self, snapshot_id: int) -> Optional[SnapshotRecord]:
        return self.db.query(SnapshotRecord).filter(SnapshotRecord.id == snapshot_id).first()

    def delete_snapshot(self, snapshot_id: int) -> bool:
        record = self.get_snapshot(snapshot_id)
        if record is None:
            return False
        self.db.delete(record)
        self.db.commit()
        return True
