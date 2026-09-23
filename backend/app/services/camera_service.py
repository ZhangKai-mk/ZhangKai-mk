from typing import List, Optional

from sqlalchemy.orm import Session

from app.models.camera import CameraRecord


class CameraService:
    def __init__(self, db: Session):
        self.db = db

    def create_camera(self, camera_id: str, name: str, location: str = "", ip: str = "", status: str = "online") -> CameraRecord:
        record = CameraRecord(
            camera_id=camera_id,
            name=name,
            location=location,
            ip=ip,
            status=status,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def list_cameras(self, online_only: bool = False) -> List[CameraRecord]:
        query = self.db.query(CameraRecord)
        if online_only:
            query = query.filter(CameraRecord.status == "online")
        return query.order_by(CameraRecord.id.asc()).all()

    def get_camera(self, camera_id: str) -> Optional[CameraRecord]:
        return self.db.query(CameraRecord).filter(CameraRecord.camera_id == camera_id).first()

    def update_camera(self, camera_id: str, **kwargs) -> Optional[CameraRecord]:
        record = self.get_camera(camera_id)
        if record is None:
            return None
        for field, value in kwargs.items():
            if value is not None:
                setattr(record, field, value)
        self.db.commit()
        self.db.refresh(record)
        return record

    def delete_camera(self, camera_id: str) -> bool:
        record = self.get_camera(camera_id)
        if record is None:
            return False
        self.db.delete(record)
        self.db.commit()
        return True
