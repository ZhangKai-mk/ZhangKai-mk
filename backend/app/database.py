from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings

_is_sqlite = settings.DATABASE_URL.startswith("sqlite")

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if _is_sqlite else {},
    # 长连接保活：MySQL 默认 wait_timeout=8h，空闲后会主动断开，
    # 不加这两项会在长时间无请求后抛 "MySQL server has gone away"
    pool_pre_ping=not _is_sqlite,
    pool_recycle=3600 if not _is_sqlite else -1,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def init_db() -> None:
    from app.models.alarm import AlarmRecord  # noqa: F401
    from app.models.annotation import (  # noqa: F401
        AnnotationBox,
        AnnotationFrame,
        AnnotationKeypoint,
    )
    from app.models.camera import CameraRecord  # noqa: F401
    from app.models.snapshot import SnapshotRecord  # noqa: F401

    Base.metadata.create_all(bind=engine)
