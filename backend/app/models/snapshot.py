"""报警截图存储模型。

设计说明（重要）：
    这里把 JPEG 图片本体以 BLOB 形式存进数据库，是为了满足“截图入库”的需求，
    并且便于事务一致性与集中备份。但需要清楚它的代价：

    - BLOB 会让单行数据变大，数据库体积快速增长（一张 1920x1080 JPEG 约 200~400KB）
    - 大字段会挤占 MySQL 的 buffer pool，影响其他表的查询性能
    - 备份/主从复制会明显变慢

    规模上来之后（例如每天上万条报警），业界标准做法是：
        图片存对象存储（MinIO / S3 / OSS），数据库只存 URL 和元数据。
    本表已按该方向设计：元数据字段（camera_id / alarm_type / created_at）独立可查询，
    将来只需把 image 换成 object_key 即可平滑迁移。

字段类型说明：
    LargeBinary(16MB-1) 在 MySQL 方言下会被映射为 MEDIUMBLOB，
    这也是“不要用 TEXT 存二进制”的原因（TEXT 有字符集转换，会损坏图片字节）。
"""

from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, LargeBinary, String
from sqlalchemy.dialects import mysql

from app.database import Base

# MySQL MEDIUMBLOB 上限 16MB
MAX_IMAGE_BYTES = 16 * 1024 * 1024 - 1


class SnapshotRecord(Base):
    __tablename__ = "alarm_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    # 关联到 alarms 表的业务 id，便于从告警跳到截图；不设外键以便解耦与清理
    alarm_id = Column(Integer, index=True, nullable=True)
    camera_id = Column(String(64), index=True, nullable=False)
    alarm_type = Column(String(32), index=True, nullable=False)
    confidence = Column(Float, default=0.0)
    message = Column(String(512), default="")

    # 图片元信息，列表查询只读这些字段，不触碰 BLOB
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    mime_type = Column(String(32), default="image/jpeg")
    image_size = Column(Integer, default=0)

    # 图片本体。
    # with_variant 显式指定 MySQL 使用 MEDIUMBLOB：
    # 虽然 LargeBinary(n) 在 MySQL 下也会生成 BLOB(n)（MySQL 会按 n 挑选类型），
    # 但那是“提示”行为，显式声明更清晰、也不会随 SQLAlchemy 版本变化而改变。
    image = Column(
        LargeBinary(MAX_IMAGE_BYTES).with_variant(mysql.MEDIUMBLOB(), "mysql"),
        nullable=False,
    )

    created_at = Column(DateTime, default=datetime.utcnow, index=True)
