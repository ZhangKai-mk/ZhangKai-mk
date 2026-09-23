"""数据标注存储模型（自训练数据集）。

为什么单独建表，而不复用 alarm_snapshots：
    两者的生命周期完全不同。
    - alarm_snapshots 是"系统自动产生的证据"：只写不改，用于事后追溯；
    - annotation_* 是"人要反复编辑的训练素材"：需要改框、删帧、按类别统计、导出数据集。
    混在一张表里会让两种查询互相拖累（例如标注列表会把告警截图一起扫出来）。

两张表的分工：
    annotation_frames  一帧存一张图（图片 BLOB 只存一份）
    annotation_boxes   一张图上的多个矩形框

为什么框不塞进一个 JSON 列：
    导出数据集、按类别计数、找出"空框帧"都需要按框做条件查询，
    独立成表可以直接用 SQL 聚合；JSON 列做这类查询会退化成全表扫描 + 应用层解析。
"""

from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, String
from sqlalchemy.dialects import mysql

from app.database import Base

# MySQL MEDIUMBLOB 上限 16MB
MAX_IMAGE_BYTES = 16 * 1024 * 1024 - 1


class AnnotationFrame(Base):
    __tablename__ = "annotation_frames"

    id = Column(Integer, primary_key=True, index=True)
    # 标注时选中的摄像头。允许为空：也支持"从本地图片导入"这类没有摄像头的样本
    camera_id = Column(String(64), index=True, nullable=False, default="")
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    mime_type = Column(String(32), default="image/jpeg")
    image_size = Column(Integer, default=0)
    note = Column(String(255), default="")
    # 冗余的框数量。列表页只读元数据列，但仍要显示"这张图标了几个框"，
    # 若每行都去关联 count(*) 一遍，几十页翻下来会明显变慢。
    box_count = Column(Integer, default=0, nullable=False)

    # 图片本体。与 SnapshotRecord 同样的理由显式指定 MySQL 用 MEDIUMBLOB：
    # LargeBinary(n) 在 MySQL 下只是"提示"，显式声明不随 SQLAlchemy 版本变化。
    image = Column(
        LargeBinary(MAX_IMAGE_BYTES).with_variant(mysql.MEDIUMBLOB(), "mysql"),
        nullable=False,
    )

    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class AnnotationBox(Base):
    __tablename__ = "annotation_boxes"

    id = Column(Integer, primary_key=True, index=True)
    # CASCADE 在 MySQL/InnoDB 生效；SQLite 默认不启用外键，
    # 因此 service 层删除帧时会显式删框，两种数据库行为一致。
    frame_id = Column(
        Integer,
        ForeignKey("annotation_frames.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    label = Column(String(64), nullable=False)

    # 归一化坐标（0~1），左上 + 右下。
    # 必须归一化：训练时图片会被 resize 到 imgsz；前端画布尺寸也≠原图尺寸。
    # 存像素坐标就要在每个环节各换算一次，多一个换算就多一个出错的地方。
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)


# 导出数据集时按 frame_id 取某帧的框，统计时按 label 分组，联合索引两者都覆盖
Index("ix_annotation_boxes_frame_label", AnnotationBox.frame_id, AnnotationBox.label)


class AnnotationKeypoint(Base):
    """一个"人"身上的一组关键点，服务于姿态（pose）训练。

    与 annotation_boxes 的关系：
        annotation_boxes 的一行 = 一个"人的实例"（同时也提供了 pose 训练
        必须的 bbox）。一个实例挂着 K 行关键点，kp_index 从小到大对应
        keypoint_schema.resolve_kpt_schema() 里的 names 顺序。

    为什么 visible 要单独存（而不是"没标的点就不写"）：
        三者在训练时的含义完全不同 ——
            2 = 已标且可见      → 参与 loss
            1 = 已标但被遮挡    → 参与 loss，但会教模型"这个位置可以看不到"
            0 = 未标 / 不确定   → **被忽略**，不产生 loss
        如果"没标"和"标了但看不见"都简单省略，
        模型会被迫把"看不清的点"也学成可见，反而降低鲁棒性。
    """

    __tablename__ = "annotation_keypoints"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(Integer, index=True, nullable=False)
    # 关联到"人的实例"。实例被删时必须一起删，见 service 里的处理
    box_id = Column(Integer, index=True, nullable=False)
    # 关键点在新定义里的序号（0 ~ K-1），与 names 同序
    kp_index = Column(Integer, nullable=False)

    x = Column(Float, nullable=False)
    y = Column(Float, nullable=False)
    # 0=未标（训练忽略）/ 1=遮挡 / 2=可见
    visible = Column(Integer, default=2, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)


Index("ix_annotation_keypoints_box_kp", AnnotationKeypoint.box_id, AnnotationKeypoint.kp_index)
Index("ix_annotation_keypoints_frame", AnnotationKeypoint.frame_id)
