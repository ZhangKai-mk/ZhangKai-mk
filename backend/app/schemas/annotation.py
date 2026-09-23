"""数据标注的请求/响应模型。

设计要点：
    - 图片同样用 base64 提交，与报警截图接口保持一致（见 schemas/snapshot.py 的说明）。
    - 坐标一律归一化到 0~1：前端画布尺寸、原图尺寸、训练时的 imgsz 三者都不同，
      只有归一化坐标能在三者之间无损换算。
    - 列表响应只返回元数据，绝不带 BLOB（原因见 SnapshotMeta 的注释）。
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.keypoint_schema import VISIBLE_LABELED


class KeypointIn(BaseModel):
    """一个关键点。坐标为归一化 0~1。"""

    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    # 0=未标（训练忽略）/ 1=遮挡 / 2=可见。默认按"已标可见"处理
    visible: int = Field(default=VISIBLE_LABELED, ge=0, le=2)


class KeypointOut(KeypointIn):
    kp_index: int

    class Config:
        from_attributes = True


class BoxIn(BaseModel):
    """一个矩形标注框，坐标为归一化的左上/右下。"""

    label: str = Field(..., min_length=1, max_length=64, description="类别名，必须在允许名单内")
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)
    # 该实例的关键点（姿态标注）。
    #   空列表 = 这一帧只做检测标注，不参与姿态训练；
    #   非空时必须与当前方案的 K 一致，否则无法对应到具体是哪个点。
    keypoints: List[KeypointIn] = Field(default_factory=list)


class BoxOut(BaseModel):
    """输出用的框。

    刻意**不继承 BoxIn**：输入的关键点只需要 x/y/visible（顺序即索引），
    输出的关键点必须带上 kp_index —— 否则前端拿到的点没有序号，
    既无法按骨架连线，也没法判断是哪个部位。
    """

    id: Optional[int] = None
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    keypoints: List[KeypointOut] = Field(default_factory=list)

    class Config:
        from_attributes = True


class FrameCreate(BaseModel):
    camera_id: str = Field(default="", max_length=64, description="来源摄像头编号，可为空")
    # base64 的 JPEG；带不带 data:image/jpeg;base64, 前缀都兼容
    image_base64: str = Field(..., min_length=1, description="base64 编码的图片内容")
    # 允许为空列表：空框样本即"负样本"（画面里确实没有人），
    # 这类样本能显著降低误检率，是数据集里必须有的东西。
    boxes: List[BoxIn] = Field(default_factory=list)
    note: str = Field(default="", max_length=255)


class BoxesUpdate(BaseModel):
    """重标注：整帧覆盖式更新。

    用覆盖而不是增量增删，是因为前端保存时总是持有"这一帧的全部框"，
    覆盖语义最直接，也不会出现"两个标签页同时改导致框重复"的问题。
    """

    boxes: List[BoxIn] = Field(default_factory=list)
    note: Optional[str] = Field(default=None, max_length=255)


class FrameMeta(BaseModel):
    id: int
    camera_id: str = ""
    width: int = 0
    height: int = 0
    mime_type: str = "image/jpeg"
    image_size: int = 0
    box_count: int = 0
    # 关键点行数（不是人数）。列表页用它区分"只标了框"与"标了姿态"。
    # 它不是数据库列，由列表接口聚合后回填（避免改已有表结构）。
    kpt_count: int = 0
    note: str = ""
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class FrameDetail(FrameMeta):
    boxes: List[BoxOut] = Field(default_factory=list)


class FrameListResponse(BaseModel):
    total: int
    items: List[FrameMeta]


class FrameSaved(FrameDetail):
    """保存/更新后的返回。

    带上 dropped 是有意为之：被丢弃的框（太小、类别不在名单里）如果只是静默忽略，
    使用者会以为标好的框都存进去了，直到训练效果不对才发现。必须回传原因。
    """

    dropped: List[str] = Field(default_factory=list)


class ClassCount(BaseModel):
    label: str
    count: int


class KeypointSchema(BaseModel):
    """前后端共用的姿态定义。前端画骨架、后端导出、预标注映射都用这一份。"""

    mode: str
    label: str = ""
    kpt_shape: List[int] = Field(default_factory=lambda: [7, 3])
    keypoint_count: int = 7
    coco_index: List[int] = Field(default_factory=list)
    names: List[str] = Field(default_factory=list)
    names_zh: List[str] = Field(default_factory=list)
    skeleton: List[List[int]] = Field(default_factory=list)
    flip_idx: List[int] = Field(default_factory=list)


class AnnotationSchema(BaseModel):
    classes: List[str]
    pose: KeypointSchema


class PrelabelRequest(BaseModel):
    image_base64: str = Field(..., min_length=1)
    conf: float = Field(default=0.35, ge=0.05, le=0.95)


class PrelabelPerson(BaseModel):
    label: str = "person"
    score: float = 0.0
    x1: float
    y1: float
    x2: float
    y2: float
    # 长度为 K，顺序与 KeypointSchema.names 一致
    keypoints: List[KeypointIn] = Field(default_factory=list)


class PrelabelResponse(BaseModel):
    # AI 服务不可用时返回 available=False，而不是报错 ——
    # 预标注只是提效手段，不应该阻断手工标注。
    available: bool = False
    message: str = ""
    model_kpt_count: int = 0
    persons: List[PrelabelPerson] = Field(default_factory=list)


class ImportFromSnapshotsRequest(BaseModel):
    limit: int = Field(default=20, ge=1, le=200)
    camera_id: Optional[str] = None
    alarm_type: Optional[str] = None
    prelabel: bool = True


class ImportFromSnapshotsResponse(BaseModel):
    imported: int = 0
    frame_ids: List[int] = Field(default_factory=list)
    prelabeled_frames: int = 0
    skipped: int = 0
    message: str = ""


class AnnotationStats(BaseModel):
    frames: int = 0
    boxes: int = 0
    # 有框的帧（真正参与训练的"正样本"）
    labeled_frames: int = 0
    # 无框的帧（负样本）
    empty_frames: int = 0
    # 有关键点的帧 / 关键点总数
    pose_frames: int = 0
    keypoints: int = 0
    cameras: List[str] = Field(default_factory=list)
    per_class: List[ClassCount] = Field(default_factory=list)


class ExportRequest(BaseModel):
    # 留空则用 settings.ANNOTATION_EXPORT_DIR
    output_dir: Optional[str] = Field(default=None, description="导出目录，必须在项目目录内")
    # detect = 只用框（YOLO 检测）；pose = 带关键点（YOLO 姿态）
    task: str = Field(default="pose", pattern="^(detect|pose)$")
    val_percent: int = Field(default=20, ge=0, le=50, description="验证集比例（%）")
    include_empty: bool = Field(default=True, description="是否导出无框的负样本")
    clean: bool = Field(default=True, description="导出前清空 images/ 与 labels/ 目录")


class ExportResponse(BaseModel):
    output_dir: str
    data_yaml: str
    task: str = "detect"
    classes: List[str]
    # 姿态任务才有：导出进 data.yaml 的 kpt_shape / flip_idx
    kpt_shape: Optional[List[int]] = None
    flip_idx: Optional[List[int]] = None
    train_images: int
    val_images: int
    total_boxes: int
    total_keypoints: int = 0
    boxes_without_keypoints: int = 0
    skipped_empty: int
    empty_included: bool
    effective_val_percent: int
    skipped_bad_label: int


class ClassesResponse(BaseModel):
    classes: List[str]
