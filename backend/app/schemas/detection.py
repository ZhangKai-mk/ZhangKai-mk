"""检测结果的数据模型。

坐标约定（非常重要）：
    bbox 与 keypoints 全部使用**归一化坐标**（0.0 ~ 1.0），相对于原始帧的宽高。

    原因：AI 推理用的是 1920x1080 的原始帧，而前端 <video> 的显示尺寸取决于
    窗口大小和 CSS（例如 900x506）。如果传像素坐标，前端必须知道原始帧尺寸
    并做换算，一旦视频被 CSS 拉伸/crop 就会错位。
    归一化后，前端只需乘上“视频实际渲染尺寸”即可对齐。
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class Detection(BaseModel):
    label: str = Field(default="person", description="类别名")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    # [x1, y1, x2, y2]，归一化
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    # 行为姿态判定结果：standing / sitting / lying / sleeping / unknown
    posture: str = Field(default="unknown")
    # 17 个 COCO 关键点的归一化坐标 [x, y, conf]
    keypoints: Optional[List[List[float]]] = None


class SleepingProgress(BaseModel):
    """睡岗双条件判定的进度，用于让运维人员看清"为什么还没报警"。

    睡岗需要同时满足：
        条件一 posture_seconds >= required_posture_seconds（睡姿持续够久）
        条件二 still_seconds   >= required_still_seconds（保持静止够久）
    """

    posture_seconds: float = 0.0
    still_seconds: float = 0.0
    motion: float = 0.0
    required_posture_seconds: float = 0.0
    required_still_seconds: float = 0.0


class DetectionFrame(BaseModel):
    frame_width: int = Field(default=0, ge=0)
    frame_height: int = Field(default=0, ge=0)
    # 是否为告警帧（前端可高亮显示）
    alarm: bool = Field(default=False)
    alarm_type: Optional[str] = None
    detections: List[Detection] = Field(default_factory=list)
    sleeping_progress: Optional[SleepingProgress] = None


class DetectionFrameView(BaseModel):
    camera_id: str
    frame_width: int = 0
    frame_height: int = 0
    alarm: bool = False
    alarm_type: Optional[str] = None
    detections: List[Detection] = Field(default_factory=list)
    sleeping_progress: Optional[SleepingProgress] = None
    # 距上次更新的秒数；stale=True 表示推理已停止，前端应清空画面上的框
    age_seconds: float = 0.0
    stale: bool = False
