"""多模型分析结果的 Schema。

============================================================================
为什么用"宽松 Schema"
============================================================================
多模型结果是**五个任务各自不同的结构**（深度给米与占比、人脸给框、跟踪给轨迹、
ReID 给全局 id），而且以后还会加任务。如果每个任务的字段都在这里声明一遍：
    · 后端每加一个任务就要改一次 schema，前端也要跟着改类型定义；
    · 某个任务多带一个调试字段就会被 422 拒掉，现场只看到"上报失败"。
所以这里只把**共同的骨架**（frame_ts / tasks / task_ts / task_meta）声明出来，
各任务的具体字段透传（`extra="allow"`）—— 与既有的 `/api/v1/metrics`
（`schemas/metrics.py` 的 `MetricsSnapshot`）是同一套做法。

契约（AI 侧 `ai-service/tasks/` 产生，见 `tasks/registry.py`）：

    {
      "frame_ts": 1758... ,                 # 这一批结果的采集时间（epoch 秒）
      "tasks": {
        "depth": {"meters": {...}, "ratio": {...}, "heatmap_jpeg_base64": "..."},
        "face":  {"backend": "yunet", "count": 16, "faces": [{"bbox": [...], "score": 0.88}]},
        "pose":  {"count": 6, "postures": {"sitting": 4}, "sleeping_candidates": 0},
        "track": {"count": 6, "tracks": [{"track_id": 3, "bbox": [...], ...}]},
        "reid":  {"encoder": "...", "gallery_size": 12, "matches": [...]}
      },
      "task_ts": {"depth": 1758..., "face": 1758...},   # 每个任务各自的采样时间
      "task_meta": [{"name": "depth", "title": "深度估计", "available": true, ...}]
    }
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AnalysisFrame(BaseModel):
    """AI 服务 → 后端：一路摄像头的多模型分析结果（写入契约）。"""

    model_config = {"extra": "allow"}

    frame_ts: Optional[float] = Field(
        default=None, description="这一批结果的采集时间（AI 侧 epoch 秒）")
    tasks: Dict[str, Any] = Field(
        default_factory=dict, description="任务名 → 该任务的产出（结构由任务自己定义）")
    task_ts: Dict[str, float] = Field(
        default_factory=dict,
        description="任务名 → 该任务最近一次采样时间。低频任务（人脸 0.5fps）"
                    "的结果会被累积保留，靠它区分新鲜度")
    task_meta: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="任务清单与可用性（开了哪些、用的什么后端、为什么不可用）")


class AnalysisFrameView(BaseModel):
    """后端 → 前端：附带新鲜度信息（读出契约）。"""

    model_config = {"extra": "allow"}

    camera_id: str
    frame_ts: Optional[float] = None
    tasks: Dict[str, Any] = Field(default_factory=dict)
    task_ts: Dict[str, float] = Field(default_factory=dict)
    task_meta: List[Dict[str, Any]] = Field(default_factory=list)
    # 每个任务距"最新一帧"有多旧（秒）。低频任务天然比高频任务旧，这是正常的，
    # 前端要按**任务自己的频率**判断，而不是一刀切地清空。
    task_age_seconds: Dict[str, float] = Field(default_factory=dict)
    task_count: int = Field(default=0, description="本次结果里有几个任务的产出")
    age_seconds: float = Field(default=0.0, description="整条记录距今多久（秒）")
    stale: bool = Field(default=False, description="AI 侧是否已停止上报")
