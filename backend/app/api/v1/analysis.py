"""多模型分析结果 API（供前端「多模型分析」页使用）。

    POST /api/v1/analysis/{camera_id}   AI 服务写入最新一批多模型结果（默认 5 秒一次）
    GET  /api/v1/analysis/tasks         任务清单（含可用性与不可用原因）
    GET  /api/v1/analysis/{camera_id}   前端轮询单路结果
    GET  /api/v1/analysis               前端轮询全部摄像头

不落库的原因见 `services/analysis_store.py` 的说明。

⚠️ 路由顺序很重要：`/analysis/tasks` **必须**声明在 `/analysis/{camera_id}` 之前，
   否则 FastAPI 会把 "tasks" 当成一个 camera_id 去匹配，接口永远返回 404。
"""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from app.schemas.analysis import AnalysisFrame, AnalysisFrameView
from app.services.analysis_store import analysis_store

router = APIRouter(prefix="/api/v1", tags=["analysis"])


@router.post("/analysis/{camera_id}")
async def push_analysis(camera_id: str, payload: AnalysisFrame):
    """AI 服务上报一批多模型结果。低频调用（默认 5 秒），失败由 AI 侧静默忽略。"""
    analysis_store.update(camera_id, payload.model_dump())
    return {"ok": True, "camera_id": camera_id, "tasks": len(payload.tasks or {})}


@router.get("/analysis/tasks")
async def list_analysis_tasks() -> Dict[str, Any]:
    """任务清单：5 个已知任务 + AI 侧上报的可用性（后端/权重/不可用原因）。

    前端任务面板靠它回答"为什么这个任务没有数据"：
    是没启用、还是模型不可用（会在 `reason` 里写清怎么办）。
    """
    catalog = analysis_store.task_catalog()
    return {
        "items": catalog,
        "enabled": [item["name"] for item in catalog if item.get("enabled", True) and item.get("reported")],
        "available": [item["name"] for item in catalog if item.get("available")],
    }


@router.get("/analysis/{camera_id}", response_model=AnalysisFrameView)
async def get_analysis(camera_id: str):
    record = analysis_store.get(camera_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No analysis data for this camera yet")
    return AnalysisFrameView(**record)


@router.get("/analysis", response_model=List[AnalysisFrameView])
async def list_analysis():
    return [AnalysisFrameView(**record) for record in analysis_store.get_all()]
