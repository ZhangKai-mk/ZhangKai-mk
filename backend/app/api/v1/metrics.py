"""运行指标 API：推理耗时 与 推流耗时。

    POST /api/v1/metrics   AI 服务定期写入快照（约每 5 秒一次）
    GET  /api/v1/metrics   前端/运维查询最新快照

不落库，原因见 services/metrics_store.py 的说明。
"""

from fastapi import APIRouter, HTTPException

from app.schemas.metrics import MetricsSnapshot
from app.services.metrics_store import metrics_store

router = APIRouter(prefix="/api/v1", tags=["metrics"])


@router.post("/metrics")
async def push_metrics(payload: MetricsSnapshot):
    metrics_store.update(payload.model_dump())
    return {"ok": True, "cameras": len(payload.cameras)}


@router.get("/metrics")
async def get_metrics():
    record = metrics_store.get()
    if record is None:
        raise HTTPException(status_code=404, detail="No metrics reported yet")
    return record
