from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.api.v1.alarms import router as alarms_router
from app.api.v1.analysis import router as analysis_router
from app.api.v1.annotations import router as annotations_router
from app.api.v1.cameras import router as cameras_router
from app.api.v1.dashboard import router as dashboard_router
from app.api.v1.detections import router as detections_router
from app.api.v1.devices import router as devices_router
from app.api.v1.metrics import router as metrics_router
from app.api.v1.snapshots import router as snapshots_router
from app.api.v1.streams import router as streams_router
from app.database import init_db
from app.services.alarm_queue_consumer import consumer
from app.services.mqtt_publisher import publisher


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """管理 MQTT 发布器与 Redis 补录消费者的生命周期。

    为什么要把它们的状态**打印出来**：
        这两个外部依赖都被设计成“不可用则静默降级”（MQTT 挂了只影响实时提醒，
        Redis 挂了只影响补录），好处是后端永远不会因为外围组件起不来而挂掉，
        代价是**功能会静默失效**。本项目在 ONNX 后端上已经吃过一次
        “服务看着完全正常、功能永远不触发”的亏，所以这里主动暴露状态。
    """
    mqtt_ok = publisher.start()
    mqtt_info = publisher.describe()
    print("-------------- 实时告警通道 --------------", flush=True)
    if mqtt_ok:
        print(
            f"  MQTT      : 已启动 → {mqtt_info['host']}"
            f"  主题={mqtt_info['topic']}  QoS={mqtt_info['qos']}"
            f"  retain={'on' if mqtt_info['retain'] else 'off'}",
            flush=True,
        )
    else:
        print(f"  MQTT      : 未启用（{mqtt_info['error']}）", flush=True)
        print("              告警仍会正常入库，但前端不会实时弹窗", flush=True)

    consumer.start()
    queue_info = consumer.describe()
    if queue_info["enabled"]:
        print(
            f"  补录队列  : {queue_info['queue']}"
            f"  （每 {queue_info['poll_seconds']:g}s 轮询，轮询中）",
            flush=True,
        )
    else:
        print("  补录队列  : 未启用（未配置 REDIS_URL）", flush=True)
    print("------------------------------------------", flush=True)

    try:
        yield
    finally:
        await consumer.stop()
        publisher.stop()


app = FastAPI(title="Industrial Monitoring Backend", version="0.5.0", lifespan=lifespan)

init_db()
app.include_router(alarms_router)
app.include_router(annotations_router)
app.include_router(cameras_router)
app.include_router(devices_router)
app.include_router(dashboard_router)
app.include_router(streams_router)
app.include_router(snapshots_router)
app.include_router(detections_router)
app.include_router(metrics_router)
app.include_router(analysis_router)


class AlarmPayload(BaseModel):
    camera_id: str = Field(..., description="Camera identifier")
    type: str = Field(..., description="Alarm type, such as sleeping or off_duty")
    message: str = Field(default="", description="Alarm message")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    timestamp: Optional[str] = Field(default=None)


@app.get("/health")
async def health_check():
    # `app` 字段是给 run.sh 的就绪检查用的可识别标识。
    # 只判断 HTTP 200 会出错：同一端口上可能跑着别的服务（曾发生 visionops-backend
    # 占用 8000 且也有 /health，把 run.sh 骗成"后端已就绪"）。
    return {"status": "ok", "service": "backend", "app": "industrial-monitoring"}


@app.get("/api/v1/realtime/status")
async def realtime_status():
    """实时告警通道自检。

    存在的理由：MQTT 与 Redis 都是“不可用则静默降级”的设计，
    光看后端日志很难区分"没告警"和"告警发了但通道坏了"。
    这个接口把两个组件的真实状态一次性暴露，部署验收时用它。
    """
    mqtt_info = publisher.describe()
    queue_info = consumer.describe()
    return {
        "mqtt": mqtt_info,
        "alarm_queue": queue_info,
        "healthy": bool(mqtt_info["connected"]),
    }


@app.post("/api/v1/alarms/legacy")
async def create_alarm_legacy(payload: AlarmPayload):
    return {"ok": True, "data": payload.model_dump(exclude_none=True)}
