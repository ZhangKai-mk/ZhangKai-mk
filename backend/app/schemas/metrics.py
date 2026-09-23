"""运行指标的数据模型。

设计说明：
    指标结构比较深（每路摄像头下有推理分段耗时、推流耗时等），
    而且随着采集项增加会不断变化。所以这里用宽松的 Dict 承载，
    避免"每加一个指标就要改一次 schema"的维护负担。
    外层的 uptime / cameras 仍然显式声明，保证基本契约稳定。
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class MetricsSnapshot(BaseModel):
    # 允许携带额外字段，方便 AI 服务逐步增加新指标而不用改后端
    model_config = {"extra": "allow"}

    uptime_seconds: float = Field(default=0.0, description="AI 服务已运行秒数")
    cameras: Dict[str, Any] = Field(default_factory=dict, description="按摄像头 id 组织的指标")
    weights: Optional[str] = Field(default=None, description="当前使用的模型权重文件")
    device: Optional[str] = Field(default=None, description="推理设备，0 表示 GPU 0")
