"""多模型任务包：深度估计 / 人脸检测（可选打码）/ 姿态识别 / 目标跟踪 / ReID。

用法（实时链路里）：

    from tasks import MultiModelRunner, load_settings

    runner = MultiModelRunner(settings=load_settings(), detector=detector, metrics=metrics)
    runner.warmup(some_frame)                      # 预热，避免首帧卡顿
    result = runner.run(camera_id, frame, detections)   # 每帧调用，内部自己按 FPS 抽样
    runner.mask_faces(camera_id, frame)            # 告警截图前打码（FACE_MASK=1 时生效）
    runner.describe()                              # 任务清单/可用性/耗时

加新任务见 `tasks/registry.py` 顶部说明（三步，不用改框架）。
"""

from __future__ import annotations

from tasks.base import BaseTask, TaskContext, mask_faces_in_frame
from tasks.registry import TASK_ORDER, build_tasks, describe_tasks
from tasks.runner import MultiModelRunner
from tasks.settings import TaskSettings, load_settings, resolve_weight

__all__ = [
    "BaseTask",
    "MultiModelRunner",
    "TaskContext",
    "TaskSettings",
    "TASK_ORDER",
    "build_tasks",
    "describe_tasks",
    "load_settings",
    "mask_faces_in_frame",
    "resolve_weight",
]
