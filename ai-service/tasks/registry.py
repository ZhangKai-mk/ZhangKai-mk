"""任务注册表：加一个任务只改这里。

============================================================================
怎么加一个新任务（三步，不用动框架和其它任务）
============================================================================
1. `tasks/<名字>.py` 里写一个 `BaseTask` 子类，实现 `load()` 与 `run()`。
2. 在本文件的 `TASK_FACTORIES` 里加一行。
3. 在 `settings.py` 的 `TASK_DEFAULTS` 里加默认 FPS（配置项会自动出现
   `TASK_<名字>_FPS`）。`describe()`、自检脚本、前端任务面板都会自动带上它。

============================================================================
依赖顺序（ORDER）
============================================================================
跟踪需要人体框、ReID 需要轨迹 —— 上游结果通过 `context.outputs` 传给下游，
所以顺序不能乱：pose → track → reid；depth 需要人体框（算人的距离）所以放在其后；
face 完全独立，放最后。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tasks.base import BaseTask
from tasks.settings import TaskSettings

# 执行顺序：上游在前。改这里要同时想清楚下游依赖。
TASK_ORDER: tuple = ("pose", "track", "depth", "face", "reid")


def _make(name: str, settings: TaskSettings, detector: Any = None) -> BaseTask:
    if name == "pose":
        from tasks.pose import PoseTask

        return PoseTask(settings, detector=detector)
    if name == "track":
        from tasks.track import TrackTask

        return TrackTask(settings)
    if name == "depth":
        from tasks.depth import DepthTask

        return DepthTask(settings)
    if name == "face":
        from tasks.face import FaceTask

        return FaceTask(settings)
    if name == "reid":
        from tasks.reid import ReIDTask

        return ReIDTask(settings)
    raise KeyError(f"未登记的任务名 {name!r}（请在 tasks/registry.py 里登记）")


# 任务名 → 构造器。新增任务在这里加一行即可。
TASK_FACTORIES: Dict[str, Any] = {
    name: (lambda settings, detector=None, _name=name: _make(_name, settings, detector))
    for name in TASK_ORDER
}


def build_tasks(settings: TaskSettings, detector: Any = None,
                verbose: bool = True) -> Dict[str, BaseTask]:
    """按配置构建并加载所有**已启用**的任务。

    只构建启用中的任务：没开的任务不应该占内存、更不应该触发权重下载。
    """
    tasks: Dict[str, BaseTask] = {}
    for name in TASK_ORDER:
        if name not in settings.enabled:
            continue
        if settings.fps_for(name) <= 0:
            if verbose:
                print(f"  任务 {name}：FPS=0，已跳过")
            continue
        factory = TASK_FACTORIES.get(name)
        if factory is None:
            continue
        task = factory(settings, detector)
        task.load()
        tasks[name] = task
        if verbose:
            status = "可用" if task.available else f"不可用（{task.reason}）"
            print(f"  任务 {name}（{task.title}）@{settings.fps_for(name)}fps：{status}")
    return tasks


def describe_tasks(tasks: Dict[str, BaseTask], settings: TaskSettings) -> List[Dict[str, Any]]:
    """给 /metrics、自检脚本、前端任务面板用的一份完整清单（含未启用的任务）。"""
    described: List[Dict[str, Any]] = []
    for name in TASK_ORDER:
        task = tasks.get(name)
        if task is not None:
            described.append(task.describe())
            continue
        # 未启用的任务也要报出来，否则前端无法解释"为什么没有这个任务的数据"
        described.append({
            "name": name,
            "title": settings.title_for(name),
            "available": False,
            "enabled": False,
            "reason": "未启用（在 .env 的 TASKS_ENABLED 里加上它）",
            "fps": settings.fps_for(name),
        })
    return described
