"""多模型任务配置：全部通过环境变量（`.env`）控制。

============================================================================
为什么把配置集中在这里
============================================================================
多模型最怕的是"改一个功能要翻三份配置、代码里还有一份默认值，谁生效说不清"。
所以约定：**`.env` 是唯一入口，本文件是唯一的解析点**。
`stream_puller.py`（实时链路）、`check_tasks.py`（自检脚本）、
以及单元测试都从这里取配置，保证"看到的行为"和"测到的行为"是同一套。

============================================================================
默认值的原则：不改变现有行为
============================================================================
本项目原本只做「姿态 + 睡岗」，这套多模型框架是**叠加**上去的：
`TASKS_ENABLED` 为空或只含 pose 时，实时链路的检测/告警逻辑与以前完全一致。
默认 `pose,track` —— 这两个任务复用主链路已经算出来的结果，几乎不增加开销。

============================================================================
每个任务都可以单独设频率（这是能落地的关键）
============================================================================
5 路 × 4fps 每帧跑 5 个模型会把 CPU 吃光（实测 1280 分辨率下单帧姿态就要 192ms/CPU）。
所以每个任务独立设 FPS：需要"秒级事件"的任务（人脸、深度、ReID）低频抽样就够，
`TASK_<名字>_FPS=0` 即等于关闭该任务。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 任务名 → （中文名，默认 FPS）
TASK_DEFAULTS: Dict[str, Tuple[str, float]] = {
    "depth": ("深度估计", 1.0),
    "face": ("人脸检测（可选打码）", 0.5),
    "pose": ("姿态识别", 4.0),
    "track": ("目标跟踪", 4.0),
    "reid": ("跨镜重识别（ReID）", 1.0),
}

DEFAULT_ENABLED = ("pose", "track")


def _env(*names: str, default: str = "") -> str:
    """按顺序取第一个非空环境变量（支持"新名字/旧名字"兼容）。"""
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, default=str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, default=str(default))))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    return _env(name, default="1" if default else "0").lower() in ("1", "true", "yes", "on")


@dataclass
class TaskSettings:
    """所有任务的配置快照（不可变使用：构建一次，全生命周期复用）。"""

    enabled: Tuple[str, ...] = DEFAULT_ENABLED
    fps: Dict[str, float] = field(default_factory=dict)
    # 上报：多模型结果推送后端的间隔（秒）。与 METRICS_REPORT_SEC 同量级即可。
    report_interval: float = 5.0

    # ---- 深度估计 ----
    depth_weights: str = "models/yolo26n-depth.pt"
    depth_imgsz: int = 640
    depth_heatmap: bool = True          # 是否把伪彩深度图（base64 PNG）一起上报
    depth_heatmap_size: Tuple[int, int] = (160, 90)   # 宽 x 高，越小越省带宽
    depth_near_meters: float = 2.0      # "近景"阈值（米）
    depth_far_meters: float = 5.0       # "远景"阈值（米）

    # ---- 人脸（检测 + 可选打码；**不做身份识别**，原因见 face.py）----
    face_backend: str = "auto"          # auto | yunet | mediapipe | haar
    face_model: str = "models/face_detection_yunet.onnx"
    face_min_score: float = 0.6
    face_mask: bool = False             # 是否对检测到的人脸做模糊/马赛克
    face_mask_mode: str = "blur"        # blur | pixelate
    face_mask_strength: int = 15        # 模糊核大小 / 马赛克块大小
    face_padding: float = 1.3           # 打码区域比人脸框放大多少（更保险）

    # ---- 姿态 ----
    pose_include_keypoints: bool = False   # 上报是否带关键点（数据量大，默认不带）

    # ---- 跟踪 ----
    track_backend: str = "builtin"      # builtin（零额外模型）| ultralytics（ByteTrack/BoT-SORT）
    track_tracker: str = "bytetrack"    # 仅 ultralytics 后端：bytetrack | botsort | deepocsort | ocsort
    track_weights: str = ""             # 留空 = 复用 YOLO_WEIGHTS
    track_match_iou: float = 0.30       # builtin：允许匹配的最低 IoU
    track_max_lost: float = 2.0         # builtin：轨迹丢失后保留多少秒（再找不到就删）
    track_min_hits: int = 2             # builtin：连续命中多少次才对外报（抑制闪烁）

    # ---- ReID ----
    reid_weights: str = "models/yolo26n-reid.onnx"
    # 外观编码器的 CPU 线程数（intra_op）。**不是调优项，是能不能常开的关键**：
    # onnxruntime 默认按物理核数开线程（本机 24），而 ReID 一次只编码十几个
    # 224×224 的小图 —— 线程同步开销远大于收益，实测单次调用会烧掉 11 核
    # （6 路并发时整机 22 核），改成 2 之后同样耗时只占 1.4 核。
    reid_num_threads: int = 2
    reid_sim_threshold: float = 0.70    # 余弦相似度高于此值认为是同一个人
    reid_gallery_ttl: float = 300.0     # 底库条目多久没出现就清理（秒）
    reid_smooth: float = 0.6            # 同一轨迹内特征平滑系数（0=不平滑）

    # ---- 通用 ----
    weights_root: Path = Path("models")
    yolo_weights: str = "models/yolov8n-pose.pt"   # 主链路权重（复用给 track 的 ultralytics 后端）

    @property
    def enabled_tasks(self) -> List[str]:
        return [name for name in self.enabled if self.fps_for(name) > 0]

    def fps_for(self, name: str) -> float:
        if name in self.fps:
            return self.fps[name]
        return TASK_DEFAULTS.get(name, ("", 0.0))[1]

    def title_for(self, name: str) -> str:
        return TASK_DEFAULTS.get(name, (name, 0.0))[0]

    def describe(self) -> Dict:
        """给 /metrics 与前端看的一份"当前启用了什么"的说明。"""
        return {
            "enabled": list(self.enabled),
            "active": self.enabled_tasks,
            "fps": {name: self.fps_for(name) for name in TASK_DEFAULTS},
            "report_interval_sec": self.report_interval,
            "titles": {name: self.title_for(name) for name in TASK_DEFAULTS},
        }


def load_settings() -> TaskSettings:
    """从环境变量构造配置（`.env` 已由 run.sh 加载）。"""
    raw_enabled = _env("TASKS_ENABLED", default=",".join(DEFAULT_ENABLED))
    enabled: List[str] = []
    for item in raw_enabled.replace(";", ",").split(","):
        name = item.strip().lower()
        if not name:
            continue
        if name not in TASK_DEFAULTS:
            # 打错名字要看得见：静默忽略会让人以为"开了但没生效"
            print(f"⚠️ 未知任务名 {name!r}（可用：{'、'.join(TASK_DEFAULTS)}），已忽略")
            continue
        if name not in enabled:
            enabled.append(name)

    fps: Dict[str, float] = {}
    for name, (_, default_fps) in TASK_DEFAULTS.items():
        # 每个任务一个开关：TASK_DEPTH_FPS / TASK_FACE_FPS / ...
        value = _env_float(f"TASK_{name.upper()}_FPS", default_fps)
        fps[name] = max(0.0, value)
    # 姿态任务默认跟随主链路的 DETECT_FPS，避免"主链路 4fps、任务 1fps"这种说不清的差异
    if "TASK_POSE_FPS" not in os.environ:
        fps["pose"] = _env_float("DETECT_FPS", fps["pose"])
    if "TASK_TRACK_FPS" not in os.environ:
        fps["track"] = _env_float("DETECT_FPS", fps["track"])

    width, height = 160, 90
    size_env = _env("DEPTH_HEATMAP_SIZE", default="160x90").lower().replace(" ", "")
    if "x" in size_env:
        try:
            left, right = size_env.split("x", 1)
            width, height = int(left), int(right)
        except ValueError:
            pass

    return TaskSettings(
        enabled=tuple(enabled),
        fps=fps,
        report_interval=_env_float("ANALYSIS_REPORT_SEC", 5.0),
        depth_weights=_env("DEPTH_WEIGHTS", default="models/yolo26n-depth.pt"),
        depth_imgsz=_env_int("DEPTH_IMGSZ", 640),
        depth_heatmap=_env_bool("DEPTH_HEATMAP", True),
        depth_heatmap_size=(width, height),
        depth_near_meters=_env_float("DEPTH_NEAR_M", 2.0),
        depth_far_meters=_env_float("DEPTH_FAR_M", 5.0),
        face_backend=_env("FACE_BACKEND", default="auto").lower(),
        face_model=_env("FACE_MODEL", default="models/face_detection_yunet.onnx"),
        face_min_score=_env_float("FACE_MIN_SCORE", 0.6),
        face_mask=_env_bool("FACE_MASK", False),
        face_mask_mode=_env("FACE_MASK_MODE", default="blur").lower(),
        face_mask_strength=_env_int("FACE_MASK_STRENGTH", 15),
        face_padding=_env_float("FACE_PADDING", 1.3),
        pose_include_keypoints=_env_bool("POSE_INCLUDE_KEYPOINTS", False),
        track_backend=_env("TRACK_BACKEND", default="builtin").lower(),
        track_tracker=_env("TRACK_TRACKER", default="bytetrack").lower(),
        track_weights=_env("TRACK_WEIGHTS", default=""),
        track_match_iou=_env_float("TRACK_MATCH_IOU", 0.30),
        track_max_lost=_env_float("TRACK_MAX_LOST_SEC", 2.0),
        track_min_hits=_env_int("TRACK_MIN_HITS", 2),
        reid_weights=_env("REID_WEIGHTS", default="models/yolo26n-reid.onnx"),
        reid_num_threads=_env_int("REID_NUM_THREADS", 2),
        reid_sim_threshold=_env_float("REID_SIM_THRESHOLD", 0.70),
        reid_gallery_ttl=_env_float("REID_GALLERY_TTL_SEC", 300.0),
        reid_smooth=_env_float("REID_SMOOTH", 0.6),
        yolo_weights=_env("YOLO_WEIGHTS", default="models/yolov8n-pose.pt"),
    )


def resolve_weight(path: str, root: Optional[Path] = None) -> Path:
    """把权重路径解析成绝对路径（相对 ai-service/ 解析，与既有代码一致）。"""
    base = Path(__file__).resolve().parent.parent   # ai-service/
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    if candidate.exists():
        return candidate
    if root is not None:
        alternative = base / root / Path(path).name
        if alternative.exists():
            return alternative
    return candidate
