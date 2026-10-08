"""知识蒸馏（KD）—— 实验注册表与默认超参。

============================================================================
为什么要有这个文件
============================================================================
KD 要跑的不是"一次训练"，而是一组对照实验（随机初始化 / 迁移初始化 /
SiLU / ReLU / 加不加特征蒸馏 / 官方框架对照……）。如果每组都写一个 train 命令，
时间一长就没人记得清"G2 和 G3 到底差在哪"，数字也就没法横比。

所以把"一组蒸馏配置"抽象成一条注册项：

    KDExperiment(name, activation, init, mode, hyper, epochs, ...)

训练脚本只认名字，其余全部从注册表读 —— 与项目既有风格一致
（见 `change/variants.py`、`change/quant_targets.py`）。

============================================================================
默认超参是怎么定的（都来自 B0 探针的实测，不是拍脑袋）
============================================================================
- `temperature=4.0`：软化 teacher 的分布。太小(≈1)等于硬标签、丢了"不确定度"，
  太大(≈20)会把分布压平成均匀分布、梯度信号消失。4 是分类 KD 的常用起点。
- `w_box=1.0 / w_cls=1.0 / w_kpt=2.0`：关键点权重最高 —— 本项目真正用来
  判断睡岗的就是关键点，框和分类只是附带目标。
- `conf_min=0.3`：teacher 在目标场景的关键点置信均值只有 0.63、还有 26% 的点
  低于 0.3（B0 探针实测），这些点的坐标就是噪声，必须按置信度加权/掩码，
  否则等于"把噪声当老师教"。
- `w_feat=0.0`（默认关）：特征蒸馏留开关，等三路响应蒸馏出结果后再单独开一组。

============================================================================
帧区间的划分（全项目共用口径，改了就没法和既有数字对比）
============================================================================
    output3/   0 ~  99   → 量化校准集（calib.npz）
    output3/ 300 ~ 319   → 量化精度评测集（quant_results.csv）
    output3/ 320 ~ 484   → **本 KD 训练集**（避开上面两批，互不污染）
    output3/ 300 ~ 319   → **本 KD 评测集**（与量化评测同批，两张表可拼在一起看）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent

TEACHER_DEFAULT = AI_SERVICE_DIR / "models" / "yolov8n-pose.pt"
STUDENT_YAML = CHANGE_DIR / "yolov8n-pose7-relu.yaml"
STUDENT_YAML_SILU = CHANGE_DIR / "yolov8n-pose7.yaml"     # 可能不存在，见 build 逻辑

GT_IMAGES_DIR = CHANGE_DIR / "data" / "annotations" / "images"
GT_DATA_YAML = CHANGE_DIR / "data" / "annotations" / "data.yaml"
FRAMES_DIR = PROJECT_ROOT / "output3"

# KD 专用的数据集（由 kd_dataset.py 生成）
PSEUDO_DIR = CHANGE_DIR / "data" / "kd_pseudo"

RUNS_DIR = AI_SERVICE_DIR / "runs" / "kd"
MODELS_DIR = AI_SERVICE_DIR / "models"
EXPERIMENTS_DIR = CHANGE_DIR / "experiments"
KD_RESULTS_CSV = EXPERIMENTS_DIR / "kd_results.csv"
REPORTS_DIR = KD_DIR / "reports"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 帧区间（见文件头说明）
KD_FRAME_RANGE = (320, 485)
EVAL_FRAME_RANGE = (300, 320)

# 数据集口径
KPT_SHAPE = (7, 3)
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5]
CLASS_NAMES = {0: "person"}


# ===========================================================================
# 超参
# ===========================================================================
@dataclass(frozen=True)
class KDHyper:
    """一组蒸馏超参。每个实验可以单独覆盖。"""

    temperature: float = 4.0
    w_box: float = 1.0
    w_cls: float = 1.0
    # w_kpt 定为 5.0（而不是想当然的 2.0）：蒸馏项之间是直接相加的，权重必须按
    # **各损失项的实际数值量级**配。实测收敛后 kd_cls≈6.0、kd_kxy≈0.22、kd_kcf≈0.65，
    # 用 2.0 时关键点两项合计只占整个蒸馏损失的 21%，框/分类项把关键点信号压住了。
    w_kpt: float = 5.0
    w_feat: float = 0.0
    conf_min: float = 0.3
    cls_gamma: float = 1.0
    feat_norm: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)

    def describe(self) -> str:
        parts = [f"T={self.temperature}", f"box={self.w_box}", f"cls={self.w_cls}",
                 f"kpt={self.w_kpt}", f"feat={self.w_feat}", f"conf_min={self.conf_min}"]
        return " ".join(parts)


@dataclass(frozen=True)
class KDExperiment:
    """一组"待跑的蒸馏实验"。

    activation: student 的激活函数（relu / silu）。ReLU 版本是本项目的目标结构。
    init:       student 的起点。random = 从 yaml 随机初始化；transfer = 从 teacher
                迁移权重（复用 train_pose_annotations.py 的关键点行切片）。
    mode:       kd = 用本目录自实现的 KDPoseLoss；official = 用 ultralytics 自带的
                特征蒸馏（distill_model=），作为"官方框架够不够用"的对照。
    """

    name: str
    activation: str = "relu"
    init: str = "random"
    mode: str = "kd"
    hyper: KDHyper = field(default_factory=KDHyper)
    epochs: int = 60
    imgsz: int = 640
    batch: int = 16
    lr0: float = 0.005
    amp: bool = False
    dis: float = 6.0                     # 仅 official 模式用
    note: str = ""

    def student_yaml(self) -> Path:
        """7 点结构 yaml。项目里只有一份（自带 ReLU），SiLU 版靠不打激活补丁实现。"""
        return STUDENT_YAML


EXPERIMENTS: Dict[str, KDExperiment] = {
    # ---------------- 核心三组：随机 / 迁移 / SiLU ----------------
    "G2_relu_random_kd": KDExperiment(
        name="G2_relu_random_kd",
        activation="relu",
        init="random",
        note="7点+ReLU、随机初始化、只用 KD（框来自 teacher 伪标签，关键点 100% 来自 KD）",
    ),
    "G3_relu_transfer_kd": KDExperiment(
        name="G3_relu_transfer_kd",
        activation="relu",
        init="transfer",
        note="7点+ReLU、从 teacher 迁移初始化、只用 KD（预期最好：迁移+蒸馏互补）",
    ),
    "G2p_silu_random_kd": KDExperiment(
        name="G2p_silu_random_kd",
        activation="silu",
        init="random",
        note="7点+SiLU、随机初始化、只用 KD（用来验证 ReLU 是不是真障碍）",
    ),
    # ---------------- 特征蒸馏（默认关，出结果后再单独跑一组） ----------------
    "G2_relu_random_kd_feat": KDExperiment(
        name="G2_relu_random_kd_feat",
        activation="relu",
        init="random",
        hyper=KDHyper(temperature=4.0, w_box=1.0, w_cls=1.0, w_kpt=5.0, w_feat=0.5),
        note="在 G2 基础上加特征蒸馏（单变量对比：只多了 features 一项）",
    ),
    # ---------------- 官方框架对照 ----------------
    "GA_official_transfer": KDExperiment(
        name="GA_official_transfer",
        activation="relu",
        init="transfer",
        mode="official",
        note="用 ultralytics 自带蒸馏（只有 neck 特征蒸馏，不碰关键点分支）——对照组",
    ),
}


def get_experiment(name: str) -> KDExperiment:
    experiment = EXPERIMENTS.get(name)
    if experiment is None:
        available = "、".join(sorted(EXPERIMENTS))
        raise KeyError(f"未知实验 {name!r}。可用：{available}")
    return experiment


def list_experiments() -> List[KDExperiment]:
    return [EXPERIMENTS[key] for key in sorted(EXPERIMENTS)]


def describe_experiment(experiment: KDExperiment) -> List[str]:
    lines = [
        f"实验：{experiment.name}",
        f"  student：7 点，激活 {experiment.activation}，初始化 {experiment.init}",
        f"  蒸馏模式：{experiment.mode}"
        + ("（本项目自实现 KDPoseLoss）" if experiment.mode == "kd" else "（ultralytics 内置 distill_model=）"),
        f"  超参：{experiment.hyper.describe()}",
        f"  训练：epochs={experiment.epochs} imgsz={experiment.imgsz} "
        f"batch={experiment.batch} lr0={experiment.lr0} amp={experiment.amp}",
        f"  说明：{experiment.note}",
    ]
    return lines


def pseudo_data_yaml() -> Path:
    """KD 训练数据集的 data.yaml（由 kd_dataset.py 生成）。"""
    return PSEUDO_DIR / "data.yaml"
