"""知识蒸馏实验台 —— 注册表（**这就是可扩展点**）。

============================================================================
这个文件解决什么问题
============================================================================
蒸馏不是一个模型，而是一族"老师 × 学生 × 数据配方 × 损失配方"的组合：
    teacher = 官方 17 点 pose / 更大的 pose 模型 …
    student = 7点 SiLU / 7点 ReLU / DW 头 …
    数据    = 只用无标注帧 / 无标注 + 少量真框 …
    损失    = 三路响应（box/cls/kpt） / 再加特征 …

每换一个组合就改一遍训练脚本，实验就会烂尾。所以这里沿用项目既有实验台的做法
（`variants.py`、`quant_targets.py`），把每一种"角色"抽象成一条注册项：

    TeacherSpec / StudentSpec / DatasetSpec / DistillSpec / ExperimentSpec

新增一种改法 = 在对应的字典里加一行，训练/评测/报表代码一行都不用动。

============================================================================
⚠️ 三条决定成败的口径（都来自 B0 探针的实测，不是猜测）
============================================================================
1. **teacher 的关键点质量只是"中等"**（output3 300~319 帧：关键点置信均值 0.63、
   26% 的点低于 0.3、7 点全可见的实例只占 9.4%）。所以 `kpt_conf_min` 不是可选项：
   低置信点必须被掩掉，否则等于把噪声当老师教。
2. **teacher 与 student 的 head 输出只差关键点那一段**
   （boxes 64↔64、scores 1↔1、feats 64/128/256 完全一致，kpts 51↔21）。
   所以蒸馏就是"整张量逐元素对齐 + 关键点切片"，锚点已经跨尺度 flatten 好（8400），
   不需要自己处理多尺度拼接顺序。
3. **13 张标注图里的关键点全是 0**（数据集现状）：GT 只能供 box/cls 两路，
   关键点分支的监督 100% 来自蒸馏。这不是缺陷，是这套方案存在的理由。

============================================================================
用法
============================================================================
    cd ai-service/change
    python kd/train_kd.py --list                 # 看有哪些实验
    python kd/train_kd.py --experiment G2_relu_random   # 训一个
    python kd/kd_eval.py --student ... --teacher ...    # 评测对比
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
PROJECT_ROOT = AI_SERVICE_DIR.parent

# 混合数据集（GT 图 + 无标注帧的软链接视图）的落地目录。
# 放在 change/data/ 下与 annotations / detect 平级。
MIXED_DATA_DIR = CHANGE_DIR / "data" / "kd_mixed"

# 训练产物（与 runs/pose 平级）
RUNS_DIR = AI_SERVICE_DIR / "runs" / "kd"
# 导出 ONNX 的落地目录（项目既有口径：ai-service/models/）
EXPORT_DIR = AI_SERVICE_DIR / "models"
EXPERIMENTS_DIR = CHANGE_DIR / "experiments"
KD_RESULTS_CSV = EXPERIMENTS_DIR / "kd_results.csv"

# 冻结帧评测集：与量化评测用同一批（300~319），这样两张表能横向拼在一起看。
# 前 100 帧是 calib.npz 的校准集，必须避开。
EVAL_FRAME_RANGE = (300, 320)


@dataclass(frozen=True)
class TeacherSpec:
    name: str
    path: str                                  # 相对 ai-service/
    kpt_shape: Tuple[int, int] = (17, 3)
    note: str = ""

    def resolve(self) -> Path:
        candidate = Path(self.path)
        return candidate if candidate.is_absolute() else (AI_SERVICE_DIR / candidate)


@dataclass(frozen=True)
class StudentSpec:
    name: str
    yaml: str                                  # 相对 change/
    kpt_shape: Tuple[int, int] = (7, 3)
    relu: bool = True
    init_from: str = ""                        # 迁移起点（相对 ai-service/ 或 change/）
    init_transfer: str = "none"                # none | kpt_slice
    note: str = ""

    def resolve_yaml(self) -> Path:
        candidate = Path(self.yaml)
        return candidate if candidate.is_absolute() else (CHANGE_DIR / candidate)

    def resolve_init(self) -> Optional[Path]:
        if not self.init_from:
            return None
        candidate = Path(self.init_from)
        if candidate.is_absolute():
            return candidate
        for base in (AI_SERVICE_DIR, CHANGE_DIR):
            if (base / self.init_from).exists():
                return base / self.init_from
        return AI_SERVICE_DIR / self.init_from


@dataclass(frozen=True)
class DatasetSpec:
    """数据配方：少量真框（GT） + 大量无标注帧（只用来对齐 teacher 的输出）。

    gt_ratio 是**每个 batch 里 GT 图的比例**，不是整个数据集的比例。
    为什么按 batch 控制：如果按数据集比例随机采样，一个 batch 里可能混着
    "有 GT" 和 "没 GT" 的样本，而 v8 的损失会把"没 GT 的样本"当成背景图
    （把那些人的分类分数往 0 压）—— 这正好和蒸馏的目标相反。
    所以这里让**每个 batch 内部同质**（要么全是 GT 图，要么全是无标注帧）。
    """

    name: str
    gt_data_yaml: str = "change/data/annotations/data.yaml"
    gt_ratio: float = 0.25
    unlabeled_dirs: Tuple[str, ...] = ("output3",)
    frame_range: Tuple[int, int] = (320, 485)   # 避开校准集(0~99)与评测集(300~319)
    note: str = ""

    def resolve_data_yaml(self) -> Path:
        candidate = Path(self.gt_data_yaml)
        if candidate.is_absolute():
            return candidate
        for base in (PROJECT_ROOT, AI_SERVICE_DIR, CHANGE_DIR):
            if (base / self.gt_data_yaml).exists():
                return base / self.gt_data_yaml
        return PROJECT_ROOT / self.gt_data_yaml


@dataclass(frozen=True)
class DistillSpec:
    """损失配方。默认值是"先跑通、再调"的保守起点，实测后按日志调。

    temperature    软化 teacher 输出的温度。取 4 是因为 teacher 的 DFL/分类 logits
                   本身比较尖，不软化的话负样本上的梯度几乎为 0，学生学不到"哪里不该有峰"。
    box_weight     DFL 分布对齐（16 个 bin 上做 KL）
    cls_weight     person 分数对齐（sigmoid 后用 BCE 学软目标）
    kpt_weight     关键点对齐（x,y 用置信度加权 MSE、conf 用 BCE）—— 本项目最关心的一项
    kpt_conf_min   teacher 关键点低于该置信度就不参与 x,y 的蒸馏（B0 实测 26% 的点 <0.3）
    feat_weight    neck P3/P4/P5 特征蒸馏。默认 0（关）。
                   ⚠️ 注意 ultralytics 官方 `distill_model=` 做的就是这件事，
                   所以这一项和"官方对照"是同一件事的两种实现，别当成两个独立增益叠加。
    feat_norm      特征先逐通道标准化再算 MSE。teacher 是 SiLU、student 是 ReLU，
                   不归一化的话特征 MSE 会主导整个损失（实测风险，不是理论担忧）。
    gt_weight      真框那一支的权重（α）。GT 只有 168 个框、且没有关键点，
                   权重不宜大，否则会把蒸馏项压没。
    """

    name: str
    temperature: float = 4.0
    box_weight: float = 1.0
    cls_weight: float = 1.0
    kpt_weight: float = 2.0
    kpt_conf_min: float = 0.30
    feat_weight: float = 0.0
    feat_norm: bool = True
    gt_weight: float = 1.0
    note: str = ""


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    student: str
    teacher: str
    dataset: str
    distill: str
    image_size: int = 640
    epochs: int = 60
    batch: int = 16
    lr0: float = 0.005          # 比常规 0.01 低：蒸馏要"保真"，不是"重学"
    warmup_head_epochs: int = 0  # >0 时前若干轮只训 head（可选技巧）
    seed: int = 0
    note: str = ""


# ===========================================================================
# 注册表
# ===========================================================================
TEACHERS: Dict[str, TeacherSpec] = {
    "official_pose17": TeacherSpec(
        path="models/yolov8n-pose.pt",
        kpt_shape=(17, 3),
        name="official_pose17",
        note="官方 COCO-pose 权重（17 点）。与 student 同为 yolov8n 结构 → neck 通道完全一致",
    ),
}


STUDENTS: Dict[str, StudentSpec] = {
    "pose7_relu_random": StudentSpec(
        name="pose7_relu_random",
        yaml="yolov8n-pose7-relu.yaml",
        relu=True,
        init_from="",
        init_transfer="none",
        note="7 点 + ReLU，随机初始化。用来回答\"KD 本身能不能训出可用的姿态模型\"",
    ),
    "pose7_relu_transfer": StudentSpec(
        name="pose7_relu_transfer",
        yaml="yolov8n-pose7-relu.yaml",
        relu=True,
        init_from="models/yolov8n-pose.pt",
        init_transfer="kpt_slice",
        note="7 点 + ReLU，从 17 点权重按关键点行切片迁移。"
             "⚠️ 实测这条迁移路线会打坏起点（检出 0 人）—— 蒸馏能不能救回来是要验证的东西",
    ),
    "pose7_silu_random": StudentSpec(
        name="pose7_silu_random",
        yaml="yolov8n-pose-silu7.yaml",   # 见下方说明：由 train_kd.py 自动生成
        relu=False,
        init_from="",
        init_transfer="none",
        note="7 点 + SiLU，随机初始化。用来验证\"ReLU 是不是学习的真正障碍\"",
    ),
}

# ⚠️ 关于 pose7_silu_random 的结构文件：项目现有的 `yolov8n-pose7-relu.yaml` 名字里
# 带 relu，但 ReLU 实际是靠 `Conv.default_act` 补丁在**建模型之前**打上去的
# （见 variants.prepare_build）。也就是说同一份 yaml 不打补丁就是 SiLU 版。
# 所以下面这个"文件名"并不需要真实存在，train_kd.py 会回退到共用的 yaml：
STRUCT_DEFAULT_YAML = "yolov8n-pose7-relu.yaml"


DATASETS: Dict[str, DatasetSpec] = {
    "mix_gt_unlabeled": DatasetSpec(
        name="mix_gt_unlabeled",
        gt_ratio=0.25,
        frame_range=(320, 485),
        note="每个 batch 25% 来自 22 张有框 GT 图，75% 来自 output3 无标注帧",
    ),
    "unlabeled_only": DatasetSpec(
        name="unlabeled_only",
        gt_ratio=0.0,
        frame_range=(320, 485),
        note="纯无标注：完全没有人工标签，只对齐 teacher 的输出（\"零标注蒸馏\"）",
    ),
}


DISTILLS: Dict[str, DistillSpec] = {
    "three_way": DistillSpec(
        name="three_way",
        temperature=4.0,
        box_weight=1.0,
        cls_weight=1.0,
        kpt_weight=2.0,
        kpt_conf_min=0.30,
        feat_weight=0.0,
        note="box + cls + kpt 三路响应蒸馏，特征蒸馏关闭",
    ),
    "three_way_feat": DistillSpec(
        name="three_way_feat",
        temperature=4.0,
        box_weight=1.0,
        cls_weight=1.0,
        kpt_weight=2.0,
        kpt_conf_min=0.30,
        feat_weight=0.5,
        feat_norm=True,
        note="三路 + 特征蒸馏（与 ultralytics 官方 distill_model= 做的是同一件事）",
    ),
    "kpt_only": DistillSpec(
        name="kpt_only",
        temperature=4.0,
        box_weight=0.0,
        cls_weight=0.0,
        kpt_weight=2.0,
        kpt_conf_min=0.30,
        note="只蒸馏关键点。用来分离\"关键点收益来自哪一路\"",
    ),    "gt_only": DistillSpec(
        name="gt_only",
        temperature=4.0,
        box_weight=0.0,
        cls_weight=0.0,
        kpt_weight=0.0,
        feat_weight=0.0,
        note="**关掉全部蒸馏**，只用 22 张真框训练。这是必须有的下界对照："
             "如果它也检出 0 人，说明问题在数据量/训练配置，不能归谷于蒸馏",
    ),}


EXPERIMENTS: Dict[str, ExperimentSpec] = {
    # ---------------- 下界对照：不用蒸馏 ----------------
    "G0_gt_only": ExperimentSpec(
        name="G0_gt_only",
        student="pose7_relu_random",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="gt_only",
        note="G0：只用 22 张真框训练（不用蒸馏）。用来分离「训练本身的贡献」"
             "与「蒸馏的贡献」——少了它，后面所有对比都无法归因",
    ),
    # ---------------- 主线：G2 / G3（回答"KD 有没有用"）----------------
    "G2_relu_random": ExperimentSpec(
        name="G2_relu_random",
        student="pose7_relu_random",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="three_way",
        note="G2：随机初始化 + 仅 KD（+少量真框）→ 证明蒸馏本身有效",
    ),
    "G3_relu_transfer": ExperimentSpec(
        name="G3_relu_transfer",
        student="pose7_relu_transfer",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="three_way",
        note="G3：迁移初始化 + 仅 KD → 迁移与蒸馏是否互补（预期最好）",
    ),
    "G2s_silu_random": ExperimentSpec(
        name="G2s_silu_random",
        student="pose7_silu_random",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="three_way",
        note="G2'：把 ReLU 换成 SiLU（其余与 G2 完全一致）→ 验证激活是不是真正的障碍",
    ),
    # ---------------- 消融 ----------------
    "G2_relu_random_unlabeled_only": ExperimentSpec(
        name="G2_relu_random_unlabeled_only",
        student="pose7_relu_random",
        teacher="official_pose17",
        dataset="unlabeled_only",
        distill="three_way",
        note="零标注版：连 22 张真框都不用 → 「零标注蒸馏」能不能成立",
    ),
    "G2_feat": ExperimentSpec(
        name="G2_feat",
        student="pose7_relu_random",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="three_way_feat",
        note="在 G2 基础上打开特征蒸馏（单变量对照）",
    ),
    "G2_kpt_only": ExperimentSpec(
        name="G2_kpt_only",
        student="pose7_relu_random",
        teacher="official_pose17",
        dataset="mix_gt_unlabeled",
        distill="kpt_only",
        note="只蒸馏关键点（单变量对照）",
    ),
}


# ===========================================================================
# 查询
# ===========================================================================
def _lookup(registry: Dict, key: str, kind: str) -> object:
    if key not in registry:
        available = "、".join(sorted(registry))
        raise KeyError(f"未知{kind} {key!r}。可用：{available}")
    return registry[key]


def get_teacher(name: str) -> TeacherSpec:
    return _lookup(TEACHERS, name, "teacher")  # type: ignore[return-value]


def get_student(name: str) -> StudentSpec:
    return _lookup(STUDENTS, name, "student")  # type: ignore[return-value]


def get_dataset(name: str) -> DatasetSpec:
    return _lookup(DATASETS, name, "dataset")  # type: ignore[return-value]


def get_distill(name: str) -> DistillSpec:
    return _lookup(DISTILLS, name, "distill")  # type: ignore[return-value]


def get_experiment(name: str) -> ExperimentSpec:
    return _lookup(EXPERIMENTS, name, "experiment")  # type: ignore[return-value]


def list_experiments() -> List[ExperimentSpec]:
    return [EXPERIMENTS[key] for key in sorted(EXPERIMENTS)]


def describe_experiment(spec: ExperimentSpec) -> List[str]:
    """把一条实验展开成人能读的多行说明（--list 用）。"""
    student = get_student(spec.student)
    teacher = get_teacher(spec.teacher)
    dataset = get_dataset(spec.dataset)
    distill = get_distill(spec.distill)
    return [
        f"student : {student.name}（{student.yaml}，relu={student.relu}，"
        f"起点={'迁移:' + student.init_from if student.init_from else '随机初始化'}）",
        f"teacher : {teacher.name}（{teacher.path}，{teacher.kpt_shape[0]} 关键点）",
        f"data    : {dataset.name}（GT 比例 {dataset.gt_ratio}，"
        f"无标注帧 {dataset.frame_range[0]}~{dataset.frame_range[1]}）",
        f"distill : {distill.name}（T={distill.temperature}，"
        f"box={distill.box_weight} cls={distill.cls_weight} kpt={distill.kpt_weight} "
        f"feat={distill.feat_weight}，kpt_conf_min={distill.kpt_conf_min}，"
        f"gt_weight={distill.gt_weight}）",
        f"训练    : imgsz={spec.image_size} epochs={spec.epochs} batch={spec.batch} "
        f"lr0={spec.lr0} seed={spec.seed}",
        f"说明    : {spec.note or '（无）'}",
    ]
