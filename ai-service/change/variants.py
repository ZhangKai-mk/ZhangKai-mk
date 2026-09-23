"""模型变体注册表 + 结构补丁。

============================================================================
为什么要有这个文件
============================================================================
你要做的是"改结构 → 看推理耗时 / 拉流推流耗时"，而且要反复对比多种改法
（换激活、检测头改 DW、两者叠加……）。如果每次都手写一个训练脚本，
对比表会越堆越乱，也没法保证"除了被改的那一处，其它条件完全一致"。

所以这里把"一个待测结构"抽象成一条注册项：

    Variant(name, yaml, task, patches, init_from, note)

新增一种改法 = 在 VARIANTS 里加一行 + （如果是新的改法类型）写一个 patch 函数。
run_experiment.py 只认这个名字，训练/导出/测速全流程都用同一套代码。

============================================================================
⚠️ 一个关键结论，能省掉你大量标注工作
============================================================================
**测耗时不需要训练。** 同一套结构，随机初始化的权重和训练好的权重
形状完全一样 → 参数量、GFLOPs、ONNX 体积、推理耗时全都一样。
所以对比耗时用 `--epochs 0` 直接构建 + 导出 + 测速即可。

只有"想看到画面上真的框出人"时才需要权重——那时用 `--init-from` 做迁移
（不训练也能检出人），或者用几十张图微调几轮。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

# ===========================================================================
# 变体定义
# ===========================================================================
# 注意 kpt_shape=(0, 3)：这是本项目约定的"显式声明纯检测模型"写法，
#   写进 .env 就是 ONNX_KPT_SHAPE=0。后端见到 K=0 才会接受检测模型
#   （否则会按“通道数必须 = 5+3K”直接拒绝）。
#   这样四种改法都能放在**同一条真实管线上**测推流/推理耗时。
#   代价：K=0 的模型只能检人，睡岗判定不会触发（后端会打印醒目警告）。
DETECT_ONLY_KPT_SHAPE = (0, 3)


@dataclass(frozen=True)
class Variant:
    name: str
    # 结构 yaml：ultralytics 内置名（如 yolov8n.yaml）或本目录下的文件名
    yaml: str
    task: str = "detect"                      # detect | pose
    patches: Tuple[str, ...] = ()             # 见下方 PATCHES
    init_from: str = ""                       # 迁移起点（相对 ai-service/ 或绝对路径）
    kpt_shape: Tuple[int, int] | None = None  # 仅 pose 用
    note: str = ""
    extra: Dict = field(default_factory=dict)


VARIANTS: Dict[str, Variant] = {
    # ---------------- 检测（改结构和测耗时最省事的路线） ----------------
    "base": Variant(
        name="base",
        yaml="yolov8n.yaml",
        kpt_shape=DETECT_ONLY_KPT_SHAPE,
        note="对照基线：官方结构 + 官方 COCO 权重（SiLU）",
        init_from="models/yolov8n.pt",
    ),
    "relu": Variant(
        name="relu",
        yaml="yolov8n.yaml",
        patches=("relu",),
        kpt_shape=DETECT_ONLY_KPT_SHAPE,
        note="只换激活 SiLU→ReLU（参数形状不变，可直接迁移）",
        init_from="models/yolov8n.pt",
    ),
    "dw_head": Variant(
        name="dw_head",
        yaml="yolov8n.yaml",
        patches=("dw_head",),
        kpt_shape=DETECT_ONLY_KPT_SHAPE,
        note="检测头 3×3 卷积改深度可分离（DW+PW），近似转换预训练权重",
        init_from="models/yolov8n.pt",
    ),
    "dw_head_relu": Variant(
        name="dw_head_relu",
        yaml="yolov8n.yaml",
        patches=("dw_head", "relu"),
        kpt_shape=DETECT_ONLY_KPT_SHAPE,
        note="检测头改 DW + 激活换 ReLU（两者叠加）",
        init_from="models/yolov8n.pt",
    ),
    # ---------------- 姿态（睡岗链路用） ----------------
    "pose7": Variant(
        name="pose7",
        yaml="yolov8n-pose7-relu.yaml",
        task="pose",
        kpt_shape=(7, 3),
        patches=("no_relu",),  # 该 yaml 自带 ReLU，见下方说明；这里显式声明保留 SiLU 用于对照
        note="7 关键点 + SiLU（迁移忠实，样本少时推荐）",
        init_from="models/yolov8n-pose.pt",
    ),
    "pose7_relu": Variant(
        name="pose7_relu",
        yaml="yolov8n-pose7-relu.yaml",
        task="pose",
        kpt_shape=(7, 3),
        patches=("relu",),
        note="7 关键点 + ReLU（省约 11% CPU 耗时，但迁移起点会退化）",
        init_from="models/yolov8n-pose.pt",
    ),
    "pose7_dw_head": Variant(
        name="pose7_dw_head",
        yaml="yolov8n-pose7-relu.yaml",
        task="pose",
        kpt_shape=(7, 3),
        patches=("no_relu", "dw_head"),
        note="7 关键点 + 姿态头改 DW（SiLU）",
        init_from="models/yolov8n-pose.pt",
    ),
    "pose7_dw_head_relu": Variant(
        name="pose7_dw_head_relu",
        yaml="yolov8n-pose7-relu.yaml",
        task="pose",
        kpt_shape=(7, 3),
        patches=("dw_head", "relu"),
        note="7 关键点 + 姿态头 DW + ReLU",
        init_from="models/yolov8n-pose.pt",
    ),
}

# patch 名称总表（写在这里便于 `--list-variants` 展示）
PATCHES = {
    "relu": "把全局默认激活换成 ReLU（必须在建模型之前生效）",
    "no_relu": "显式声明保留 yaml 自带激活（用于对照；实际不做任何事）",
    "dw_head": "把检测/姿态头里的 3×3 卷积换成深度可分离卷积（DW+PW）",
}


def get_variant(name: str) -> Variant:
    variant = VARIANTS.get(name)
    if variant is None:
        available = "、".join(sorted(VARIANTS))
        raise KeyError(f"未知变体 {name!r}。可用：{available}")
    return variant


def list_variants() -> List[Variant]:
    return [VARIANTS[key] for key in sorted(VARIANTS)]


# ===========================================================================
# 补丁 1：激活函数（必须在构建模型之前生效）
# ===========================================================================
def prepare_build(patches: Sequence[str], verbose: bool = True) -> None:
    """在建模型之前要生效的补丁。

    ultralytics 的 Conv.__init__ 取的是**类属性** Conv.default_act，
    模型一旦实例化完成，再改这个属性不会影响已经建好的层 ——
    所以换激活必须在建模型之前做。
    """
    if "relu" not in patches:
        return
    import torch.nn as nn

    from ultralytics.nn.modules import Conv

    Conv.default_act = nn.ReLU(inplace=True)
    if verbose:
        print("  [patch] 已把全局默认激活设为 ReLU（必须早于建模型）")


# ===========================================================================
# 补丁 2：检测头改深度可分离卷积
# ===========================================================================
def _convert_head_conv(module, verbose: bool = True):
    """把一个 ultralytics Conv(c, c, 3) 换成 DW(c, g=c) + PW(c→c, 1)。

    只在输入输出通道数相同时做转换，并且用**近似恒等的权重初始化**，
    这样换完结构后模型还能勉强识别（否则一上手全是空框，没法做对照）：

        原卷积:  out[i] = Σ_j W[i,j] ⊛ x[j]
        近似后:  out[i] = (Σ_j W[i,j]) ⊛ x[i]
                = DW(mean_j W[i,j]) ⊛ x[i] × c   ← PW 用单位矩阵乘 c 补偿量级

    两个式子在「各输入通道大致相同」的假设下等价。CNN 的通道之间高度相关，
    所以这个近似通常还能用 —— 但**必须实测确认**（本脚本会打印检出人数），
    不要假设它一定有效。

    严格等价是做不到的：DW+PW 能表达的映射集合比普通 3×3 卷积小。
    """
    import torch
    from torch import nn

    from ultralytics.nn.modules import Conv

    conv = getattr(module, "conv", None)
    if conv is None or not isinstance(conv, nn.Conv2d):
        return None
    c1, c2 = conv.in_channels, conv.out_channels
    if c1 != c2 or conv.kernel_size != (3, 3) or conv.stride != (1, 1):
        return None
    if getattr(conv, "groups", 1) != 1:
        return None

    weight = conv.weight.detach().clone()  # [c, c, 3, 3]
    dw = Conv(c1, c1, 3, 1, g=c1)
    pw = Conv(c1, c2, 1, 1)
    with torch.no_grad():
        dw.conv.weight.copy_(weight.mean(dim=1, keepdim=True))
        pw_weight = torch.zeros_like(pw.conv.weight)
        for i in range(c2):
            pw_weight[i, i, 0, 0] = float(c1)
        pw.conv.weight.copy_(pw_weight)
    return nn.Sequential(dw, pw)


def _resolve_head(module):
    """取出 Detect / Pose 头。

    兼容两种入参：DetectionModel（其 .model 是 nn.Sequential）或直接是那个 Sequential。
    之前只支持前者，结果传错层级时**一声不响什么都没做**（实踩过：
    转换后参数量一点没变，数字看着正常，实际测的是原结构）。
    """
    from torch import nn

    if hasattr(module, "model") and isinstance(getattr(module, "model"), nn.Sequential):
        module = module.model
    if isinstance(module, nn.Sequential) and len(module):
        return module[-1]
    return None


def _apply_dw_head(model, verbose: bool = True) -> dict:
    """把模型头部的 3×3 卷积批量换成 DW+PW。

    只处理"检测/姿态头"（ultralytics 里就是最后一个模块 Detect / Pose），
    不动 backbone —— backbone 改动影响太大，而且换完之后预训练权重几乎没法用。
    """
    from torch import nn

    stats = {"converted": 0, "skipped": 0, "names": [], "skipped_names": []}

    head = _resolve_head(model)
    if head is None:
        raise RuntimeError("DW 补丁没生效：没找到 Detect/Pose 头（入参层级不对？）")

    for branch_name in ("cv2", "cv3", "cv4"):
        branches = getattr(head, branch_name, None)
        if not isinstance(branches, nn.ModuleList):
            continue
        for scale_index, sequential in enumerate(branches):
            if not isinstance(sequential, nn.Sequential):
                continue
            for layer_index, layer in enumerate(list(sequential)):
                replaced = _convert_head_conv(layer)
                name = f"{branch_name}.{scale_index}.{layer_index}"
                if replaced is None:
                    stats["skipped"] += 1
                    stats["skipped_names"].append(name)
                    continue
                sequential[layer_index] = replaced
                stats["converted"] += 1
                stats["names"].append(name)

    # 注意：这里**不能**调 head.__init_weights__()。
    # 它会把整个头部的权重重新随机初始化 —— 对"训练后转 DW"这条路径来说，
    # 等于把刚训好的东西全擦掉（实踩过，症状是转换后检出归零）。
    # 只替换了部分层，未动的层保留原参数，新层由 _convert_head_conv 近似初始化。
    if stats["converted"] == 0:
        raise RuntimeError(
            "DW 补丁一层都没换成功：头部里没有可转换的 3×3 卷积（要求输入输出通道相同）。"
        )
    return stats


def apply_patches(model, patches: Sequence[str], verbose: bool = True) -> dict:
    """建模型之后要生效的结构补丁。返回统计信息（用于写入实验记录）。"""
    report: dict = {}
    if "dw_head" in patches:
        stats = _apply_dw_head(model)
        report["dw_head"] = stats
        if verbose:
            print(
                f"  [patch] 检测头 DW 转换：成功 {stats['converted']} 层，"
                f"跳过 {stats['skipped']} 层（通道数不等的层无法等价近似）"
            )
            if stats["names"]:
                print(f"          已转换：{'，'.join(stats['names'])}")
    return report


def describe_patches(patches: Sequence[str]) -> List[str]:
    return [f"{name}: {PATCHES.get(name, '未登记的补丁')}" for name in patches]
