"""知识蒸馏损失：`KDPoseLoss`（本项目的核心实现）。

============================================================================
它做什么
============================================================================
在官方 `v8PoseLoss`（框/分类/关键点/DFL 的 GT 损失）之上，追加三路**响应蒸馏**，
让 7 点 student 去模仿 17 点 teacher 在**同一张图、同一个锚点网格**上的输出：

    kd_box : teacher 的 DFL 分布（64 通道 = 4 边 × 16 档）→ KL 散度
    kd_cls : teacher 的 person 分数 → 带权 BCE（软标签，保留"不确定度"）
    kd_kpt : teacher 的关键点分支前 21 通道 → 加权 Smooth-L1 + 置信度 BCE
    kd_feat: teacher/student 的 P3/P4/P5 特征 → 标准化 MSE（默认关）

为什么能直接逐元素对齐（B0 探针实测，不是推测）：
    teacher(raw) = {boxes(1,64,8400), scores(1,1,8400), kpts(1,51,8400), feats[P3,P4,P5]}
    student(raw) = {boxes(1,64,8400), scores(1,1,8400), kpts(1,21,8400), feats[P3,P4,P5]}
    锚点已经跨尺度 flatten（8400 = 80²+40²+20²），且两边张量形状逐段一致 ——
    所以除关键点需要切片外，其余都是"同一位置的同一个量"。

关键点通道为什么可以切片（同样实测过）：
    cv4 的输出通道排列是 (K, x, y, conf)，前 21 个通道就是前 7 个关键点。
    探针里用"正确切片 vs 故意错位（取髋/膝/踝）"做过对照：
    正确切片的 7 个点平均落在检测框内 y=0.075（上半身），错位切片 y=0.509（下半身），
    高置信点数 169 vs 41 —— 语义对得上。

============================================================================
两个必须守住的细节（不守就会静默训坏）
============================================================================
1. **teacher 用 eval 模式**：BN 用 running stats，蒸馏目标才稳定；同时直接调
   `_predict_once` 取 head 原始输出（避开 eval 路径里那次没用的解码）。
2. **低置信关键点必须掩码**：teacher 在这个场景的关键点置信均值只有 0.63、
   26% 的点低于 0.3（B0 探针实测）。那些点的坐标就是噪声，按置信度加权 +
   超过阈值才计算，否则等于把噪声当老师教。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from ultralytics.utils.loss import v8PoseLoss

EPS = 1e-9


class KDPoseLoss(v8PoseLoss):
    """GT 损失（继承父类）+ 三路响应蒸馏。

    用法（由 train_kd.py 在训练开始前注入，见那个文件里的说明）：
        model.criterion = KDPoseLoss(model, teacher_model, hyper)
    """

    def __init__(self, model, teacher, hyper, verbose: bool = True):
        super().__init__(model)
        self.teacher = teacher
        self.hyper = hyper
        self.verbose = verbose
        self._reported = False

        # 蒸馏项的日志名（会作为一列出现在 ultralytics 的训练进度表里）
        self.kd_names = ("kd_box", "kd_cls", "kd_kxy", "kd_kcf")
        if hyper.w_feat > 0:
            self.kd_names = (*self.kd_names, "kd_feat")

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def loss(self, preds: Dict[str, torch.Tensor], batch: Dict[str, Any]):
        """返回 (loss 向量, loss_items 字典)。

        与父类的唯一差别：在最后拼上一维"蒸馏损失"，并把各项写进 loss_items
        （键名会进训练日志，所以每轮都能看到三路蒸馏各自在降还是在涨）。
        """
        gt_loss, gt_items = super().loss(preds, batch)
        gt_loss, gt_items = self._silence_kobj_loss(batch, gt_loss, gt_items)

        images = batch["img"]
        teacher_preds = self._teacher_forward(images)
        parts = self._distill(preds, teacher_preds)

        # kd_kxy / kd_kcf 同属关键点蒸馏，共用 w_kpt
        weights = {"kd_box": self.hyper.w_box, "kd_cls": self.hyper.w_cls,
                   "kd_kxy": self.hyper.w_kpt, "kd_kcf": self.hyper.w_kpt,
                   "kd_feat": self.hyper.w_feat}
        total = torch.zeros((), device=images.device, dtype=gt_loss.dtype)
        for name, value in parts.items():
            weight = weights.get(name, 0.0)
            if weight:
                total = total + value * float(weight)

        if not self._reported and self.verbose:
            self._report(preds, teacher_preds, parts)
            self._reported = True

        # 与父类同口径：GT 项已经乘过 batch_size，蒸馏项也要乘，
        # 否则 batch 大小一变，两项的相对权重就跟着变（这是很难发现的静默偏差）。
        loss = torch.cat([gt_loss, (total * images.shape[0]).view(1)])
        items = {**gt_items, **{name: value.detach() for name, value in parts.items()}}
        return loss, items

    # ------------------------------------------------------------------
    # kobj_loss 的屏蔽（实测踩过、且很隐蔽）
    # ------------------------------------------------------------------
    @staticmethod
    def _keypoints_unlabeled(batch: Dict[str, Any]) -> bool:
        keypoints = batch.get("keypoints")
        if keypoints is None or keypoints.numel() == 0:
            return False
        return bool(float(keypoints[..., 2].abs().sum()) == 0)

    def _silence_kobj_loss(self, batch, gt_loss, gt_items):
        """当 batch 里关键点全未标注（v=0）时，把 kobj_loss 置零。

        父类 `v8PoseLoss` 的 kobj_loss = `bce_pose(pred_kpts[...,2], kpt_mask)`，
        而 `kpt_mask = gt_kpt[...,2] != 0`。我们的数据集里 7 个点全是 `0 0 0`，
        于是 kpt_mask 全为 False —— 这项就变成“把预测的关键点置信度全部拉到 0”。
        它和蒸馏目标（学 teacher 的置信度）方向完全相反，且权重不小，
        实测后果是：学生能检出人，但所有关键点 conf 都 < 0.3，
        关键点误差 / OKS / 睡岗一致率 全部测不出数据（第一版就踩了这个坑）。

        注意先 `.clone()`：父类返回的 `gt_loss` 可能是内部张量的视图，
        直接改会污染父类的状态。
        """
        if not self._keypoints_unlabeled(batch):
            return gt_loss, gt_items
        gt_loss = gt_loss.clone()
        gt_loss[2] = 0  # 顺序是 (box, pose, kobj, cls, dfl)
        gt_items = dict(gt_items)
        if "kobj_loss" in gt_items:
            gt_items["kobj_loss"] = torch.zeros_like(gt_items["kobj_loss"])
        return gt_loss, gt_items

    # ------------------------------------------------------------------
    # teacher 前向
    # ------------------------------------------------------------------
    def _teacher_forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """取 teacher 的 head 原始输出。

        直接调 `_predict_once`（逐层前向到 head），而不是 `teacher(images)`：
        后者在 eval 模式下还会走一遍 `_inference` 把输出解码成 [1,56,8400]，
        对我们完全没用，白花时间。返回的仍是同一个 dict（boxes/scores/kpts/feats）。
        """
        with torch.no_grad():
            predict_once = getattr(self.teacher, "_predict_once", None)
            if predict_once is not None:
                raw = predict_once(images)
            else:  # 兜底：老版本走标准前向 + parse_output
                raw = self.parse_output(self.teacher(images))
        if isinstance(raw, tuple):  # 万一拿到 (y, dict)
            raw = raw[1]
        if not isinstance(raw, dict):
            raise TypeError(f"teacher 输出应是 dict（boxes/scores/kpts/feats），实际是 {type(raw).__name__}")
        return raw

    # ------------------------------------------------------------------
    # 三路蒸馏
    # ------------------------------------------------------------------
    def _distill(self, preds: Dict[str, torch.Tensor],
                 teacher_preds: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        parts: Dict[str, torch.Tensor] = {}
        student_dev = preds["boxes"].device

        if self.hyper.w_box > 0:
            parts["kd_box"] = self._kd_box(preds, teacher_preds)
        if self.hyper.w_cls > 0:
            parts["kd_cls"] = self._kd_cls(preds, teacher_preds)
        if self.hyper.w_kpt > 0:
            kd_xy, kd_conf = self._kd_kpt(preds, teacher_preds)
            parts["kd_kxy"] = kd_xy
            parts["kd_kcf"] = kd_conf
        if self.hyper.w_feat > 0:
            value = self._kd_feat(preds, teacher_preds)
            if value is not None:
                parts["kd_feat"] = value

        # 保证所有项都在同一设备/同一 dtype 上（否则拼 loss 时会报设备不一致）
        return {name: value.to(student_dev).float() for name, value in parts.items()}

    def _score_weight(self, teacher_preds: Dict[str, torch.Tensor]) -> torch.Tensor:
        """用 teacher 的 person 分数当权重（沿用官方蒸馏 loss_sl2 的思路）。

        直觉：teacher 认为"这里有人"的锚点才值得学；背景锚点上 teacher 也只会
        输出接近 0 的东西，把它们的蒸馏项算进来等于让背景噪声稀释前景信号。
        """
        return torch.sigmoid(teacher_preds["scores"].float()).squeeze(1)  # (B, A)

    def _kd_box(self, preds, teacher_preds) -> torch.Tensor:
        """DFL 分布蒸馏（KL，带温度）。

        boxes 是 64 通道 = 4 条边 × 16 个 bin 的**未归一化 logits**，
        所以要先 reshape 成 (B, A, 4, 16) 再在最后一维做 softmax。
        """
        student = preds["boxes"].float()
        teacher = teacher_preds["boxes"].float()
        batch, channels, anchors = student.shape
        reg_max = self.reg_max
        if channels != reg_max * 4 or teacher.shape != student.shape:
            # 形状对不上就跳过（不同结构 teacher 时会发生），并让调用方在日志里看到
            return torch.zeros((), device=student.device)

        student = student.view(batch, 4, reg_max, anchors).permute(0, 3, 1, 2)  # (B, A, 4, 16)
        teacher = teacher.view(batch, 4, reg_max, anchors).permute(0, 3, 1, 2)

        temperature = self.hyper.temperature
        kl = F.kl_div(
            F.log_softmax(student / temperature, dim=-1),
            F.softmax(teacher / temperature, dim=-1),
            reduction="none",
        ).sum(-1)  # (B, A, 4)

        weight = self._score_weight(teacher_preds).unsqueeze(-1)  # (B, A, 1)
        numerator = (kl * weight).sum()
        denominator = weight.sum() * kl.shape[-1] + EPS
        # ×T² 是 Hinton 蒸馏的标准做法：补偿软化后梯度的尺度变化
        return numerator / denominator * (temperature ** 2)

    def _kd_cls(self, preds, teacher_preds) -> torch.Tensor:
        """person 分数蒸馏（软标签 + focal 式加权）。

        用 `binary_cross_entropy_with_logits(student/T, sigmoid(teacher/T))`：
        目标是 teacher 的**软概率**而不是 0/1，这正是"蒸馏"与"伪标签"的区别 ——
        teacher 说 0.7 的锚点，student 学到的是"偏正但不确定"，而不是被硬压成 1。
        """
        student = preds["scores"].float()
        teacher = teacher_preds["scores"].float()
        if student.shape != teacher.shape:
            return torch.zeros((), device=student.device)

        temperature = self.hyper.temperature
        teacher_prob = torch.sigmoid(teacher / temperature)
        per_anchor = F.binary_cross_entropy_with_logits(
            student / temperature, teacher_prob, reduction="none"
        )
        weight = teacher_prob ** float(self.hyper.cls_gamma)
        return (per_anchor * weight).sum() / (weight.sum() + EPS) * (temperature ** 2)

    def _kd_kpt(self, preds, teacher_preds):
        """关键点蒸馏：teacher 的 3K 通道里取前 3K_student 个通道。

        通道排列是 (K, x, y, conf)，所以切片边界就是 3×K_student ——
        与权重迁移里的"按关键点行切片"是同一套语义（B0 探针已验证）。

        返回两项而不是一项，是为了在训练日志里能分辨"是坐标没学会还是置信度没学会"：
            kd_kxy —— 关键点坐标（Smooth-L1，按 teacher 置信度加权）
            kd_kcf —— 关键点置信度（BCE，只在高置信点上计算）
        """
        student = preds["kpts"].float()
        teacher = teacher_preds["kpts"].float()
        student_count, dims = int(self.kpt_shape[0]), int(self.kpt_shape[1])
        need = student_count * dims
        if student.shape[1] < need or teacher.shape[1] < need or dims != 3:
            return torch.zeros((), device=student.device)

        batch, _channels, anchors = student.shape
        student = student.view(batch, student_count, dims, anchors)
        teacher = teacher[:, :need].view(batch, student_count, dims, anchors)

        student_xy, teacher_xy = student[:, :, :2], teacher[:, :, :2]
        student_conf, teacher_conf_logit = student[:, :, 2], teacher[:, :, 2]

        teacher_conf = torch.sigmoid(teacher_conf_logit)
        # 坐标只在“teacher 认为这里有真点”的锚点上有意义，所以这里要掩码 + 置信度加权
        mask = (teacher_conf > float(self.hyper.conf_min)).float()
        weight = teacher_conf * mask
        weight_sum = weight.sum() + EPS

        xy_loss = F.smooth_l1_loss(student_xy, teacher_xy, reduction="none").sum(2)  # (B, K, A)
        kd_xy = (xy_loss * weight).sum() / weight_sum

        # 置信度蒸馏的权重设计（这里调了三轮才对，两个错误方向都踩过）：
        #   ① 只在高置信点(teacher_conf>0.3)上算 → 只教"该高的要高"，
        #      从没教过"背景要压低"，学生的 conf 到处是中等值；
        #   ② 全锚点等权算 → 背景锚点约 8300 个、前景只有几十个，
        #      背景项把学生的 conf 整体压到 0 附近，判定函数(conf>=0.3)直接判全不可见。
        # 正解是**前景/背景平衡加权**：前景（含弱前景，阈值放宽到 0.05）权重 10、
        # 背景权重 0.1 —— 两边总权重同量级，既学会"该高的高"，也学会"该低的低"。
        weak_foreground = (teacher_conf > 0.05).float()
        anchor_weight = 0.1 + 9.9 * weak_foreground
        conf_loss = F.binary_cross_entropy_with_logits(student_conf, teacher_conf, reduction="none")
        kd_conf = (conf_loss * anchor_weight).sum() / (anchor_weight.sum() + EPS)

        return kd_xy, kd_conf

    def _kd_feat(self, preds, teacher_preds) -> Optional[torch.Tensor]:
        """特征蒸馏（默认关）。

        两边通道一致时可以逐元素比（本项目 teacher=student=yolov8n 系，实测通道
        64/128/256 完全一致，不需要投影层）。

        ⚠️ 必须先逐通道标准化：teacher 是 SiLU、student 可能是 ReLU，激活不同会让
        特征的整体尺度/分布错位，直接 MSE 会让这一项主导整个 loss 把 student 拽坏。
        """
        student_feats = preds.get("feats")
        teacher_feats = teacher_preds.get("feats")
        if not student_feats or not teacher_feats:
            return None

        total = torch.zeros((), device=preds["boxes"].device)
        counted = 0
        for student_feat, teacher_feat in zip(student_feats, teacher_feats):
            if student_feat.shape != teacher_feat.shape:
                continue
            student_feat = student_feat.float()
            teacher_feat = teacher_feat.float()
            if self.hyper.feat_norm:
                student_feat = (student_feat - student_feat.mean((2, 3), keepdim=True)) / (
                    student_feat.std((2, 3), keepdim=True) + 1e-6)
                teacher_feat = (teacher_feat - teacher_feat.mean((2, 3), keepdim=True)) / (
                    teacher_feat.std((2, 3), keepdim=True) + 1e-6)
            total = total + F.mse_loss(student_feat, teacher_feat) * 0.5
            counted += 1
        return total / counted if counted else None

    # ------------------------------------------------------------------
    def _report(self, preds, teacher_preds, parts) -> None:
        """第一次调用时打印一次对齐信息，方便确认"蒸馏真的接上了"。"""
        def shape_of(value):
            if isinstance(value, torch.Tensor):
                return tuple(value.shape)
            if isinstance(value, (list, tuple)) and value and isinstance(value[0], torch.Tensor):
                return [tuple(item.shape) for item in value]
            return type(value).__name__

        print("[KDPoseLoss] 蒸馏已接入")
        for key in ("boxes", "scores", "kpts", "feats"):
            if key in preds and key in teacher_preds:
                print(f"    {key:7s} student {shape_of(preds[key])}  ←  teacher {shape_of(teacher_preds[key])}")
        print(f"    超参 {self.hyper.describe()}")
        # 必须 detach 再取标量：这些张量带 grad_fn，直接 float() 会触发
        # "Converting a tensor with requires_grad=True to a scalar" 警告
        print("    首批蒸馏损失：" + ", ".join(
            f"{name}={float(value.detach()):.4f}" for name, value in parts.items()))


def build_teacher(weights: str, device: torch.device):
    """加载并冻结 teacher。

    用 `_predict_once` 取输出，所以 teacher 必须处于 eval 模式：
    BN 用 running stats，蒸馏目标才是一次确定的、不随 batch 波动的函数。
    """
    from ultralytics import YOLO

    teacher = YOLO(str(weights)).model
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher.to(device)
