"""知识蒸馏实验台 —— 核心：关键点姿态蒸馏损失。

============================================================================
这个文件是本方案的技术核心，其余文件都只是脚手架
============================================================================
目标是让一个 **7 关键点** 的 student 学会 **17 关键点** teacher 的知识。
难点只有一个：**teacher 与 student 的输出形状不一样，而且语义上要对齐到"同一个点"**。

B0 探针已经把这件事量清楚了（run `kd/probe.py` 可复现）：

    teacher head(raw)  = {boxes(1,64,8400), scores(1,1,8400), kpts(1,51,8400), feats[P3,P4,P5]}
    student head(raw)  = {boxes(1,64,8400), scores(1,1,8400), kpts(1,21,8400), feats[P3,P4,P5]}
                          ↑ 完全相同          ↑ 完全相同       ↑ 只有这一段不同(51 vs 21)

    而且锚点已经跨尺度 flatten 好（8400 = 80² + 40² + 20²），
    所以蒸馏不需要处理"多尺度拼接顺序"，是**整张量逐元素对齐**。

    关键点段的对应关系：student 第 i 个关键点 = teacher 第 i 个关键点（i < 7），
    也就是取 teacher 的通道 0:21。这条不是推测 —— 探针做过双变体对照：
    正确切片时 7 个点落在检测框内 y≈0.07（上半身：鼻/眼/耳/肩），
    故意取错 21 行（髋/膝/踝）时 y≈0.51（下半身）。

============================================================================
三项蒸馏损失怎么设计（以及为什么这样设计）
============================================================================
① box（DFL 分布）—— KL 散度
   teacher 的 boxes 不是 4 个坐标，而是 4 个方向 × 16 个 bin 的**距离分布**。
   所以先 reshape 成 (B,4,16,A)、在 16 个 bin 上做 softmax，再算 KL。
   ⚠️ 不能在 64 个通道上整体 softmax：那会把 4 个方向的分布混在一起。

② cls（person 分数）—— 带温度的 BCE
   ├ 用 sigmoid(teacher/T) 作为软目标，学生同样的 logits/T 去逼近，最后乘 T²。
   └ 为什么需要温度：teacher 的分数很尖，不软化的话"teacher 说这里几乎没人"的
     那些位置梯度接近 0，学生学不到"哪里不该有峰值"。

③ kpt（关键点）—— 置信度加权的 MSE + conf 的 BCE
   ├ x,y 用 MSE：teacher 的 x,y 是**未解码的偏移量**，直接对齐是最稳的；
   ├ 权重用 teacher 的关键点置信度，低于 kpt_conf_min 的点**直接排除**；
   │  ← 这条是必须的：B0 实测 teacher 在该场景有 26% 的关键点置信度 <0.3，
   │    不加权就是拿噪声当老师。
   └ conf 用 BCE 学软目标，让 student 也学会"这个点看不看得见"。

④ feat（可选，默认关）—— neck P3/P4/P5 的 MSE
   通道数与 student 完全一致（64/128/256），所以**不需要投影层**。
   ⚠️ 但 teacher 是 SiLU、student 是 ReLU，特征分布本就不同，
   所以默认会先逐通道标准化再算 MSE（feat_norm），否则这一项会主导整个损失。
   ⚠️ 另外：ultralytics 官方的 `distill_model=` 做的就是这件事，
   两者不是"两个独立增益"，别重复计入。

============================================================================
GT 那一支怎么算（关键设计）
============================================================================
项目现状：22 张图有框、但**关键点一个都没标**。所以：
  · GT 只贡献 box / cls 两路（关键点那一支的 GT 损失恒为 0，日志里能看到）；
  · 无标注帧那一批**完全跳过 GT 损失**（否则会被当成背景负样本，
    把 teacher 明明检出的人往 0 压 —— 这是本项目最容易踩的隐形坑）。

判断依据是 batch 里图片文件名前缀（`gt_` / `ul_`，见 kd_dataset 的说明），
由 HomogeneousBatchSampler 保证整批同质。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from kd_config import DistillSpec


def _tanh_softmax(values, temperature: float):
    """在最后一维做带温度的 softmax（KL 用）。"""
    import torch

    return torch.softmax(values / temperature, dim=-1)


# ⚠️ loss_items 的**键集合必须恒定**：ultralytics 的 trainer 用
# `self.tloss[k] = (self.tloss[k] * i + v) / (i + 1)` 累加，一旦某个 batch
# 少了/多了键，就会 KeyError（实测：无标注批没算 GT 项 → 第二个 GT 批直接崩）。
# 而 validator 更苛刻：它直接 `self.loss[k] += v`，键名必须是**官方原名**
# （box_loss / pose_loss / …）—— 所以 GT 项不能加自定义前缀，否则验证就会
# `KeyError: 'box_loss'`。KD 项用 `kd_` 前缀区分。
_GT_LOSS_KEYS = ("box_loss", "pose_loss", "kobj_loss", "cls_loss", "dfl_loss")
_KD_LOSS_KEYS = ("kd_box_loss", "kd_cls_loss", "kd_kpt_xy_loss",
                 "kd_kpt_conf_loss", "kd_feat_loss", "kd_loss")


class KDPoseLoss:
    """姿态蒸馏损失：官方 v8PoseLoss（GT 项） + 三路蒸馏项。

    为什么用"组合"而不是"重写"：
        GT 项（含 DFL、TaskAlignedAssigner 正样本匹配、关键点 OKS 加权）
        是 ultralytics 里最不好复刻的部分，一旦自己实现，训练口径就和官方
        不可比了（本项目所有结论都建立在"同口径可横比"上）。
        所以这里只**包一层**：把 GT 项原样转发给官方损失，再补上蒸馏项。

    接口要求（来自 ultralytics 8.4.147 的实测，不是文档）：
        · 可调用：criterion(preds, batch) -> (loss, loss_items: dict)
        · loss 支持 .backward()；loss_items 的键会进训练日志
        · 可选实现 update() 属性 —— trainer 每轮会 hasattr 检查后调用
    """

    def __init__(self, student_model, teacher_model, spec: DistillSpec) -> None:
        import torch

        self.spec = spec
        self.student_kpt_channels = self._kpt_channels(student_model)
        self.student_kpt_count = self.student_kpt_channels // 3
        self.gt_loss = student_model.init_criterion()   # v8PoseLoss

        self.teacher = teacher_model
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

        # 关键点分支在 raw 输出里的通道索引：每个点占 3 个通道 (x, y, conf)
        self.kpt_rows = list(range(self.student_kpt_channels))

        # trainer 会检查并调用 criterion.update()（官方损失里是"更新标签缓存"之类）
        self.updates = 0
        self._last_teacher_feats: Optional[List[Any]] = None

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _kpt_channels(model) -> int:
        """从 Pose 头的关键点分支读出 3K（不依赖 kpt_shape 属性是否存在）。"""
        for module in reversed(list(model.modules())):
            cv4 = getattr(module, "cv4", None)
            if cv4 is None or not len(cv4):
                continue
            head = cv4[0][-1] if hasattr(cv4[0], "__getitem__") else None
            channels = getattr(head, "out_channels", None)
            if channels:
                return int(channels)
        raise RuntimeError("找不到关键点分支（cv4）—— 这个 student 不是姿态模型？")

    @staticmethod
    def _raw_head_dict(output):
        """把 head 的输出统一成 dict。

        training 模式返回 dict；eval 模式返回 (decoded, dict) 或 (decoded, list)；
        导出后返回单张量。蒸馏只在 raw dict 上有意义（解码后的张量没有 DFL 分布）。
        """
        if isinstance(output, dict):
            return output
        if isinstance(output, (tuple, list)):
            for item in output:
                if isinstance(item, dict):
                    return item
        raise RuntimeError(
            f"拿不到 head 的 raw dict（实际是 {type(output).__name__}）——"
            "teacher 必须用 eval 模式前向（此时 dict 在元组的第二个位置）"
        )

    @staticmethod
    def _has_gt(batch) -> bool:
        """这一批是不是「有真标签」的批（由文件名前缀判断，见 kd_dataset）。

        判据放在这里而不是 sampler 里，是因为 batch 里只有文件名能带回这个信息
        （ultralytics 的 collate_fn 只搬运已知的键，自定义字段会被丢掉）。

        混着出现时**直接报错**而不是猜：HomogeneousBatchSampler 本该保证同质，
        一旦混了说明采样器或数据集结构出了问题，静默处理会把实验结论带偏。
        """
        from pathlib import Path

        from kd_dataset import GT_PREFIX, UL_PREFIX

        files = batch.get("im_file")
        if files is None:
            return True     # 拿不到文件名时按「有 GT」处理：宁可多算 GT，不静默漏算
        if isinstance(files, str):
            files = [files]
        names = [Path(str(item)).name for item in files]
        n_gt = sum(1 for name in names if name.startswith(GT_PREFIX))
        n_ul = sum(1 for name in names if name.startswith(UL_PREFIX))
        if n_gt and n_ul:
            raise RuntimeError(
                f"同一个 batch 里同时出现了 GT 图与无标注帧（{n_gt} vs {n_ul}）："
                f"示例 {names[:3]}。HomogeneousBatchSampler 没有生效 ——"
                "必须修好再跑，否则无标注帧会被当成背景负样本、把蒸馏的反向拉平"
            )
        if n_gt == 0 and n_ul == 0:
            # 既没有 gt_ 也没有 ul_ 前缀：这是**验证集**（原数据集的 val，文件名无前缀）。
            # 它全部是带真标签的图，必须按"有 GT"处理，否则验证时关键点/框损失会全 0。
            return True
        return n_gt > 0

    # ------------------------------------------------------------------
    # 蒸馏项
    # ------------------------------------------------------------------
    def _box_kd(self, teacher: Dict[str, Any], student: Dict[str, Any]):
        """DFL 距离分布上的 KL 散度（按 16 个 bin 归一化，不能整体 softmax）。"""
        import torch
        import torch.nn.functional as F

        t_box = teacher.get("boxes")
        s_box = student.get("boxes")
        if t_box is None or s_box is None or t_box.shape != s_box.shape:
            return None
        batch, channels, anchors = s_box.shape
        reg_max = getattr(self.gt_loss, "reg_max", None) or (channels // 4)
        if channels != reg_max * 4:
            return None
        temperature = max(self.spec.temperature, 1e-6)
        t = t_box.view(batch, 4, reg_max, anchors)
        s = s_box.view(batch, 4, reg_max, anchors)
        # ⚠️ 归一化必须除以「每个样本的方向×bin 数（4*reg_max）」而不能用 batchmean：
        # batchmean 只除以 batch，元素总数是 batch*4*reg_max*anchors（640 输入下
        # anchors=8400），实测会得到 3.8e4 这种量级，直接把其它损失项压没。
        loss = F.kl_div(
            F.log_softmax(s / temperature, dim=2),
            F.softmax(t / temperature, dim=2),
            reduction="sum",
        ) / (batch * 4 * anchors)
        return loss * (temperature ** 2)

    def _cls_kd(self, teacher: Dict[str, Any], student: Dict[str, Any]):
        """person 分数的软目标 BCE（带温度）。"""
        import torch.nn.functional as F

        t_cls = teacher.get("scores")
        s_cls = student.get("scores")
        if t_cls is None or s_cls is None or t_cls.shape != s_cls.shape:
            return None
        temperature = max(self.spec.temperature, 1e-6)
        target = (t_cls / temperature).sigmoid()
        loss = F.binary_cross_entropy_with_logits(s_cls / temperature, target)
        return loss * (temperature ** 2)

    def _kpt_kd(self, teacher: Dict[str, Any], student: Dict[str, Any]):
        """关键点：student 通道 0:3K ← teacher 通道 0:3K（即前 K 个点）。

        x,y 用**置信度加权**的 MSE（低置信点直接排除，B0 实测 26% 的点 <0.3），
        conf 用 BCE 学软目标。
        """
        import torch
        import torch.nn.functional as F

        t_kpt = teacher.get("kpts")
        s_kpt = student.get("kpts")
        if t_kpt is None or s_kpt is None:
            return None
        channels = self.student_kpt_channels
        if t_kpt.shape[1] < channels or s_kpt.shape[1] < channels:
            return None

        t = t_kpt[:, :channels]     # 前 K 个关键点（通道顺序是 (x, y, conf) 交替）
        s = s_kpt[:, :channels]

        t_conf_logits = t[:, 2::3]
        s_conf_logits = s[:, 2::3]
        teacher_conf = t_conf_logits.sigmoid().detach()

        weight = teacher_conf.clamp(min=0.0)
        weight = torch.where(weight >= self.spec.kpt_conf_min, weight,
                             torch.zeros_like(weight))
        weight = weight.unsqueeze(2).expand(-1, -1, 2, -1).reshape(t.shape[0], channels // 3 * 2, -1)

        t_xy = t[:, [index for index in range(channels) if index % 3 != 2]]
        s_xy = s[:, [index for index in range(channels) if index % 3 != 2]]
        denominator = weight.sum().clamp(min=1e-6)
        xy_loss = ((s_xy - t_xy.detach()) ** 2 * weight).sum() / denominator

        conf_target = teacher_conf
        conf_loss = F.binary_cross_entropy_with_logits(s_conf_logits, conf_target.detach())
        return xy_loss, conf_loss

    @staticmethod
    def _feat_kd(teacher: Dict[str, Any], student: Dict[str, Any], *, normalize: bool):
        """neck P3/P4/P5 特征 MSE（通道一致，无需投影层）。"""
        import torch
        import torch.nn.functional as F

        t_feats = teacher.get("feats")
        s_feats = student.get("feats")
        if not t_feats or not s_feats or len(t_feats) != len(s_feats):
            return None
        total = None
        for t_feat, s_feat in zip(t_feats, s_feats):
            if t_feat.shape != s_feat.shape:
                continue
            if normalize:
                # teacher(SiLU) 与 student(ReLU) 的特征分布不同，不归一化会让这一项主导损失
                t_norm = (t_feat - t_feat.mean(dim=(2, 3), keepdim=True)) / (
                    t_feat.std(dim=(2, 3), keepdim=True) + 1e-6)
                s_norm = (s_feat - s_feat.mean(dim=(2, 3), keepdim=True)) / (
                    s_feat.std(dim=(2, 3), keepdim=True) + 1e-6)
            else:
                t_norm, s_norm = t_feat, s_feat
            term = F.mse_loss(s_norm, t_norm.detach())
            total = term if total is None else total + term
        return total

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def __call__(self, preds, batch) -> Tuple[Any, Dict[str, Any]]:
        import torch

        if isinstance(preds, (tuple, list)) and not isinstance(preds, dict):
            # trainer 在部分路径下会传 (decoded, raw)；统一取 raw dict
            preds = self._raw_head_dict(preds)

        has_gt = self._has_gt(batch)
        device = batch["img"].device
        zero = torch.zeros(1, device=device)

        # 先把所有可能的键填 0，再把真实值覆盖进去 —— 保证键集合恒定（见 _GT_LOSS_KEYS 注释）
        items: Dict[str, Any] = {key: zero.detach() for key in _GT_LOSS_KEYS}
        items.update({key: zero.detach() for key in _KD_LOSS_KEYS})
        items["has_gt"] = torch.tensor(float(has_gt), device=device)

        # ---- GT 项：只有「有真标签的批」才算 ----
        if has_gt:
            gt_loss, gt_items = self.gt_loss(preds, batch)
            gt_loss = gt_loss.sum() if isinstance(gt_loss, torch.Tensor) and gt_loss.dim() else gt_loss
            if gt_items:
                unknown = set(gt_items) - set(_GT_LOSS_KEYS)
                if unknown:
                    # 不静默：键名对不上会让日志里少项，看起来像「没算」
                    print(f"[KD] ⚠️ 官方损失多出了未知项 {sorted(unknown)}；"
                          f"如果你升级了 ultralytics，请同步 _GT_LOSS_KEYS")
                items.update(gt_items)
        else:
            gt_loss = zero

        # ---- teacher 前向（同一张增强后的图，锚点天然对齐）----
        # 全部蒸馏权重都为 0 时（例如 gt_only 对照）不必前向 teacher：
        # 白花 30% 的时间，而且会让「纯 GT 训练」这个对照组失去"完全等同官方训练"的意义
        kd_enabled = any(value > 0 for value in (
            self.spec.box_weight, self.spec.cls_weight,
            self.spec.kpt_weight, self.spec.feat_weight,
        ))
        teacher_out = None
        if kd_enabled:
            with torch.no_grad():
                teacher_out = self._raw_head_dict(self.teacher(batch["img"]))
        student_out = preds

        kd_total = torch.zeros(1, device=device)
        pieces: Dict[str, Any] = {}

        if teacher_out is not None and self.spec.box_weight > 0:
            value = self._box_kd(teacher_out, student_out)
            if value is not None:
                pieces["kd_box_loss"] = value
                kd_total = kd_total + value * self.spec.box_weight
        if teacher_out is not None and self.spec.cls_weight > 0:
            value = self._cls_kd(teacher_out, student_out)
            if value is not None:
                pieces["kd_cls_loss"] = value
                kd_total = kd_total + value * self.spec.cls_weight
        if teacher_out is not None and self.spec.kpt_weight > 0:
            value = self._kpt_kd(teacher_out, student_out)
            if value is not None and isinstance(value, tuple):
                xy_loss, conf_loss = value
                pieces["kd_kpt_xy_loss"] = xy_loss
                pieces["kd_kpt_conf_loss"] = conf_loss
                kd_total = kd_total + (xy_loss + conf_loss) * self.spec.kpt_weight
        if teacher_out is not None and self.spec.feat_weight > 0:
            value = self._feat_kd(teacher_out, student_out, normalize=self.spec.feat_norm)
            if value is not None:
                pieces["kd_feat_loss"] = value
                kd_total = kd_total + value * self.spec.feat_weight

        items.update({key: value.detach() for key, value in pieces.items()})
        items["kd_loss"] = kd_total.detach()

        # ⚠️ 量级对齐：官方 v8PoseLoss 返回的是 `loss * batch_size`（见 ultralytics
        # nn/tasks.py 的 v8DetectionLoss），所以这里也乘同一个系数，
        # 否则蒸馏项会被 GT 项压到看不见（实测很容易漏掉这一点）。
        # 官方的 DistillationModel 也是这么做的。
        batch_size = int(batch["img"].shape[0])
        total = gt_loss * self.spec.gt_weight + kd_total * batch_size

        if not total.requires_grad:
            # 这一批既没有 GT 也没有蒸馏项（典型场景："纯 GT"对照遇到无标注批）。
            # 直接返回常数会让 trainer 的 `.backward()` 抛
            #   RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
            # 接一个系数为 0 的学生输出项即可保持计算图连通，而且不产生任何梯度。
            anchor = None
            for value in student_out.values():
                anchor = value[0] if isinstance(value, (list, tuple)) else value
                if hasattr(anchor, "sum"):
                    break
            if anchor is not None:
                total = total + 0.0 * anchor.sum()
        return total, items

    # trainer 每轮会调用（官方损失里用于更新标签缓存），这里只是计数
    def update(self) -> None:
        self.updates += 1
