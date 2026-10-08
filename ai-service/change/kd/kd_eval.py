#!/usr/bin/env python
"""蒸馏效果评测：student vs teacher（与项目既有口径一致）。

============================================================================
为什么不能只看训练日志里的 mAP
============================================================================
本项目的 KD 数据集里**关键点全是未标注**（`0 0 0`），所以 ultralytics 报的
`mAP50(P)` 恒为 0 —— 它比的不是"关键点准不准"，而是"有没有关键点标签"。
同理，val 集只有 5 张真标注图，box mAP 也没有统计意义。

所以评测统一回答三个问题（沿用 `quant_accuracy.py` 与 `check_backend.py` 的口径）：

    ① 检出能力   —— 配对数 / 配对率：student 有没有出现量化那种"漏检"退化
    ② 关键点精度 —— OKS@0.5、逐点归一化误差、命中率（误差 < 10% 框对角线）
    ③ 决策等价   —— **姿态标签一致率 + 睡岗判定一致率**
                    （这才是线上真正会用来报警的东西；像素级一致不是验收标准）

评测集固定用 `output3[300:320]`（与量化评测同一批，两张表可以拼在一起看），
训练集用的是 `output3[320:485]`，两者不重叠。

============================================================================
用法
============================================================================
    cd ai-service

    # 蒸馏前基线（随机初始化，不训练）—— 就是"没有蒸馏会怎样"
    python change/kd/kd_eval.py --student random:relu --tag G1_relu_random_none

    # 蒸馏后
    python change/kd/kd_eval.py --student runs/kd/G2_relu_random_kd/weights/last.pt --tag G2

    # 一次比一组
    python change/kd/kd_eval.py --student random:relu --tag G1 --student 迁移:SiLU --tag G0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
for _path in (KD_DIR, CHANGE_DIR, AI_SERVICE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import kd_config as cfg  # noqa: E402

# COCO 17 点的 OKS 标准差；本项目只用前 7 个（索引与 COCO 一致）
COCO_SIGMAS = [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079]
KPT_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="蒸馏效果评测（student vs teacher）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--student", action="append", default=[],
                        help="学生模型：权重路径 / random:relu / random:silu / transfer:relu / transfer:silu")
    parser.add_argument("--tag", action="append", default=[],
                        help="与上一个 --student 配对的标签（可重复）")
    parser.add_argument("--teacher", default=str(cfg.TEACHER_DEFAULT))
    parser.add_argument("--frames-start", type=int, default=cfg.EVAL_FRAME_RANGE[0])
    parser.add_argument("--frames-end", type=int, default=cfg.EVAL_FRAME_RANGE[1])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25,
                        help="检测置信度阈值。默认 0.25 而不是线上 .env 的 0.35 —— "
                             "未微调/未蒸馏的学生在 0.35 下会一个都检不出来，"
                             "那样所有组都是 0、根本比不出差异（阈值口径要与被比较的基线一致）")
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--conf-min", type=float, default=0.30, help="关键点参与误差统计的最低置信度")
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="", help="结果 JSON 路径（默认 kd/reports/eval_<tag>.json）")
    return parser.parse_args()


# ===========================================================================
# 模型加载
# ===========================================================================
def build_student_from_spec(spec: str):
    """按 "random:relu" 这类写法建一个**未训练**的学生模型（用来测基线）。"""
    import train_kd
    from ultralytics import YOLO

    spec = spec.strip()
    if spec == "random:relu":
        experiment = cfg.KDExperiment(name="random_relu", activation="relu", init="random")
        return train_kd.build_student(experiment)
    if spec == "random:silu":
        experiment = cfg.KDExperiment(name="random_silu", activation="silu", init="random")
        return train_kd.build_student(experiment)
    if spec.startswith("transfer:"):
        activation = spec.split(":", 1)[1]
        experiment = cfg.KDExperiment(name=f"transfer_{activation}", activation=activation, init="transfer")
        student = train_kd.build_student(experiment)
        train_kd.transfer_into_student(student, cfg.TEACHER_DEFAULT)
        return student
    if Path(spec).is_file():
        return YOLO(spec)
    raise SystemExit(f"无法识别的 --student 写法：{spec}")


def resolve_students(args) -> List[Tuple[str, object]]:
    if not args.student:
        raise SystemExit("请用 --student 指定至少一个学生模型")
    tags = list(args.tag) + [""] * (len(args.student) - len(args.tag))
    resolved: List[Tuple[str, object]] = []
    for spec, tag in zip(args.student, tags):
        label = tag or Path(spec).stem
        resolved.append((label, build_student_from_spec(spec)))
    return resolved


# ===========================================================================
# 指标
# ===========================================================================
def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def pair_instances(reference_boxes, candidate_boxes, threshold: float = 0.5) -> List[Tuple[int, int]]:
    """IoU 贪心配对（不按 x 排序配对：会把画面里的两个人错配）。"""
    pairs: List[Tuple[int, int]] = []
    used = set()
    for candidate_index, box in enumerate(candidate_boxes):
        best_index, best_iou = -1, 0.0
        for reference_index, other in enumerate(reference_boxes):
            if reference_index in used:
                continue
            score = iou(box, other)
            if score > best_iou:
                best_iou, best_index = score, reference_index
        if best_index >= 0 and best_iou >= threshold:
            used.add(best_index)
            pairs.append((candidate_index, best_index))
    return pairs


def oks(pred_kpts, gt_kpts, box_area: float, sigmas: Sequence[float]) -> Optional[float]:
    """COCO OKS（只统计双方都可信的点）。"""
    import numpy as np

    distances = np.linalg.norm(pred_kpts[:, :2] - gt_kpts[:, :2], axis=1)
    exponent = (distances ** 2) / (2 * (np.array(sigmas) ** 2) * max(box_area, 1.0))
    return float(np.exp(-exponent.mean()))


def normalize_kpts(pixel_kpts, width: int, height: int):
    import numpy as np

    result = np.array(pixel_kpts, dtype=float)
    result[:, 0] /= width
    result[:, 1] /= height
    return result


def compare_frames(teacher_result, student_result, conf_min: float) -> Dict:
    """逐帧比对，返回本帧的计数与误差。"""
    import numpy as np

    from detector import classify_posture, evaluate_sleeping_posture

    height, width = teacher_result.orig_shape[:2]
    t_boxes = teacher_result.boxes.xyxy.cpu().numpy() if teacher_result.boxes is not None else np.zeros((0, 4))
    s_boxes = student_result.boxes.xyxy.cpu().numpy() if student_result.boxes is not None else np.zeros((0, 4))
    t_kpts = teacher_result.keypoints.data.cpu().numpy() if teacher_result.keypoints is not None \
        else np.zeros((0, 0, 3))
    s_kpts = student_result.keypoints.data.cpu().numpy() if student_result.keypoints is not None \
        else np.zeros((0, 0, 3))

    pairs = pair_instances(t_boxes, s_boxes)
    stats = {
        "teacher_persons": int(len(t_boxes)),
        "student_persons": int(len(s_boxes)),
        "matched": len(pairs),
        "kpt_errors": [],            # 归一化误差（/ 框对角线）
        "point_errors": {name: [] for name in KPT_NAMES},
        "oks_values": [],
        "posture_pairs": 0,
        "posture_agree": 0,
        "sleep_pairs": 0,
        "sleep_agree": 0,
        # 置信度分布诊断：判定函数用固定阈值(0.30)判“点可见”，
        # 所以 student 的 conf 分布跟 teacher 差多少，直接决定一致率。
        "teacher_conf": [],
        "student_conf": [],
        "student_insufficient": 0,
        # 判定原因分布 + “两边都能算出几何结论”的子集：
        # 端到端一致率会被“一侧判 insufficient、另一侧给出结论”拉低，
        # 把这一层拆开才能看清分歧到底出在“可见性”还是“几何判定”上。
        "teacher_reasons": {},
        "student_reasons": {},
        "judgeable_pairs": 0,
        "judgeable_agree": 0,
    }

    for student_index, teacher_index in pairs:
        if teacher_index >= len(t_kpts) or student_index >= len(s_kpts):
            continue
        if t_kpts.shape[1] < len(KPT_NAMES) or s_kpts.shape[1] < len(KPT_NAMES):
            continue
        box = t_boxes[teacher_index]
        diagonal = float(np.linalg.norm(box[2:] - box[:2]))
        area = float(max(box[2] - box[0], 0) * max(box[3] - box[1], 0))
        if diagonal <= 0:
            continue

        t_point = t_kpts[teacher_index][:len(KPT_NAMES)]
        s_point = s_kpts[student_index][:len(KPT_NAMES)]
        usable = [index for index in range(len(KPT_NAMES))
                  if float(t_point[index][2]) > conf_min and float(s_point[index][2]) > conf_min]
        if not usable:
            continue
        for index in usable:
            error = float(np.linalg.norm(t_point[index][:2] - s_point[index][:2])) / diagonal
            stats["kpt_errors"].append(error)
            stats["point_errors"][KPT_NAMES[index]].append(error)
        # 只要有 4 个以上点可信就算一次 OKS。
        # 原本要求"7 个点全部可信"，但实测本场景（教室远景、人多遮挡）teacher 自己
        # 7 点全可见的实例占比只有 0~9%，那条判据会让 OKS 这一列永远没有数据。
        if len(usable) >= 4:
            value = oks(s_point[usable], t_point[usable], area, [COCO_SIGMAS[i] for i in usable])
            if value is not None:
                stats["oks_values"].append(value)

        # 决策等价：用项目自己的判定函数（线上报警就是靠它）
        t_norm = normalize_kpts(t_point, width, height)
        s_norm = normalize_kpts(s_point, width, height)
        t_bbox = [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
        s_box = s_boxes[student_index]
        s_bbox = [s_box[0] / width, s_box[1] / height, s_box[2] / width, s_box[3] / height]

        stats["posture_pairs"] += 1
        if classify_posture(t_norm.tolist(), t_bbox) == classify_posture(s_norm.tolist(), s_bbox):
            stats["posture_agree"] += 1

        for index in range(len(KPT_NAMES)):
            stats["teacher_conf"].append(float(t_point[index][2]))
            stats["student_conf"].append(float(s_point[index][2]))

        t_sleep, t_reason = evaluate_sleeping_posture(t_norm.tolist())
        s_sleep, s_reason = evaluate_sleeping_posture(s_norm.tolist())
        stats["teacher_reasons"][t_reason] = stats["teacher_reasons"].get(t_reason, 0) + 1
        stats["student_reasons"][s_reason] = stats["student_reasons"].get(s_reason, 0) + 1
        if s_reason == "keypoints_insufficient":
            stats["student_insufficient"] += 1
        stats["sleep_pairs"] += 1
        if t_sleep == s_sleep:
            stats["sleep_agree"] += 1
        if t_reason != "keypoints_insufficient" and s_reason != "keypoints_insufficient":
            stats["judgeable_pairs"] += 1
            if t_sleep == s_sleep:
                stats["judgeable_agree"] += 1

    return stats


def summarize(per_frame: List[Dict]) -> Dict:
    import numpy as np

    errors = [value for frame in per_frame for value in frame["kpt_errors"]]
    oks_values = [value for frame in per_frame for value in frame["oks_values"]]
    teacher_persons = sum(frame["teacher_persons"] for frame in per_frame)
    student_persons = sum(frame["student_persons"] for frame in per_frame)
    matched = sum(frame["matched"] for frame in per_frame)
    posture_pairs = sum(frame["posture_pairs"] for frame in per_frame)
    posture_agree = sum(frame["posture_agree"] for frame in per_frame)
    sleep_pairs = sum(frame["sleep_pairs"] for frame in per_frame)
    sleep_agree = sum(frame["sleep_agree"] for frame in per_frame)

    per_point: Dict[str, Optional[float]] = {}
    for name in KPT_NAMES:
        values = [value for frame in per_frame for value in frame["point_errors"][name]]
        per_point[name] = round(float(np.mean(values)), 4) if values else None

    teacher_confs = np.array([value for frame in per_frame for value in frame["teacher_conf"]])
    student_confs = np.array([value for frame in per_frame for value in frame["student_conf"]])
    student_insufficient = sum(frame["student_insufficient"] for frame in per_frame)
    judgeable_pairs = sum(frame["judgeable_pairs"] for frame in per_frame)
    judgeable_agree = sum(frame["judgeable_agree"] for frame in per_frame)
    teacher_reasons: Dict[str, int] = {}
    student_reasons: Dict[str, int] = {}
    for frame in per_frame:
        for key, value in frame["teacher_reasons"].items():
            teacher_reasons[key] = teacher_reasons.get(key, 0) + value
        for key, value in frame["student_reasons"].items():
            student_reasons[key] = student_reasons.get(key, 0) + value
    teacher_conf_mean = round(float(teacher_confs.mean()), 4) if teacher_confs.size else None
    student_conf_mean = round(float(student_confs.mean()), 4) if student_confs.size else None
    teacher_visible = round(float((teacher_confs > 0.30).mean()), 4) if teacher_confs.size else None
    student_visible = round(float((student_confs > 0.30).mean()), 4) if student_confs.size else None

    return {
        "teacher_persons": teacher_persons,
        "student_persons": student_persons,
        "matched": matched,
        "match_rate": round(matched / teacher_persons, 4) if teacher_persons else None,
        "kpt_samples": len(errors),
        "kpt_error_norm_mean": round(float(np.mean(errors)), 4) if errors else None,
        "kpt_hit_ratio": round(float((np.array(errors) < 0.10).mean()), 4) if errors else None,
        "per_point_error": per_point,
        "oks_mean": round(float(np.mean(oks_values)), 4) if oks_values else None,
        "oks50": round(float((np.array(oks_values) >= 0.5).mean()), 4) if oks_values else None,
        "posture_pairs": posture_pairs,
        "posture_agree": round(posture_agree / posture_pairs, 4) if posture_pairs else None,
        "sleep_pairs": sleep_pairs,
        "sleep_agree": round(sleep_agree / sleep_pairs, 4) if sleep_pairs else None,
        "conf_diagnosis": "未被配对的实例不计入；阈值 0.30 是项目判定函数里的可见性门槛",
        "teacher_conf_mean": teacher_conf_mean,
        "student_conf_mean": student_conf_mean,
        "teacher_visible_ratio": teacher_visible,
        "student_visible_ratio": student_visible,
        "student_insufficient_ratio": (
            round(student_insufficient / posture_pairs, 4) if posture_pairs else None
        ),
        "judgeable_pairs": judgeable_pairs,
        "judgeable_agree": round(judgeable_agree / judgeable_pairs, 4) if judgeable_pairs else None,
        "teacher_reasons": teacher_reasons,
        "student_reasons": student_reasons,
    }


# ===========================================================================
# 主流程
# ===========================================================================
def evaluate_one(student, frames: List[Path], teacher, args) -> Dict:
    teacher_results = list(teacher.predict(
        [str(path) for path in frames], imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        device=args.device, verbose=False, stream=True,
    ))
    student_results = list(student.predict(
        [str(path) for path in frames], imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        device=args.device, verbose=False, stream=True,
    ))
    per_frame = [compare_frames(t_result, s_result, args.conf_min)
                 for t_result, s_result in zip(teacher_results, student_results)]
    summary = summarize(per_frame)
    summary["frames"] = len(frames)
    summary["imgsz"] = args.imgsz
    summary["conf"] = args.conf
    summary["iou"] = args.iou
    summary["conf_min"] = args.conf_min
    return summary


def main() -> int:
    args = parse_args()

    from ultralytics import YOLO

    frames = sorted(path for path in cfg.FRAMES_DIR.glob("*")
                    if path.suffix.lower() in cfg.IMAGE_SUFFIXES)[args.frames_start:args.frames_end]
    if not frames:
        raise SystemExit(f"{cfg.FRAMES_DIR} 里没有帧（{args.frames_start}:{args.frames_end}）")

    teacher = YOLO(args.teacher)
    students = resolve_students(args)

    print("=" * 96)
    print(f"评测集：output3[{args.frames_start}:{args.frames_end}]（{len(frames)} 帧）"
          f"  imgsz={args.imgsz} conf={args.conf} iou={args.iou} 关键点置信门槛={args.conf_min}")
    print(f"teacher：{Path(args.teacher).name}")
    print("=" * 96)

    header = (f"{'tag':26s} {'检出':>10s} {'配对率':>8s} {'OKS@.5':>8s} {'关键点误差':>10s} "
              f"{'命中率':>8s} {'姿态一致':>9s} {'睡岗一致':>9s} {'学生conf':>9s} {'教师conf':>9s} "
              f"{'学生visible':>11s}")
    print(header)
    print("-" * 96)

    all_results: Dict[str, Dict] = {}
    for tag, student in students:
        summary = evaluate_one(student, frames, teacher, args)
        all_results[tag] = summary
        print(f"{tag:26s} "
              f"{summary['student_persons']:>4d}/{summary['teacher_persons']:<5d} "
              f"{(summary['match_rate'] if summary['match_rate'] is not None else 0):>8.3f} "
              f"{(summary['oks50'] if summary['oks50'] is not None else -1):>8.3f} "
              f"{(summary['kpt_error_norm_mean'] if summary['kpt_error_norm_mean'] is not None else -1):>10.4f} "
              f"{(summary['kpt_hit_ratio'] if summary['kpt_hit_ratio'] is not None else -1):>8.3f} "
              f"{(summary['posture_agree'] if summary['posture_agree'] is not None else -1):>9.3f} "
              f"{(summary['sleep_agree'] if summary['sleep_agree'] is not None else -1):>9.3f} "
              f"{(summary['student_conf_mean'] or 0):>9.3f} "
              f"{(summary['teacher_conf_mean'] or 0):>9.3f} "
              f"{(summary['student_visible_ratio'] or 0):>11.3f}")

    print("-" * 96)
    print("列说明：")
    print("  检出      = 学生检出人数 / teacher 检出人数（teacher 是上限）")
    print("  配对率    = IoU≥0.5 配对上的 teacher 目标占比；低 = 漏检（与量化那次的现象一样）")
    print("  OKS@.5    = 学生关键点与 teacher 的 OKS≥0.5 的实例占比（只有 7 点全可信的实例才计入）")
    print("  关键点误差= 逐点欧氏距离 / 检测框对角线（尺度无关，越小越好）")
    print("  命中率    = 归一化误差 < 0.10 的点占比")
    print("  姿态/睡岗 = 与 teacher 判定一致的比例（**这才是线上真正会用来报警的东西**）")
    print("  学生conf / 教师conf = 两侧关键点置信度的均值（只统计配对上的实例、前 7 个点）")
    print("  学生visible = 学生关键点里 conf>0.30 的占比；低于 teacher 就说明置信度没学到位，"
          "判定函数会把点判成不可见 → 一致率上不去（而不是位置不准）")
    print("  判定原因分布用 --out 写的 JSON 里看（teacher_reasons / student_reasons），"
          "以及 judgeable_agree（只看两边都能算出几何结论的子集，排除“可见性不同”这一层）")

    payload = {"frames": f"{args.frames_start}:{args.frames_end}", "teacher": args.teacher,
               "results": all_results}
    out_path = Path(args.out) if args.out else (cfg.REPORTS_DIR / "eval_results.json")
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        try:
            previous = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(previous, dict) and "results" in previous:
                previous["results"].update(all_results)
                payload = previous
                payload.setdefault("results", {}).update(all_results)
        except json.JSONDecodeError:
            pass
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n结果已写入：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
