#!/usr/bin/env python
"""知识蒸馏实验台 —— 评测：student 到底学没学到 teacher。

============================================================================
评什么、为什么这样评
============================================================================
蒸馏的目标是"让 student 逼近 teacher"，所以**参照物是 teacher，不是 GT**：
本项目的姿态数据集里一个关键点都没标（168 个框、0 个已标点），
拿 GT 算 mAP 永远是 0，看不出任何东西。

四条指标（口径全部复用 quant_accuracy.py，与量化实验台保持一致）：

  ① 检出人数 / 配对率   —— student 有没有学会"哪里有人"（呼吸级指标）
  ② OKS@0.5            —— 关键点的标准精度指标（COCO 口径，只用前 7 个点）
  ③ 关键点归一化误差    —— 尺度无关的漂移量（误差 / 框对角线）
  ④ 决策等价           —— **最重要的一个**：同一帧上"睡/不睡"的判定是否一致。
                          项目真正会用来报警的就是这个结论，不是像素级精度。

⚠️ 两条必须守住的纪律：
  1. **冻结帧**：只在静态图片上比。在实时流上比两个模型测的是"画面在变"，
     不是模型差异。
  2. **IoU 配对**：按坐标排序配对会把画面里的两个人错配，误差全是噪声。
  3. 评测帧用 output3 的 300~319（与量化评测同批）：前 100 帧是量化校准集，
     训练时已避开；这样两张表还能横向拼在一起。

用法：
    cd ai-service/change
    python kd/kd_eval.py --list                       # 看能评哪些已有权重
    python kd/kd_eval.py --student runs/.../best.pt   # 评一个（默认对着 teacher 评）
    python kd/kd_eval.py --student a.pt --student b.pt --label G3 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

KD_DIR = Path(__file__).resolve().parent
CHANGE_DIR = KD_DIR.parent
AI_SERVICE_DIR = CHANGE_DIR.parent
for _path in (KD_DIR, CHANGE_DIR, AI_SERVICE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import kd_config  # noqa: E402

# 评测口径（与 run_quant_experiment.py 保持一致，便于横向比较）
DEFAULT_IMGSZ = 640
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.70


# ===========================================================================
# 评测
# ===========================================================================
def evaluate(student_path: Path, reference_path: Path, frames: Sequence[Path], *,
             imgsz: int = DEFAULT_IMGSZ, conf: float = DEFAULT_CONF, iou: float = DEFAULT_IOU,
             device: str = "", kpt_count: int = 7, verbose: bool = True) -> Dict[str, Any]:
    """在冻结帧上把 student 与参照模型（teacher）逐帧比对。

    复用 `quant_accuracy` 的执行器与指标实现 —— 不是为了省代码，而是为了
    **口径一致**：同一个 letterbox、同一个解码、同一套配对规则，
    否则"蒸馏带来多少提升"这种结论会因为口径不同而站不住。
    """
    import numpy as np

    import quant_accuracy as qa

    teacher = qa.TorchRunner(reference_path, imgsz=imgsz, conf=conf, iou=iou, device=device)
    student = qa.TorchRunner(student_path, imgsz=imgsz, conf=conf, iou=iou, device=device)

    totals = {
        "frames": 0,
        "reference_dets": 0,
        "student_dets": 0,
        "matched": 0,
        "oks_values": [],
        "kpt_errors": [],
        "posture_pairs": 0,
        "posture_agree": 0,
        "sleep_pairs": 0,
        "sleep_agree": 0,
    }
    per_frame: List[Dict[str, Any]] = []

    for frame_path in frames:
        import cv2

        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        reference = teacher.detect(frame)
        candidate = student.detect(frame)
        pairs = qa.match_detections(reference, candidate, iou_threshold=0.5)

        totals["frames"] += 1
        totals["reference_dets"] += len(reference)
        totals["student_dets"] += len(candidate)
        totals["matched"] += len(pairs)

        for reference_index, candidate_index, _score in pairs:
            ref, cand = reference[reference_index], candidate[candidate_index]
            ref_px, cand_px = ref.pixel_kpts(width, height), cand.pixel_kpts(width, height)
            ref_box = ref.pixel_bbox(width, height)
            if ref_px.size and cand_px.size:
                # quant_accuracy.oks / keypoint_error 内部按 len() 取 min，
                # 所以 teacher(17 点) 与 student(7 点) 比会自动只用前 7 个点 —— 正合语义
                value = qa.oks(ref_px, cand_px, ref_box)
                if value is not None:
                    totals["oks_values"].append(value)
                error = qa.keypoint_error(ref_px, cand_px, ref_box)
                if error is not None:
                    totals["kpt_errors"].append(error)

            if ref.posture and cand.posture:
                totals["posture_pairs"] += 1
                if ref.posture == cand.posture:
                    totals["posture_agree"] += 1

            ref_sleep, cand_sleep = qa._sleeping_flag(ref), qa._sleeping_flag(cand)
            if ref_sleep is not None and cand_sleep is not None:
                totals["sleep_pairs"] += 1
                if ref_sleep == cand_sleep:
                    totals["sleep_agree"] += 1

        per_frame.append({
            "frame": frame_path.name,
            "reference": len(reference),
            "student": len(candidate),
            "matched": len(pairs),
        })

    oks_values = np.array(totals["oks_values"]) if totals["oks_values"] else np.zeros(0)
    kpt_errors = np.array(totals["kpt_errors"]) if totals["kpt_errors"] else np.zeros(0)

    result: Dict[str, Any] = {
        "student": str(student_path),
        "reference": str(reference_path),
        "frames": totals["frames"],
        "reference_dets": totals["reference_dets"],
        "student_dets": totals["student_dets"],
        "matched": totals["matched"],
        "match_rate": round(totals["matched"] / totals["reference_dets"], 4)
        if totals["reference_dets"] else None,
        "count_ratio": round(totals["student_dets"] / totals["reference_dets"], 4)
        if totals["reference_dets"] else None,
        "oks_mean": round(float(oks_values.mean()), 4) if oks_values.size else None,
        "oks50": round(float((oks_values >= 0.5).mean()), 4) if oks_values.size else None,
        "kpt_l2_norm": round(float(kpt_errors.mean()), 4) if kpt_errors.size else None,
        "posture_pairs": totals["posture_pairs"],
        "posture_agree": round(totals["posture_agree"] / totals["posture_pairs"], 4)
        if totals["posture_pairs"] else None,
        "sleep_pairs": totals["sleep_pairs"],
        "sleep_agree": round(totals["sleep_agree"] / totals["sleep_pairs"], 4)
        if totals["sleep_pairs"] else None,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "kpt_count": kpt_count,
        "per_frame": per_frame,
    }
    if verbose:
        print_summary(result)
    return result


def print_summary(result: Dict[str, Any]) -> None:
    print("-" * 68)
    print(f"student   : {Path(result['student']).name}")
    print(f"参照      : {Path(result['reference']).name}")
    print(f"帧数      : {result['frames']}")
    print(f"检出      : 参照 {result['reference_dets']} / student {result['student_dets']}"
          f"（配对 {result['matched']}，配对率 {result['match_rate']}）")
    print(f"OKS       : 均值 {result['oks_mean']}，OKS@0.5 {result['oks50']}")
    print(f"关键点误差: {result['kpt_l2_norm']}（归一化到框对角线）")
    print(f"姿态一致  : {result['posture_agree']}（{result['posture_pairs']} 对）")
    print(f"睡岗一致  : {result['sleep_agree']}（{result['sleep_pairs']} 对）"
          f" ← 项目真正关心的结论")
    print("-" * 68)


# ===========================================================================
# 候选权重扫描（--list）
# ===========================================================================
def discover_students() -> List[Path]:
    """列出可以评测的 student 权重：kd 训练产物 + 项目里已有的 pose 权重。"""
    found: List[Path] = []
    for run in sorted(kd_config.RUNS_DIR.glob("*/weights/best.pt")):
        found.append(run)
    for name in ("pose7_relu_exp01.onnx", "pose7_relu_exp01.pt", "yolov8n-pose.pt"):
        candidate = kd_config.AI_SERVICE_DIR / "models" / name
        if candidate.is_file():
            found.append(candidate)
    models_dir = kd_config.AI_SERVICE_DIR / "models"
    found.extend(sorted(models_dir.glob("pose7_kd*.onnx")))
    return found


# ===========================================================================
# 命令行
# ===========================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="知识蒸馏评测（student vs teacher，冻结帧）",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--student", action="append", default=[],
                        help="待评 student 权重（可重复；支持 .pt 与 .onnx）")
    parser.add_argument("--teacher", default="", help="参照模型（默认取注册表里的 official_pose17）")
    parser.add_argument("--list", action="store_true", help="列出可评测的权重")
    parser.add_argument("--label", default="", help="结果标签（默认用权重文件名）")
    parser.add_argument("--json", default="", help="把结果写到该 JSON 文件")
    parser.add_argument("--frames", default="", help="评测帧区间 start:end（默认 300:320）")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--device", default="")
    parser.add_argument("--kpt-count", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list or not args.student:
        print("可评测的 student 权重：")
        for path in discover_students():
            print(f"  {path}")
        print(f"\n参照模型（默认）：{kd_config.get_teacher('official_pose17').resolve()}")
        print("提示：训练产物在 ai-service/runs/kd/<实验名>/weights/best.pt")
        return 0

    teacher_path = Path(args.teacher) if args.teacher else kd_config.get_teacher("official_pose17").resolve()
    start, end = (tuple(int(part) for part in args.frames.split(":")) if args.frames
                  else kd_config.EVAL_FRAME_RANGE)
    frames = sorted(kd_config.PROJECT_ROOT.joinpath("output3").glob("*.jpg"))[start:end]
    if not frames:
        print(f"⚠️ output3 里没有帧（{start}:{end}）")
        return 1
    print(f"评测集：output3 第 {start}~{end - 1} 帧（{len(frames)} 张，"
          f"与量化评测同批；校准集 0~99 已避开）")

    results = []
    for student in args.student:
        path = Path(student)
        if not path.is_absolute():
            for base in (kd_config.PROJECT_ROOT, kd_config.AI_SERVICE_DIR, CHANGE_DIR):
                if (base / student).exists():
                    path = base / student
                    break
        if not path.is_file():
            print(f"⚠️ 跳过不存在的权重：{student}")
            continue
        label = args.label or path.parent.parent.name or path.stem
        print(f"\n=== 评测 [{label}] ===")
        try:
            result = evaluate(path, teacher_path, frames, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, device=args.device, kpt_count=args.kpt_count)
        except Exception as error:
            print(f"❌ 评测失败：{type(error).__name__}: {error}")
            continue
        result["label"] = label
        results.append(result)

    if args.json and results:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入：{target}")

    if len(results) > 1:
        print("\n" + "=" * 78)
        print(f"{'标签':24s}{'配对率':>8s}{'OKS@0.5':>9s}{'关键点误差':>11s}{'姿态一致':>9s}{'睡岗一致':>9s}")
        print("-" * 78)
        for item in results:
            print(f"{str(item['label'])[:23]:24s}"
                  f"{str(item['match_rate']):>8s}{str(item['oks50']):>9s}"
                  f"{str(item['kpt_l2_norm']):>11s}{str(item['posture_agree']):>9s}"
                  f"{str(item['sleep_agree']):>9s}")
        print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
