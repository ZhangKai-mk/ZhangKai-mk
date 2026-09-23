"""推理后端自检工具。

部署到工控机后，第一件事就是确认"实际跑的是什么后端、多快"，
而不是等服务起来才发现"以为在用 GPU，其实在跑 CPU"。

用法：
    cd ai-service
    python check_backend.py                                   # 检查当前配置（读环境变量）
    python check_backend.py --weights models/yolov8n-pose.onnx
    python check_backend.py --num-threads 4 --providers CPUExecutionProvider
    python check_backend.py --compare --reference models/yolov8n-pose.pt
                                                              # 与参考后端做一致性对比

返回码：0 = 全部正常；1 = 有问题（可直接用于 CI / 部署脚本的卡点）
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


def load_env_file(path: Path) -> None:
    """把 ai-service/.env 读进 os.environ。

    为什么必须做：本项目规定 `.env` 是**唯一**的配置入口，而 run.sh 是靠
    `set -a; . ./.env` 加载的。直接 `python check_backend.py` 时 shell 里并没有
    这些变量，于是自检用的是代码默认值（imgsz=640、默认 IoU），而生产环境
    跑的是另一套参数 —— ”自检通过“但结论无效，是很危险的一致性陷阱。

    不依赖 python-dotenv：保持部署环境零额外依赖（与 requirements-onnx.txt 目标一致）。

    优先级：.env 赢过 shell 环境变量（和 run.sh 的 source 行为一致），
    目的是防止终端里残留的调试变量（如旧的 YOLO_IMGSZ）静默影响自检结果。
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        os.environ[key] = value.strip().strip('"').strip("'")


def build_synthetic_frame(height: int = 1080, width: int = 1920) -> np.ndarray:
    """构造一张确定性测试图。用固定种子保证结果可复现。"""
    rng = np.random.default_rng(20260915)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def measure(backend, frame: np.ndarray, rounds: int = 15) -> dict:
    backend.detect(frame)  # 预热，排除一次性开销
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        backend.detect(frame)
        samples.append((time.perf_counter() - start) * 1000)
    values = np.array(samples)
    return {
        "avg": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


# ===========================================================================
# 真实帧对比（决策等价性的可信做法）
# ===========================================================================
def box_iou(box_a, box_b) -> float:
    """两个归一化 xyxy 框的 IoU。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def pair_by_iou(references, candidates, threshold: float = 0.5):
    """按 IoU 贪心配对，返回 [(参考下标, 候选下标, IoU)]。

    为什么必须按 IoU 配对，而不是按 x 坐标排序：
        同一帧里的多个人在两个后端之间**顺序可能不同**（置信度接近时 NMS 保留
        顺序会变）。按 x 排序会把 A 的关键点拿去和 B 比，算出"关键点误差很大"
        或"睡岗判定不一致"这类假警报 —— 项目此前的报告里就强调过这一点。
    """
    scored = []
    for index_a, reference in enumerate(references):
        for index_b, candidate in enumerate(candidates):
            value = box_iou(reference["bbox"], candidate["bbox"])
            if value >= threshold:
                scored.append((value, index_a, index_b))
    scored.sort(reverse=True)

    used_a, used_b, pairs = set(), set(), []
    for value, index_a, index_b in scored:
        if index_a in used_a or index_b in used_b:
            continue
        used_a.add(index_a)
        used_b.add(index_b)
        pairs.append((index_a, index_b, value))
    return pairs


def _compare_on_frames(backend, other, frame_dir: Path, start: int, limit: int,
                       classify_posture, evaluate_sleeping_posture) -> bool:
    """在真实帧上逐张比对两个后端的检出与判定。返回 True 表示发现问题。"""
    import cv2

    if not frame_dir.is_dir():
        print(f"  ✗ 帧目录不存在：{frame_dir}")
        return True
    frames = sorted(frame_dir.glob("*.jpg")) + sorted(frame_dir.glob("*.png"))
    if not frames:
        print(f"  ✗ {frame_dir} 里没有 .jpg/.png")
        return True
    selected = frames[start : start + limit]
    print(f"  真实帧      : {frame_dir} 的第 {start}~{start + len(selected) - 1} 张"
          f"（共 {len(selected)} 张）")
    print()

    reference_total = candidate_total = paired_total = 0
    posture_same = sleeping_same = 0
    keypoint_errors = []
    for path in selected:
        image = cv2.imread(str(path))
        if image is None:
            print(f"    {path.name}  读取失败，跳过")
            continue
        # 参考后端先跑：配对以它为准（它通常是精度基线）
        references = other.detect(image)
        candidates = backend.detect(image)
        pairs = pair_by_iou(references, candidates)

        reference_total += len(references)
        candidate_total += len(candidates)
        paired_total += len(pairs)
        for index_a, index_b, _ in pairs:
            left, right = references[index_a], candidates[index_b]
            keypoints_left = left.get("keypoints") or []
            keypoints_right = right.get("keypoints") or []
            if evaluate_sleeping_posture(keypoints_left)[0] == evaluate_sleeping_posture(
                keypoints_right
            )[0]:
                sleeping_same += 1
            if classify_posture(keypoints_left, left["bbox"]) == classify_posture(
                keypoints_right, right["bbox"]
            ):
                posture_same += 1
            # 关键点平均欧氏误差，按参考框的对角线归一化（尺度无关）
            count = min(len(keypoints_left), len(keypoints_right))
            if count:
                x1, y1, x2, y2 = left["bbox"]
                diagonal = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1e-9)
                total = 0.0
                for point in range(count):
                    dx = keypoints_left[point][0] - keypoints_right[point][0]
                    dy = keypoints_left[point][1] - keypoints_right[point][1]
                    total += (dx * dx + dy * dy) ** 0.5
                keypoint_errors.append(total / count / diagonal)
        print(f"    {path.name}  参考 {len(references):3d} / 本后端 {len(candidates):3d}"
              f"  配对 {len(pairs):3d}")

    print()
    if reference_total == 0:
        print("  ⚠️ 参考后端在本批帧上没有检出任何人，无法比较（换一批有人物的帧）")
        return True

    def rate(value: int, base: int) -> str:
        return f"{value}/{base} = {100.0 * value / base:.1f}%" if base else "n/a"

    paired_ratio = 100.0 * paired_total / reference_total
    sleeping_ratio = 100.0 * sleeping_same / paired_total if paired_total else 0.0
    mean_error = sum(keypoint_errors) / len(keypoint_errors) if keypoint_errors else float("nan")

    print(f"  检出        : 参考 {reference_total}，本后端 {candidate_total}")
    print(f"  配对        : {rate(paired_total, reference_total)}（IoU ≥ 0.5）")
    print(f"  关键点误差  : {mean_error:.4f}（平均欧氏误差 / 框对角线，越小越好）")
    print(f"  姿态标签一致: {rate(posture_same, paired_total)}")
    print(f"  睡岗判定一致: {rate(sleeping_same, paired_total)}")

    failed = False
    if paired_ratio < 90.0:
        # 量化模型（尤其 INT8）的典型表现就是漏检，这里不直接判失败但要看见
        print(f"  ⚠️ 配对率 {paired_ratio:.1f}% 偏低：可能有较多漏检（INT8 模型的常见现象）")
    if paired_total and sleeping_ratio < 95.0:
        print(f"  ✗ 睡岗判定一致率 {sleeping_ratio:.1f}% < 95%："
              "本项目的验收口径是\"决策等价\"，这个差异不能上线")
        failed = True
    elif paired_total:
        print("  ✔ 决策等价（睡岗判定一致率 ≥ 95%）")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description="推理后端自检")
    parser.add_argument("--weights", default=None, help="模型文件；默认读 YOLO_WEIGHTS 环境变量")
    parser.add_argument("--backend", default=None, help="auto | pytorch | onnx | tensorrt")
    parser.add_argument("--num-threads", type=int, default=None, help="ONNX CPU 线程数")
    parser.add_argument("--providers", default=None, help="ONNX 执行提供者，逗号分隔")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--iou", type=float, default=None, help="NMS 的 IoU 阈值；默认读 YOLO_IOU")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--compare", action="store_true", help="与参考模型做决策一致性对比")
    parser.add_argument("--reference", default="models/yolov8n-pose.pt", help="对比用参考模型")
    parser.add_argument("--compare-dir", default="",
                        help="用真实帧目录逐张对比（比内置合成图有说服力，如 ../output3）")
    parser.add_argument("--compare-start", type=int, default=0, help="真实帧从第几张开始")
    parser.add_argument("--compare-limit", type=int, default=20, help="真实帧用多少张")
    args = parser.parse_args()

    # .env 必须在这里显式加载，理由见 load_env_file 的注释
    env_file = Path(__file__).resolve().parent / ".env"
    load_env_file(env_file)

    weights = args.weights or os.getenv("YOLO_WEIGHTS", "models/yolov8n-pose.pt")
    if not Path(weights).exists():
        print(f"✗ 模型文件不存在: {weights}")
        return 1

    from detector import DEFAULT_IOU_THRESHOLD, create_detector

    providers = None
    if args.providers:
        providers = [item.strip() for item in args.providers.split(",") if item.strip()]
    if args.num_threads is None:
        env_threads = os.getenv("ONNX_NUM_THREADS", "").strip()
        num_threads = int(env_threads) if env_threads else None
    else:
        num_threads = args.num_threads

    print("=" * 62)
    print("推理后端自检")
    print("=" * 62)
    print(f"  配置来源    : {env_file if env_file.exists() else '（无 .env，使用代码默认值）'}")

    # 先把三个影响召回率的关键参数取出来，便于在自检输出里直接核对：
    # 它们必须和生产环境一致，否则“自检通过”没有意义。
    imgsz = args.imgsz or int(os.getenv("YOLO_IMGSZ", "640"))
    conf = float(os.getenv("YOLO_CONF", "0.35"))
    iou = (
        args.iou
        if args.iou is not None
        else float(os.getenv("YOLO_IOU", str(DEFAULT_IOU_THRESHOLD)))
    )

    load_start = time.time()
    try:
        backend = create_detector(
            weights=weights,
            backend=args.backend or os.getenv("INFERENCE_BACKEND", "auto"),
            num_threads=num_threads,
            providers=providers,
            imgsz=imgsz,
            confidence_threshold=conf,
            iou_threshold=iou,
        )
    except Exception as error:  # noqa: BLE001
        print(f"✗ 后端加载失败: {error}")
        return 1
    load_seconds = time.time() - load_start

    info = backend.describe()
    print(f"  模型文件    : {weights}")
    print(f"  加载耗时    : {load_seconds:.2f} s")
    print(f"  框架        : {info.get('backend')}")
    # 召回率三要素：漏检排查先看这三个，再看模型本身
    print(f"  输入尺寸    : {info.get('imgsz')}")
    print(f"  置信度阈值  : {conf}   NMS IoU: {info.get('iou_threshold', iou)}")
    if info.get("kpt_shape"):
        # 关键点个数是验收时第一项要看的：7 点与 17 点模型索引不通用，装错不报错但结果全错
        print(f"  关键点      : {info.get('kpt_shape')}（输出 {info.get('output_channels')} 通道）")
    if info.get("backend") == "onnxruntime":
        print(f"  ORT 版本    : {info.get('onnxruntime_version')}")
        print(f"  请求提供者  : {info.get('requested_providers')}")
        print(f"  实际提供者  : {info.get('active_providers')}")
        print(f"  推理设备    : {info.get('device')}")
        print(f"  线程数      : {info.get('num_threads')}")
    elif info.get("backend") == "tensorrt":
        # TensorRT 引擎：逐项打印“引擎的真实形状/类型”而不是配置值 ——
        # 引擎形状是编译期定死的，与 .env 里的 YOLO_IMGSZ 不一致时这里最先看得出来。
        print(f"  TensorRT    : {info.get('tensorrt_version')}")
        print(f"  GPU         : {info.get('gpu')}")
        print(f"  推理设备    : {info.get('device')}")
        print(f"  引擎输入    : {info.get('input_shape')}  {info.get('input_dtype')}"
              f"  动态形状: {info.get('dynamic')}")
        print(f"  引擎文件    : {info.get('weights')}")
    else:
        print(f"  torch 版本  : {info.get('torch_version')}")
        print(f"  推理设备    : {info.get('device')}（cuda可用={info.get('cuda_available')}）")

    frame = build_synthetic_frame()
    print(f"  测试帧      : {frame.shape[1]}x{frame.shape[0]}")

    speed = measure(backend, frame, args.rounds)
    print()
    print(f"  推理耗时（{args.rounds} 次，已预热）")
    print(f"    平均 {speed['avg']:7.2f} ms   P50 {speed['p50']:7.2f}   "
          f"P95 {speed['p95']:7.2f}   最大 {speed['max']:7.2f}")

    # 按实际负载估算可行性：默认 5 路 × 4fps
    cameras = int(os.getenv("CHECK_CAMERAS", "5"))
    fps = float(os.getenv("DETECT_FPS", "4"))
    per_second = cameras * fps
    if speed["p95"] > 0:
        cpu_cores = speed["p95"] * per_second / 1000
        print()
        print(f"  负载估算（{cameras} 路 × {fps}fps = {per_second:.0f} 次/秒）")
        print(f"    按 P95 计算每秒需要 {cpu_cores:.2f} 个核心的算力")
        if info.get("backend") == "onnxruntime" and info.get("device") == "cpu":
            if cpu_cores > 0.7:
                print(f"    ⚠️ 超过单核的 70%，CPU 部署建议调小 DETECT_FPS 或换更强的机器")
            else:
                print(f"    ✔ 负载在 CPU 可承受范围内")
        else:
            print(f"    ✔ 使用 GPU 时这部分算力由显卡承担")

    failed = False

    # 关键检查：请求了 GPU 却跑在 CPU 上，属于最容易被忽略的问题
    if info.get("backend") == "onnxruntime":
        requested = info.get("requested_providers") or []
        active = info.get("active_providers") or []
        wants_gpu = any("CUDA" in p or "Tensorrt" in p for p in requested)
        got_gpu = any("CUDA" in p or "Tensorrt" in p for p in active)
        if wants_gpu and not got_gpu:
            print()
            print("  ✗ 请求了 GPU 提供者，但实际只跑在 CPU 上。")
            print("    常见原因：onnxruntime 的 CUDA 提供者需要 CUDA 12 运行库，")
            print("    用 python check_backend.py 无法自动修复，可改用 CPU（--providers CPUExecutionProvider）")
            print("    或补装 nvidia-cublas-cu12 / nvidia-cudnn-cu12 等库。")
            failed = True

    if args.compare:
        print()
        print("=" * 62)
        print(f"决策一致性对比：{weights}  vs  {args.reference}")
        print("=" * 62)
        reference_path = Path(args.reference)
        if not reference_path.exists():
            print(f"  跳过：参考模型不存在 {args.reference}")
        else:
            from detector import classify_posture, evaluate_sleeping_posture

            # ⚠️ 参考后端必须使用**同一套** imgsz/conf/iou。
            # 这里以前只传了 weights，于是参考后端跑的是代码默认值（640/0.35/0.70），
            # 与被测后端可能完全不同 —— 那样比出来的差异分不清是模型差异还是
            # 参数差异，结论直接失效。这种"静默不一致"比报错危险得多。
            other = create_detector(
                weights=args.reference,
                backend="auto",
                imgsz=imgsz,
                confidence_threshold=conf,
                iou_threshold=iou,
            )
            other_info = other.describe()
            print(f"  参考后端    : {other_info.get('backend')}  imgsz={other_info.get('imgsz')}"
                  f"  conf={conf}  iou={iou}")
            print(f"  本后端      : {info.get('backend')}  imgsz={info.get('imgsz')}"
                  f"  conf={conf}  iou={iou}")

            if args.compare_dir:
                failed = _compare_on_frames(
                    backend, other, Path(args.compare_dir), args.compare_start,
                    args.compare_limit, classify_posture, evaluate_sleeping_posture,
                ) or failed
            else:
                # 用一张真实感更强的图（渐变 + 块状结构），避免纯噪声导致两者都无检出
                canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
                for index in range(6):
                    x = 100 + index * 240
                    canvas[300:960, x:x + 120] = 90
                    canvas[330:420, x + 30:x + 90] = 180
                    canvas[760:800, x:x + 120] = 40
                frame_check = canvas

                mine = backend.detect(frame_check)
                theirs = other.detect(frame_check)
                print(f"  本后端检出 {len(mine)} 人，参考后端检出 {len(theirs)} 人")

                if len(mine) == len(theirs):
                    mismatch = 0
                    for left, right in zip(mine, theirs):
                        pose_left, _ = evaluate_sleeping_posture(left.get("keypoints") or [])
                        pose_right, _ = evaluate_sleeping_posture(right.get("keypoints") or [])
                        if pose_left != pose_right:
                            mismatch += 1
                        elif classify_posture(left.get("keypoints"), left["bbox"]) != classify_posture(
                            right.get("keypoints"), right["bbox"]
                        ):
                            mismatch += 1
                    if mismatch == 0:
                        print("  ✔ 判定结果完全一致")
                    else:
                        print(f"  ✗ 有 {mismatch} 个目标判定不一致")
                        failed = True
                else:
                    print("  ⚠️ 检出数量不同。若测试图本身没有真实人体，属正常现象；")
                    print("     要得出可信结论请用 --compare-dir <真实帧目录>。")

    print()
    print("=" * 62)
    print("自检结果：" + ("✗ 发现问题，请按上面提示处理" if failed else "✔ 全部正常"))
    print("=" * 62)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
