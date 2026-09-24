#!/usr/bin/env python
"""多模型任务自检：把 5 个任务在真实图片上跑一遍，报出耗时与产出。

============================================================================
为什么需要这个脚本
============================================================================
多模型最容易的翻车方式是**静默不可用**：权重没下下来、依赖没装、配置名写错 ——
服务照常启动，任务不产出任何结果，现场只看到"这个功能好像没什么用"。
所以部署前必须能一条命令回答：
    · 每个任务到底可不可用？不可用的原因是什么？
    · 实际用的是哪个后端/权重？（例如断言"人脸走 haar"，其实以为在走 yunet）
    · 单帧耗时多少？开了 5 个任务之后 4fps 还跑得动吗？

用法：
    cd ai-service
    python check_tasks.py                      # 按 .env 里的 TASKS_ENABLED 自检
    python check_tasks.py --all-tasks           # 强制把 5 个任务全打开跑一遍（推荐先跑这个）
    python check_tasks.py --frames 10 --image ../output3/frame_00300.jpg
    python check_tasks.py --json                # 输出机器可读的 JSON（CI/脚本用）

退出码：0 = 所有"启用中的任务"都可用且有产出；非 0 = 有任务失败（便于部署脚本判定）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# 与 run.sh 一致：ultralytics 的自动补装曾经覆盖过 GPU 版 onnxruntime
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
# 自检默认不开 OpenCV 窗口（多线程 imshow 会卡死桌面）
os.environ.setdefault("OPENCV_SHOW_WINDOWS", "0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

AI_SERVICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AI_SERVICE_DIR))

from tasks import MultiModelRunner, load_settings  # noqa: E402
from tasks.registry import TASK_ORDER  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多模型任务自检",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--all-tasks", action="store_true",
                        help="强制打开全部 5 个任务（不管 .env 怎么配）")
    parser.add_argument("--tasks", default="", help="只跑这些任务，逗号分隔")
    parser.add_argument("--frames", type=int, default=6, help="每个任务跑多少帧（取 P50/P95）")
    parser.add_argument("--image", default="", help="测试图片；默认从 output3 里取一张")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--no-detect", action="store_true",
                        help="不加载主链路姿态模型（那样 pose/track/reid 会没有输入）")
    parser.add_argument("--smoke-pipeline", action="store_true",
                        help="额外跑一遍 stream_puller 的真实单帧路径（不需摄像头，上报指向不可达地址）")
    return parser.parse_args()


def smoke_pipeline(frame, detections) -> bool:
    """用真实图片走一遍 stream_puller 的单帧链路，验证集成没接错。

    为什么要单独测这一步：
    任务本身能跑 ≠ 接进服务里能跑。这一步能拦住三类典型集成 bug：
        · 任务结果没进指标快照（前端任务面板永远空）
        · `_process_frame` 里跑任务的位置不对，把主链路告警挤掉
        · 上报通道拼错路径（后端永远收不到多模型结果）
    上报地址故意指向不可达端口：本次冒烟不能污染真实后端数据。
    """
    print("-" * 78)
    print("实时链路集成冒烟测试（不上报后端）")
    os.environ["BACKEND_URL"] = "http://127.0.0.1:9"
    os.environ["SNAPSHOT_ENABLED"] = "0"
    try:
        import stream_puller
        from detector import DurationAlarmGate, OffDutyRegionDetector, StillnessTracker

        # 清掉可选的 0.5s 级上报节流：只跑 2 帧，否则永远不会上报
        stream_puller.StreamPuller.__init__.__defaults__  # noqa: B018 - 仅作可读性提示
        puller = stream_puller.StreamPuller(camera_list=[{
            "camera_id": "smoke_01", "name": "冒烟", "ip": "127.0.0.1",
            "user": "x", "pwd": "x",
        }])
        # 上报节流是按摄像头分开记的（camera_id -> 时刻），所以这里清空整张表。
        # 直接赋 0.0 会让下面的 .get() 抛 AttributeError —— 冒烟测试会失败在
        # "上报通道"这一步而不是真的集成问题上，属于会误导人的假报警。
        puller._last_analysis_report.clear()
        state = {
            "sleeping_gate": DurationAlarmGate(threshold_seconds=puller.sleeping_threshold,
                                               cooldown_seconds=puller.alarm_cooldown),
            "stillness": StillnessTracker(motion_threshold=puller.still_motion_threshold,
                                          still_seconds=puller.still_threshold),
            "offduty": OffDutyRegionDetector(roi=None,
                                             threshold_seconds=puller.offduty_threshold,
                                             cooldown_seconds=puller.alarm_cooldown),
            "last_alarm_at": {},
            "alarm_type": None,
        }
        cam_info = puller.camera_list[0]
        puller._process_frame(cam_info, frame, state)
        puller._process_frame(cam_info, frame, state)

        ok = True
        if puller.task_runner is None:
            print("  ✘ 任务运行器没建起来（_get_task_runner 返回 None）")
            return False
        latest = puller.task_runner.latest(cam_info["camera_id"])
        if not latest or not latest.get("tasks"):
            print("  ✘ 单帧链路没有产出多模型结果")
            ok = False
        else:
            print(f"  ✔ 单帧链路产出：{'、'.join(latest['tasks'])}")
        snapshot = puller.metrics.snapshot()
        task_metrics = (snapshot.get("cameras") or {}).get(cam_info["camera_id"], {}).get("tasks") or {}
        if not task_metrics:
            print("  ✘ 指标快照里没有任务耗时（前端任务面板会永远空）")
            ok = False
        else:
            print(f"  ✔ 指标快照包含任务耗时：{list(task_metrics)}")
        masked = puller._mask_faces_if_enabled(cam_info["camera_id"], frame)
        print(f"  ✔ 打码路径可调用（FACE_MASK={puller.task_settings.face_mask}，"
              f"返回帧形状 {getattr(masked, 'shape', None)}）")
        return ok
    except Exception as error:  # noqa: BLE001
        print(f"  ✘ 集成冒烟失败：{type(error).__name__}: {error}")
        return False


def pick_image(explicit: str) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    for directory in (AI_SERVICE_DIR.parent / "output3",
                      AI_SERVICE_DIR / "change" / "data" / "annotations" / "images" / "val"):
        if directory.is_dir():
            images = sorted(p for p in directory.iterdir()
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
            if images:
                return images[0]
    return None


def build_runner(args, frame_size=(720, 1280, 3)) -> MultiModelRunner:
    import numpy as np

    settings = load_settings()
    if args.all_tasks:
        os.environ["TASKS_ENABLED"] = ",".join(TASK_ORDER)
        for name in TASK_ORDER:
            os.environ.setdefault(f"TASK_{name.upper()}_FPS", "1")
        settings = load_settings()
    if args.tasks:
        names = ",".join(item.strip() for item in args.tasks.split(",") if item.strip())
        os.environ["TASKS_ENABLED"] = names
        for name in names.split(","):
            os.environ.setdefault(f"TASK_{name.strip().upper()}_FPS", "1")
        settings = load_settings()

    detector = None
    if not args.no_detect:
        try:
            from detector import create_detector

            threads = os.getenv("ONNX_NUM_THREADS", "").strip()
            detector = create_detector(
                weights=os.getenv("YOLO_WEIGHTS", settings.yolo_weights),
                backend=os.getenv("INFERENCE_BACKEND", "auto"),
                num_threads=int(threads) if threads else None,
                imgsz=int(os.getenv("YOLO_IMGSZ", "640")),
                confidence_threshold=float(os.getenv("YOLO_CONF", "0.35")),
                iou_threshold=float(os.getenv("YOLO_IOU", "0.70")),
            )
            print(f"主链路检测器：{detector.describe().get('backend')} / "
                  f"{detector.describe().get('device')}")
        except Exception as error:  # noqa: BLE001
            print(f"⚠️ 主链路检测器加载失败（pose/track/reid 将缺少输入）：{error}")

    return MultiModelRunner(settings=settings, detector=detector, verbose=True)


def summarize(payload: Dict[str, Any]) -> str:
    """把一个任务的产出压成一行摘要，便于一眼看出"到底有没有结果"。"""
    if payload.get("error"):
        return f"❌ {payload['error'][:80]}"
    if payload.get("skipped"):
        return f"⏭ 跳过（{payload.get('reason', '')[:60]}）"
    if "meters" in payload:
        return (f"深度 {payload['meters']['p50']}m(P50) | 近/中/远 "
                f"{payload['ratio']['near']:.2f}/{payload['ratio']['mid']:.2f}/{payload['ratio']['far']:.2f}"
                + (f" | 最近的人 {payload['nearest_person_m']}m" if payload.get("nearest_person_m") else ""))
    if "faces" in payload:
        masked = "（已打码）" if payload.get("masked") else ""
        return f"人脸 {payload['count']} 张 | 后端 {payload['backend']}{masked}"
    if "postures" in payload:
        return f"人 {payload['count']} | 姿态 {payload['postures']} | 疑似睡岗 {payload['sleeping_candidates']}"
    if "tracks" in payload:
        stats = payload.get("stats", {})
        return f"轨迹 {payload['count']} 条（{stats.get('backend')}）| 已确认 {stats.get('confirmed')}"
    if "matches" in payload:
        return (f"编码器 {payload.get('encoder')} | 目标 {payload.get('count')} | "
                f"底库 {payload.get('gallery_size')} | 新增 {payload.get('new')} | "
                f"跨镜 {payload.get('cross_camera_count', 0)}")
    return json.dumps(payload, ensure_ascii=False)[:100]


def main() -> int:
    args = parse_args()
    print("=" * 78)
    print("多模型任务自检")
    print("=" * 78)

    runner = build_runner(args)
    if not runner.tasks:
        print("⚠️ 没有任何任务被启用（TASKS_ENABLED 为空？）—— 用 --all-tasks 强制全跑")
        return 0

    image_path = pick_image(args.image)
    if image_path is None:
        print("⚠️ 找不到测试图片，改用合成帧（深度/人脸会检出 0，这是正常的）")
    else:
        print(f"测试图片：{image_path}")

    import cv2
    import numpy as np

    frame = cv2.imread(str(image_path)) if image_path else None
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 主链路检测结果：真实场景下由 stream_puller 提供，这里自己跑一遍
    detections: List[Dict[str, Any]] = []
    detector = runner.tasks.get("pose").detector if "pose" in runner.tasks else None  # type: ignore[attr-defined]
    if detector is not None:
        detections = detector.detect(frame)
        print(f"主链路检出 {len(detections)} 人（供 track/reid/depth 使用）")

    print("-" * 78)
    print(f"跑 {args.frames} 帧…")
    samples: Dict[str, List[float]] = {}
    last: Dict[str, Dict[str, Any]] = {}
    for index in range(args.frames):
        # 同一帧反复喂：只关心"有没有产出 + 耗时"，因此 force=True 忽略各自的 FPS
        result = runner.run("selfcheck", frame, detections, force=True)
        for name, payload in (result.get("tasks") or {}).items():
            last[name] = payload
            if payload.get("latency_ms") is not None:
                samples.setdefault(name, []).append(float(payload["latency_ms"]))

    print("-" * 78)
    print(f"{'任务':<10}{'可用':<6}{'P50ms':>8}{'P95ms':>8}  产出")
    print("-" * 78)
    failures: List[str] = []
    report: Dict[str, Any] = {"tasks": {}, "image": str(image_path) if image_path else None}
    for name in TASK_ORDER:
        if name not in runner.tasks:
            continue
        task = runner.tasks[name]
        values = samples.get(name) or []
        p50 = round(sorted(values)[len(values) // 2], 1) if values else -1
        p95 = round(sorted(values)[min(len(values) - 1, int(len(values) * 0.95))], 1) if values else -1
        payload = last.get(name) or {}
        ok = task.available and bool(payload) and not payload.get("error")
        if not ok:
            failures.append(name)
        print(f"{name:<10}{'✔' if task.available else '✘':<6}{p50:>8}{p95:>8}  {summarize(payload)}")
        report["tasks"][name] = {
            "available": task.available,
            "reason": task.reason,
            "p50_ms": p50,
            "p95_ms": p95,
            "output": payload,
            "describe": task.describe(),
        }

    print("-" * 78)
    total_p50 = sum(item["p50_ms"] for item in report["tasks"].values() if item["p50_ms"] > 0)
    print(f"全部任务单帧合计 P50 ≈ {total_p50:.0f} ms"
          f"（4fps × 5 路 ≈ {total_p50 * 4 * 5 / 1000:.2f} 核；超过物理核心数就要降 FPS）")
    print("提示：各任务频率不同（TASK_<名字>_FPS），本表是'同一帧全跑'的最坏情况。")

    if failures:
        print(f"\n⚠️ 有任务不可用或无产出：{'、'.join(failures)}")
        for name in failures:
            print(f"   - {name}: {runner.tasks[name].reason or '产出为空（模型没检到目标？）'}")

    if args.smoke_pipeline:
        if not smoke_pipeline(frame, detections):
            failures.append("pipeline")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))

    runner.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
