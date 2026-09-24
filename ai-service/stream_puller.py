#   拉流模块
import base64
import json
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from alarm_reporter import AlarmReporter
from detector import (
    DEFAULT_IOU_THRESHOLD,
    DurationAlarmGate,
    OffDutyRegionDetector,
    PoseDetector,
    StillnessTracker,
    annotate_frame,
    create_detector,
    encode_jpeg,
)
from metrics import MetricsRegistry, StreamMetricsMonitor
from pusher import StreamPusher
from tasks import MultiModelRunner, load_settings

CAMERA_LIST = [
    {
        "camera_id": "cam_01",
        "name": "监控点1",
        "ip": "10.223.11.10",
        "user": "admin",
        "pwd": "123456",
    },
    {
        "camera_id": "cam_02",
        "name": "监控点2",
        "ip": "10.223.11.20",
        "user": "admin",
        "pwd": "123456",
    },
    {
        "camera_id": "cam_03",
        "name": "监控点3",
        "ip": "10.223.11.30",
        "user": "admin",
        "pwd": "123456",
    },
    {
        "camera_id": "cam_04",
        "name": "监控点4",
        "ip": "10.223.11.40",
        "user": "admin",
        "pwd": "123456",
    },
    {
        "camera_id": "cam_05",
        "name": "监控点5",
        "ip": "10.223.11.60",
        "user": "admin",
        "pwd": "123456",
    },
]


# ---------------------------------------------------------------------------
# 本地演示源（可选，默认关闭）
# ---------------------------------------------------------------------------
# 为什么需要它：整套多模型能力**必须先有帧**才能生效。
# `check_tasks.py --all-tasks` 只能证明"任务本身能跑"，证明不了
# 拉流 → 推理 → 上报 → 前端叠加这条完整链路。而本项目的真机摄像头在
# 10.223.11.x 实训网段，换网段/换机器之后往往不可达（RTSP 554 直接不通），
# 这时没有视频源，页面上就是一片"无流 + 数据过期"，看起来像功能坏了。
#
# 用法：设置 DEMO_STREAM_URL 指向本机 ZLMediaKit 里的一路流，
# 本文件就会把这一路**当成普通摄像头**加进 CAMERA_LIST（拉流、推理、转推、
# 上报、设备注册全部走同一条代码路径，不是特判）。
# 造这路流用 `ai-service/start_demo_stream.sh`（ffmpeg 把 mp4 循环推进 ZLM）。
# 不设置这个变量时，CAMERA_LIST 与以前完全一致。
DEMO_STREAM_URL = os.getenv("DEMO_STREAM_URL", "").strip()

if DEMO_STREAM_URL:
    CAMERA_LIST.append({
        "camera_id": os.getenv("DEMO_CAMERA_ID", "cam_demo"),
        "name": os.getenv("DEMO_CAMERA_NAME", "本地演示流"),
        # 直接给完整地址（真实摄像头的 ip/user/pwd 三件套在这里不适用）
        "url": DEMO_STREAM_URL,
        # 下面三个字段用不到，但补上空串，避免各处 .get()/下标取值时形态不一致
        "ip": "",
        "user": "",
        "pwd": "",
    })


class StreamPuller:
    def __init__(self, camera_list=None):
        self.camera_list = camera_list or CAMERA_LIST
        self.backend_url = os.getenv("BACKEND_URL", "http://127.0.0.1:18000").rstrip("/")
        self.show_preview = os.getenv("OPENCV_SHOW_WINDOWS", "0") == "1" and bool(os.environ.get("DISPLAY"))
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|stimeout;5000000",
        )
        # OpenCV 的 FFmpeg 后端默认会把每个失败帧的警告打到 stderr。
        # 摄像头离线时会瞬间刷满日志，掩盖真正有用的信息，这里降级到只报错误。
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "error")
        # 关掉 ultralytics 的自动补装。它曾经把 GPU 版 onnxruntime-gpu 覆盖成
        # CPU-only 的 onnxruntime，导致 ONNX 推理静默退回 CPU（慢 10 倍以上）。
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")

        # ---------------- 推理与告警配置（全部可用环境变量覆盖） ----------------
        # 每路摄像头的推理帧率。不需要 25fps —— 行为判定是秒级事件，
        # 4fps 已足够，还能把 GPU 占用降低 80% 以上。
        self.detect_fps = float(os.getenv("DETECT_FPS", "4"))
        self.detect_enabled = os.getenv("DETECT_ENABLED", "1") == "1"
        self.snapshot_enabled = os.getenv("SNAPSHOT_ENABLED", "1") == "1"
        # 睡岗/离岗的持续时长门限：只有持续满足才报警，用于抑制误报
        self.sleeping_threshold = float(os.getenv("SLEEPING_THRESHOLD_SEC", "15"))
        self.offduty_threshold = float(os.getenv("OFFDUTY_THRESHOLD_SEC", "60"))
        self.alarm_cooldown = float(os.getenv("ALARM_COOLDOWN_SEC", "60"))

        # 睡岗的第二道门限：必须"持续静止"够久才算数。
        # 低头看屏幕的人一直在小幅晃动（打字/翻页/转头），只有真正睡着的人才几乎不动，
        # 所以这一层能有效滤掉"伏案工作"这类误报。
        self.still_threshold = float(os.getenv("STILL_SECONDS", "10"))
        # 位移阈值，单位是"肩宽的比例"。0.06 表示头部移动超过肩宽 6% 就算动了。
        # 调大→更宽容（更容易报警）；调小→更严格（更少误报但可能漏报）。
        self.still_motion_threshold = float(os.getenv("STILL_MOTION_THRESHOLD", "0.06"))
        self.weights_path = os.getenv("YOLO_WEIGHTS", "models/yolov8n-pose.pt")

        # ---------------- 推理后端配置（部署时主要改这里） ----------------
        # backend: auto（按文件扩展名判断）| pytorch | onnx
        self.inference_backend = os.getenv("INFERENCE_BACKEND", "auto")
        self.yolo_imgsz = int(os.getenv("YOLO_IMGSZ", "640"))
        self.yolo_conf = float(os.getenv("YOLO_CONF", "0.35"))
        # NMS 的 IoU 阈值。以前它写死在 ONNX 后端里、外面改不了，
        # 结果是 imgsz 提上去之后它反过来成了瓶颈（实测 0.45→21 人、0.85→26 人）。
        self.yolo_iou = float(os.getenv("YOLO_IOU", str(DEFAULT_IOU_THRESHOLD)))

        # 单帧最多上报多少个检测框。
        # 以前写死 20，提出 imgsz 后教室里一帧能检出 26+ 人，
        # 结果就是“模型检到了但前端只画 20 个” —— 这种静默截断极难排查。
        # 每条检测约 150 字节，64 条 ≈ 9.6KB，4fps 下带宽可忽。
        self.max_report_detections = int(os.getenv("MAX_REPORT_DETECTIONS", "64"))
        # ONNX CPU 推理的线程数。CPU 部署时这个参数对性能影响最大（可能差 2~3 倍）：
        # 设太大反而会因线程争抢变慢，一般取“物理核心数”或略小。
        threads_env = os.getenv("ONNX_NUM_THREADS", "").strip()
        self.onnx_num_threads = int(threads_env) if threads_env else None
        # ONNX 执行提供者，逗号分隔；留空 = 自动（优先 GPU，不可用则回退 CPU）
        providers_env = os.getenv("ONNX_PROVIDERS", "").strip()
        self.onnx_providers = (
            [item.strip() for item in providers_env.split(",") if item.strip()]
            if providers_env
            else None
        )

        # 运行指标：推理耗时 / 推流耗时
        self.metrics = MetricsRegistry()
        # 上报指标到后端的间隔（秒）。指标不像检测框那样需要高频，5 秒足够。
        self.metrics_report_interval = float(os.getenv("METRICS_REPORT_SEC", "5"))
        self._last_metrics_report = 0.0

        # ---------------- 多模型任务（深度/人脸/姿态/跟踪/ReID） ----------------
        # 配置全部来自 .env，解析集中在 tasks/settings.py（单一入口，避免两边默认值打架）
        self.task_settings = load_settings()
        self.task_runner = None
        self._task_runner_lock = threading.Lock()
        # 多模型上报的节流时间戳，**按摄像头分开记**（camera_id -> 上次上报时刻）。
        # 为什么不能用一个全局值：上报的 payload 是"一路一份"的
        # （不像 metrics 那样把所有摄像头聚合成一份快照），
        # 用一个全局值会让 5 路互相抢配额 —— 每 5 秒只有一路能报出去，
        # 单路实际约 25 秒才更新一次，超过后端 15 秒的过期阈值，
        # 前端就会周期性判定"数据已过期"并清空叠加层（观感是一直在闪）。
        self._last_analysis_report: dict = {}

        self.reporter = AlarmReporter(
            base_url=self.backend_url,
            redis_url=os.getenv("REDIS_URL") or None,
        )
        # 后端未就绪时，同步会持续失败。如果每次都打印，日志会被同一个错误刷爆。
        # 这里按 (摄像头, 错误类型) 做节流，同类错误 30 秒内只提示一次。
        self._warn_interval = float(os.getenv("SYNC_WARN_INTERVAL_SEC", "30"))
        self._last_warn_at: dict = {}
        self._warn_lock = threading.Lock()
        # 多路摄像头线程同时 print 会互相插入，导致日志出现半行粘连。
        # 用同一把锁保证每次输出是完整的一行。
        self._print_lock = threading.Lock()
        # 模型只加载一次并共享给所有摄像头线程（加载耗时长，重复加载不可接受）
        self.detector = None
        self.detector_error = ""
        self._detector_lock = threading.Lock()

    def _get_detector(self):
        """惰性加载模型。权重缺失或加载失败时不影响拉流与转推，只关闭检测。"""
        if not self.detect_enabled:
            return None
        if self.detector is not None or self.detector_error:
            return self.detector
        with self._detector_lock:
            if self.detector is None and not self.detector_error:
                try:
                    self.detector = create_detector(
                        weights=self.weights_path,
                        backend=self.inference_backend,
                        num_threads=self.onnx_num_threads,
                        providers=self.onnx_providers,
                        imgsz=self.yolo_imgsz,
                        confidence_threshold=self.yolo_conf,
                        iou_threshold=self.yolo_iou,
                    )
                except Exception as error:  # noqa: BLE001 - 任何加载失败都不应让服务崩溃
                    self.detector_error = str(error)
                    self._log(f"检测模型加载失败，已关闭检测功能: {error}")
        return self.detector

    def _get_task_runner(self):
        """惰性创建多模型运行器（与 _get_detector 同一思路：加载失败也不影响拉流）。

        为什么惰性：多模型要加载额外 2~3 个模型（深度 13MB / ReID 10MB），
        放在构造函数里会推迟"第一路画面出现"的时间。
        """
        if not self.task_settings.enabled_tasks:
            return None
        if self.task_runner is not None:
            return self.task_runner
        with self._task_runner_lock:
            if self.task_runner is None and not getattr(self, "_task_runner_error", ""):
                try:
                    self._log("正在加载多模型任务…")
                    runner = MultiModelRunner(
                        settings=self.task_settings,
                        detector=self.detector,
                        metrics=self.metrics,
                    )
                    # 预热：第一次前向包含图优化/显存分配，不预热会在首帧卡住几百毫秒
                    warmup = runner.warmup()
                    self.task_runner = runner
                    self._log(f"多模型任务就绪（预热 {warmup.get('warmup_ms')} ms）")
                except Exception as error:  # noqa: BLE001 - 多模型绝不能拖垮主链路
                    self._task_runner_error = str(error)
                    self._log(f"多模型任务加载失败，已跳过: {error}")
        return self.task_runner

    def _mask_faces_if_enabled(self, camera_id, frame):
        """告警截图前的隐私打码（FACE_MASK=1 时生效）。

        注意：必须传副本。就地改传入帧会让下游（预览窗口、后续逻辑）
        拿到被改过的画面，这种副作用极难排查。
        """
        runner = self.task_runner
        if runner is None or not self.task_settings.face_mask:
            return frame
        try:
            return runner.mask_faces(camera_id, frame.copy())
        except Exception as error:  # noqa: BLE001
            self._warn_throttled(f"{camera_id}:mask_faces", f"[{camera_id}] 人脸打码失败: {error}")
            return frame

    def _report_analysis_if_due(self, camera_id):
        """按间隔把多模型结果推给后端（低频，默认 5 秒，**每路各自计时**）。"""
        runner = self.task_runner
        if runner is None:
            return
        now = time.time()
        last_report = self._last_analysis_report.get(camera_id, 0.0)
        if now - last_report < self.task_settings.report_interval:
            return
        latest = runner.latest(camera_id)
        if not latest or not latest.get("tasks"):
            return
        self._last_analysis_report[camera_id] = now
        self.reporter.report_analysis(camera_id, {
            "frame_ts": latest.get("frame_ts"),
            "tasks": latest.get("tasks") or {},
            "task_ts": latest.get("task_ts") or {},
            "task_meta": [item for item in runner.describe().get("tasks", [])],
        })

    def _warn_throttled(self, key: str, message: str) -> bool:
        """同一类问题在节流窗口内只打印一次，避免刷屏。返回本次是否打印。"""
        now = time.time()
        with self._warn_lock:
            last = self._last_warn_at.get(key, 0.0)
            if now - last < self._warn_interval:
                return False
            self._last_warn_at[key] = now
        with self._print_lock:
            print(message, flush=True)
        return True

    def _log(self, message: str) -> None:
        """线程安全的整行输出。"""
        with self._print_lock:
            print(message, flush=True)

    def _sync_camera(self, cam_info, status):
        payload = json.dumps(
            {
                "camera_id": cam_info["camera_id"],
                "name": cam_info["name"],
                "location": cam_info.get("location", ""),
                "ip": cam_info["ip"],
                "status": status,
            }
        ).encode("utf-8")
        url = f"{self.backend_url}/api/v1/devices/{cam_info['camera_id']}"
        request = Request(url, data=payload, method="PATCH", headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=5):
                return True
        except HTTPError as error:
            if error.code != 404:
                self._warn_throttled(
                    f"{cam_info['camera_id']}:http",
                    f"同步摄像头 {cam_info['name']} 状态失败: HTTP {error.code}",
                )
                return False
        except (URLError, TimeoutError) as error:
            self._warn_throttled(
                f"{cam_info['camera_id']}:offline",
                f"后端不可达，暂时无法同步摄像头 {cam_info['name']} 状态（将持续重试）: {error}",
            )
            return False

        create_request = Request(
            f"{self.backend_url}/api/v1/devices",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(create_request, timeout=5):
                return True
        except (HTTPError, URLError, TimeoutError) as error:
            self._warn_throttled(
                f"{cam_info['camera_id']}:create",
                f"注册摄像头 {cam_info['name']} 失败（将持续重试）: {error}",
            )
            return False

    def _build_rtsp_url(self, cam_info):
        # 演示源直接给完整 URL；真实摄像头按 ip/user/pwd/rtsp_path 拼串。
        # 两条路径都只从这里出口 —— 拉流（_pull_one）与转推（StreamPusher）
        # 都用这个函数，所以改一处两边同时生效，不会出现"能拉不能推"。
        if cam_info.get("url"):
            return cam_info["url"]
        stream_path = cam_info.get("rtsp_path", "/h264/ch1/main/av_stream")
        return (
            f"rtsp://{cam_info['user']}:{cam_info['pwd']}@{cam_info['ip']}"
            f"{stream_path}"
        )

    def _raise_alarm(self, cam_info, frame, detections, alarm_type, message, confidence):
        """触发一次告警：上报告警记录 + 把截图写入 MySQL。

        截图前会先把检测框和判定结论画到图上，这样事后查库时
        一眼就能看出"为什么报警"，而不是只有一张普通画面。
        """
        camera_id = cam_info["camera_id"]
        alarm_payload = self.reporter.report_alarm(
            {
                "camera_id": camera_id,
                "type": alarm_type,
                "message": message,
                "confidence": confidence,
            }
        )
        alarm_id = (alarm_payload or {}).get("id")
        print(f"[{camera_id}] 告警: {alarm_type} - {message}")

        if not self.snapshot_enabled:
            return

        try:
            banner = time.strftime("%Y-%m-%d %H:%M:%S") + f"  {alarm_type.upper()}"
            # 隐私打码要在画框**之前**做：先模糊人脸，再叠检测框/结论，
            # 这样截图里既能看到告警证据，又不会把可辨认的人脸存进数据库。
            masked = self._mask_faces_if_enabled(camera_id, frame)
            annotated = annotate_frame(masked, detections, banner=banner)
            jpeg = encode_jpeg(annotated, quality=80)
            image_base64 = base64.b64encode(jpeg).decode("ascii")
        except Exception as error:  # noqa: BLE001 - 截图失败不应影响拉流
            print(f"[{camera_id}] 截图编码失败: {error}")
            return

        snapshot_id = self.reporter.report_snapshot(
            camera_id=camera_id,
            alarm_type=alarm_type,
            image_base64=image_base64,
            message=message,
            confidence=confidence,
            alarm_id=alarm_id,
        )
        if snapshot_id is not None:
            print(f"[{camera_id}] 截图已入库 id={snapshot_id} ({len(jpeg)} 字节)")

    def _process_frame(self, cam_info, frame, state):
        """单帧推理 → 上报实时检测框 → 双条件确认睡岗后告警并截图。

        睡岗确认需要**同时**满足两个条件：
            条件一（原逻辑）：头部姿态呈睡姿（头低于肩 / 头贴肩 / 歪头），
                              且连续保持 SLEEPING_THRESHOLD_SEC 秒以上；
            条件二（新增）  ：头部保持静止（位移小于阈值）连续 STILL_SECONDS 秒以上。

        为什么要加条件二：低头看屏幕的人会不停小幅晃动（打字、翻页、转头看键盘），
        单靠几何姿态无法区分"伏案"和"睡着"，而"是否持续静止"能有效区分，
        这是把误报压下去的关键。

        state 为每路摄像头独享的字典，保证门限计时互不干扰。
        """
        detector = self._get_detector()
        if detector is None:
            return

        camera_metrics = self.metrics.camera(cam_info["camera_id"])
        detections = detector.detect(frame, metrics=camera_metrics)
        camera_metrics.detected_persons.add(len(detections))

        # 取置信度最高的疑似睡岗目标作为跟踪对象
        candidates = [item for item in detections if item.get("posture") == "sleeping"]
        sleeper = max(candidates, key=lambda item: float(item.get("confidence", 0.0))) if candidates else None

        # ---- 条件一：睡姿 + 持续时间 ----
        # 这里只用 update() 驱动计时，是否放行由下面两个条件共同决定
        state["sleeping_gate"].update(bool(candidates))
        posture_seconds = state["sleeping_gate"].sustained_seconds
        posture_sustained = posture_seconds >= self.sleeping_threshold

        # ---- 条件二：持续静止 ----
        stillness = state["stillness"]
        if sleeper is not None:
            stillness.update(sleeper.get("keypoints"), sleeper.get("bbox") or [0.0, 0.0, 0.0, 0.0])
        else:
            # 画面里没有疑似睡岗目标，重置静止计时
            stillness.reset()
        still_seconds = stillness.still_duration
        still_enough = still_seconds >= self.still_threshold

        # ---- 双条件同时满足才确认睡岗 ----
        sleeping_fired = False
        if posture_sustained and still_enough and self._try_claim_alarm(state, "sleeping"):
            sleeping_fired = True

        offduty_fired = state["offduty"].update(detections)

        height, width = frame.shape[:2]
        alarm_type = None
        if sleeping_fired:
            alarm_type = "sleeping"
        elif offduty_fired:
            alarm_type = "off_duty"

        state["alarm_type"] = alarm_type

        # 截断上报列表：不能无限上报，否则后端内存和前端轮询带宽会被撑爆。
        # 但绝不能静默截断 —— 以前写死的 20 配上现在 1280 的检出能力，
        # 会出现“明明检到 26 个人，画面上只有 20 个框”这种极难定位的现象。
        reported = detections[: self.max_report_detections]
        if len(detections) > len(reported):
            self._warn_throttled(
                f"{cam_info['camera_id']}:detections_truncated",
                f"{cam_info['camera_id']} 检出 {len(detections)} 人，"
                f"超出上报上限 {self.max_report_detections} 人，"
                f"前端只会画出前 {self.max_report_detections} 个框"
                f"（可调大 MAX_REPORT_DETECTIONS）",
            )

        # 上报给后端，前端按 5Hz 轮询后画在视频上层
        self.reporter.report_detection(
            cam_info["camera_id"],
            {
                "frame_width": width,
                "frame_height": height,
                "alarm": bool(alarm_type),
                "alarm_type": alarm_type,
                "detections": [
                    {
                        "label": item.get("label", "person"),
                        "confidence": float(item.get("confidence", 0.0)),
                        "bbox": item.get("bbox"),
                        "posture": item.get("posture", "unknown"),
                    }
                    for item in reported
                ],
                # 把判定进度报给前端，方便现场调参时看清"为什么还没报警"
                "sleeping_progress": {
                    "posture_seconds": round(posture_seconds, 1),
                    "still_seconds": round(still_seconds, 1),
                    "motion": round(stillness.last_motion, 4),
                    "required_posture_seconds": self.sleeping_threshold,
                    "required_still_seconds": self.still_threshold,
                },
            },
        )

        if sleeping_fired:
            confidence = float(sleeper.get("confidence", 0.0)) if sleeper else 0.0
            self._log(
                f"[{cam_info['camera_id']}] 睡岗确认：睡姿持续 {posture_seconds:.0f}s "
                f"+ 静止 {still_seconds:.0f}s（位移 {stillness.last_motion:.3f}）"
            )
            self._raise_alarm(
                cam_info,
                frame,
                detections,
                "sleeping",
                f"检测到睡岗：睡姿持续 {posture_seconds:.0f} 秒，静止 {still_seconds:.0f} 秒",
                confidence,
            )

        if offduty_fired:
            self._raise_alarm(
                cam_info,
                frame,
                detections,
                "off_duty",
                f"岗位区域连续 {self.offduty_threshold:.0f} 秒无人",
                0.9,
            )

        # ---- 多模型任务（深度/人脸/跟踪/ReID/姿态汇总）----
        # 完全叠加：主链路的检测、睡岗双条件、告警截图都不变，
        # 这里只是额外跑一遍"开启了的任务"（各自有自己的 FPS，不要求每帧跑）。
        # 放在告警判断之后：告警链路要优先，多模型结果晚几十毫秒不影响。
        runner = self._get_task_runner()
        if runner is not None:
            runner.run(cam_info["camera_id"], frame, detections)
            self._report_analysis_if_due(cam_info["camera_id"])

        # 指标上报做限频，5 秒一次即可（不像检测框需要高频刷新）
        self._report_metrics_if_due()

    def _try_claim_alarm(self, state, key: str) -> bool:
        """抢占一次告警配额：同一类告警在冷却期内只放行一次，避免刷屏。"""
        now = time.time()
        if now - state["last_alarm_at"].get(key, 0.0) < self.alarm_cooldown:
            return False
        state["last_alarm_at"][key] = now
        return True

    def _report_metrics_if_due(self) -> None:
        """按间隔把运行指标推给后端，供前端展示。"""
        now = time.time()
        if now - self._last_metrics_report < self.metrics_report_interval:
            return
        self._last_metrics_report = now
        snapshot = self.metrics.snapshot()
        snapshot["weights"] = self.weights_path
        snapshot["device"] = getattr(self.detector, "device", "unknown") if self.detector else "n/a"
        # 把后端信息一并上报，方便在前端确认现场到底跑的是哪个框架、
        # 哪个执行提供者、多少个线程 —— 部署验收时必须能看清这些
        if self.detector is not None and hasattr(self.detector, "describe"):
            try:
                snapshot["backend_info"] = self.detector.describe()
            except Exception:  # noqa: BLE001
                pass
        # 多模型任务清单（开了哪些、是否可用、各自 FPS）：前端任务面板就靠它
        if self.task_runner is not None:
            try:
                snapshot["tasks"] = self.task_runner.describe()
            except Exception:  # noqa: BLE001
                pass
        self.reporter.report_metrics(snapshot)

    def _pull_one(self, cam_info, stop_event):
        current_status = None

        def sync_status(status):
            nonlocal current_status
            if current_status != status:
                if self._sync_camera(cam_info, status):
                    current_status = status

        # 每路摄像头独立的告警状态机
        state = {
            "sleeping_gate": DurationAlarmGate(
                threshold_seconds=self.sleeping_threshold,
                cooldown_seconds=self.alarm_cooldown,
            ),
            # 睡岗的第二道门限：头部持续静止
            "stillness": StillnessTracker(
                motion_threshold=self.still_motion_threshold,
                still_seconds=self.still_threshold,
            ),
            "offduty": OffDutyRegionDetector(
                roi=cam_info.get("roi"),
                threshold_seconds=self.offduty_threshold,
                cooldown_seconds=self.alarm_cooldown,
            ),
            # 各类告警各自的上次触发时间，用于冷却控制
            "last_alarm_at": {},
            "alarm_type": None,
        }
        # 25fps 读帧，只按目标帧率抽一部分送进模型
        detect_interval = 1.0 / self.detect_fps if self.detect_fps > 0 else 0.25
        last_detect_at = 0.0

        sync_status("offline")
        while not stop_event.is_set():
            rtsp_url = self._build_rtsp_url(cam_info)
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                sync_status("offline")
                # 每 3 秒重试一次，但日志节流到 30 秒一条，
                # 否则一个坏掉的摄像头就能把日志刷满
                self._warn_throttled(
                    f"{cam_info['camera_id']}:rtsp",
                    f"无法打开摄像头 {cam_info['name']} 的 RTSP 流，3 秒后重试",
                )
                time.sleep(3)
                continue

            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    sync_status("offline")
                    self._warn_throttled(
                        f"{cam_info['camera_id']}:read",
                        f"无法读取摄像头 {cam_info['name']} 的帧，准备重连",
                    )
                    break

                sync_status("online")

                # 按目标帧率抽帧推理：25fps 读帧，只挑其中一部分送进模型
                now = time.time()
                if now - last_detect_at >= detect_interval:
                    last_detect_at = now
                    self._process_frame(cam_info, frame, state)

                if self.show_preview:
                    cv2.imshow(cam_info["name"], frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stop_event.set()
                        break

            cap.release()
            if stop_event.is_set():
                break
            time.sleep(3)

        if self.show_preview:
            cv2.destroyAllWindows()

    def pull_streams(self):
        stop_event = threading.Event()
        threads = []
        pusher_threads = []

        self._log(f"AI 服务已启动，监控 {len(self.camera_list)} 路摄像头")
        self._log(
            f"配置：推理={'开' if self.detect_enabled else '关'} "
            f"{self.detect_fps}fps | 睡岗阈值={self.sleeping_threshold:.0f}s | "
            f"离岗阈值={self.offduty_threshold:.0f}s | 截图入库={'开' if self.snapshot_enabled else '关'}"
        )
        self._log(f"权重：{self.weights_path}")
        self._log("按 Ctrl+C 停止服务")

        # 推流耗时监测：轮询 ZLMediaKit，测出每一路流"何时真正可播放"
        monitor = StreamMetricsMonitor(
            registry=self.metrics,
            camera_ids=[item["camera_id"] for item in self.camera_list],
            zlm_url=os.getenv("ZLMEDIAKIT_URL", "http://127.0.0.1:8080"),
            secret=os.getenv("ZLMEDIAKIT_SECRET", "industrial-zlm-secret-2026"),
        )
        monitor.start()

        # 先预热模型，再启动摄像头线程。
        # 第一次推理包含 CUDA 上下文初始化、显存分配、计算图优化，实测可达 1 秒以上。
        # 如果放进线程里，5 路会同时抢推理锁，先拿到的把其他几路一起拖住，
        # 导致每一路的首帧都出现 700~1200ms 的尖峰（指标里能明显看到）。
        # 在这里先跑一次，把这次性开销提前消化掉，首帧就干净了。
        detector = self._get_detector()
        if detector is not None:
            # 打印一份"推理后端清单"。部署验收时必须能一眼看清实际跑的是什么，
            # 而不是只看到"启动成功" —— 曾出现过"请求 CUDA 但静默跑了 CPU"的情况。
            try:
                info = detector.describe()
            except Exception:  # noqa: BLE001
                info = {}
            self._log("-------------- 推理后端 --------------")
            self._log(f"  框架      : {info.get('backend', 'unknown')}")
            self._log(f"  模型文件  : {self.weights_path}")
            if info.get("backend") == "onnxruntime":
                self._log(f"  ORT 版本  : {info.get('onnxruntime_version')}")
                self._log(f"  请求提供者: {info.get('requested_providers')}")
                self._log(f"  实际提供者: {info.get('active_providers')}")
                self._log(f"  线程数    : {info.get('num_threads')}")
            else:
                self._log(f"  torch 版本: {info.get('torch_version')}")
                self._log(f"  推理设备  : {info.get('device')}（cuda可用={info.get('cuda_available')}）")
            self._log(f"  输入尺寸  : {info.get('imgsz')}  置信度阈值: {self.yolo_conf}")
            self._log(f"  NMS IoU   : {info.get('iou_threshold', self.yolo_iou)}")
            if info.get("kpt_shape"):
                # 关键点个数必须能一眼看到：7 点模型与 17 点模型的索引不通用，
                # 装错不会报错，但腰/膝标签会静默丢失
                self._log(
                    f"  关键点    : {info.get('kpt_shape')}（输出 {info.get('output_channels')} 通道）"
                )
            self._log("-------------------------------------")

            try:
                warmup_start = time.time()
                detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
                self._log(f"模型预热完成，耗时 {time.time() - warmup_start:.2f}s（一次性开销，已提前消化）")
            except Exception as error:  # noqa: BLE001 - 预热失败不应阻止服务启动
                self._log(f"模型预热失败（不影响启动）: {error}")

            # 预标注服务：标注页点"AI 预标注"时由后端转发到这里。
            # 与实时推理共用同一个 detector 实例，不额外占内存/显存。
            prelabel_port = int(os.getenv("PRELABEL_PORT", "8010"))
            if prelabel_port > 0:
                try:
                    from prelabel import start_prelabel_server

                    start_prelabel_server(detector, port=prelabel_port, log=self._log)
                except OSError as error:
                    # 端口被占（常见于上一个进程还没退干净）不应让 AI 服务起不来。
                    # 预标注只是提效手段，标注页会自动降级为纯手工标注。
                    self._log(f"预标注服务启动失败（端口 {prelabel_port}）: {error}")

        for cam_info in self.camera_list:
            thread = threading.Thread(target=self._pull_one, args=(cam_info, stop_event), daemon=True)
            thread.start()
            threads.append(thread)

            pusher = StreamPusher(
                cam_info["camera_id"],
                self._build_rtsp_url(cam_info),
                stop_event,
                metrics=self.metrics.camera(cam_info["camera_id"]),
            )
            pusher_thread = threading.Thread(target=pusher.run, daemon=True)
            pusher_thread.start()
            pusher_threads.append(pusher_thread)

        try:
            stop_event.wait()
        except KeyboardInterrupt:
            stop_event.set()
            monitor.stop()
            for thread in threads:
                thread.join(timeout=2)
            for thread in pusher_threads:
                thread.join(timeout=2)

        return threads


if __name__ == "__main__":
    StreamPuller().pull_streams()
