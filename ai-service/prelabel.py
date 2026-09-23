"""AI 预标注 HTTP 服务（零新增依赖）。

============================================================================
为什么需要它
============================================================================
姿态标注要对每个人标 K 个关键点，纯手工一帧要一分钟以上，标几百帧不现实。
让现成的姿态模型先给出初值，人只拖偏掉的那两三个点，一帧降到 5~10 秒 ——
这是"标注量能上到几百帧"的关键前提。

============================================================================
设计取舍
============================================================================
1. **用 stdlib http.server 而不是 FastAPI**
   ai-service 的依赖刻意保持最小（opencv + onnxruntime + numpy），
   部署到工控机时不希望为了一个本地接口再引入 web 框架。
   预标注的并发量约等于标注员的手速，http.server 完全够。

2. **跑在 stream_puller 进程内（守护线程），而不是独立进程**
   模型已经在这个进程里加载好了。再起一个进程等于再占一份内存
   （GPU 上还要再占显存），并且要重新付一次加载耗时。

3. **串行化**：detector 实例被多路摄像头线程共享，再叠加标注请求会互相争抢。
   这里用一把锁把预标注请求排成队 —— 标注是人在点的，串行不会有体感差异，
   但能避免和实时推理互相拖慢导致指标出现尖峰。

4. 只在回环地址上监听（默认 127.0.0.1）：它是给同机后端调用的内部接口，
   不对外暴露，避免被局域网内其他机器白嫖算力。
"""

from __future__ import annotations

import base64
import binascii
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np

# 与 detector 的共享实例之间做串行化，避免预标注和实时推理互相干扰
_prelabel_lock = threading.Lock()

# 单张图上限 16MB（base64 后约 21MB）：一张 1080p JPEG 通常 200~600KB，
# 给足余量同时防止一次请求把内存打爆
MAX_BASE64_LENGTH = 21 * 1024 * 1024


def _decode_image(image_base64: str) -> Optional[np.ndarray]:
    text = image_base64 or ""
    if "," in text and text.strip().startswith("data:"):
        text = text.split(",", 1)[1]
    if len(text) > MAX_BASE64_LENGTH:
        raise ValueError(f"图片过大（base64 长度 {len(text)}），上限 {MAX_BASE64_LENGTH}")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"base64 解码失败: {error}") from error
    if not raw:
        raise ValueError("图片内容为空")
    buffer = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("不是有效的图片（cv2.imdecode 返回空）")
    return frame


def build_prelabel_payload(detector, frame: np.ndarray, conf: float) -> Dict[str, Any]:
    """对单帧做姿态推理，整理成后端/前端好用的结构。"""
    started = time.perf_counter()
    # 临时调低/调高置信度阈值会影响共享实例，因此按需恢复原值
    original_conf = getattr(detector, "confidence_threshold", None)
    if original_conf is not None:
        detector.confidence_threshold = conf
    try:
        with _prelabel_lock:
            detections = detector.detect(frame)
    finally:
        if original_conf is not None:
            detector.confidence_threshold = original_conf

    persons = []
    for item in detections:
        keypoints = item.get("keypoints")
        if not keypoints:
            continue
        persons.append(
            {
                "label": item.get("label", "person"),
                "score": round(float(item.get("confidence", 0.0)), 4),
                "bbox": [round(float(value), 6) for value in item["bbox"]],
                # 保持后端模型自己的关键点顺序（本项目用 COCO 17 点模型）
                "keypoints": [
                    [round(float(point[0]), 6), round(float(point[1]), 6), round(float(point[2]), 4)]
                    for point in keypoints
                ],
            }
        )
    # 置信度从高到低：前端按顺序创建实例时，最可信的人排在前面
    persons.sort(key=lambda item: item["score"], reverse=True)
    return {
        "ok": True,
        "model_kpt_count": _detector_kpt_count(detector),
        "persons": persons,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _detector_kpt_count(detector) -> int:
    """从 detector 上问出关键点个数（ONNX 后端有明确属性；PyTorch 后端靠 describe）。"""
    count = getattr(detector, "keypoint_count", None)
    if count:
        return int(count)
    try:
        shape = detector.describe().get("kpt_shape")
        if shape:
            return int(shape[0])
    except Exception:  # noqa: BLE001 - 拿不到就算了，只是提示信息
        pass
    return 0


def start_prelabel_server(
    detector,
    port: int = 8010,
    host: str = "127.0.0.1",
    log: Optional[Callable[[str], None]] = None,
) -> Optional[ThreadingHTTPServer]:
    """在守护线程里启动预标注服务。返回 server 实例（供测试关闭）。"""
    logger = log or (lambda message: print(message, flush=True))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003 - 覆盖父类以接入统一日志
            # 不打印访问日志：标注时每次点击都会产生请求，会把有用的日志冲掉
            return

        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - 父类接口名
            if self.path.rstrip("/") in ("/health", ""):
                self._send(
                    200,
                    {
                        "ok": True,
                        "service": "prelabel",
                        "model_kpt_count": _detector_kpt_count(detector),
                    },
                )
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):  # noqa: N802 - 父类接口名
            if self.path.rstrip("/") != "/prelabel":
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send(400, {"ok": False, "error": "Content-Length 不合法"})
                return
            if length <= 0 or length > MAX_BASE64_LENGTH + 1024:
                self._send(400, {"ok": False, "error": "请求体为空或过大"})
                return

            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as error:
                self._send(400, {"ok": False, "error": f"JSON 解析失败: {error}"})
                return

            try:
                frame = _decode_image(payload.get("image_base64", ""))
                conf = float(payload.get("conf") or 0.35)
                result = build_prelabel_payload(detector, frame, conf)
            except ValueError as error:
                self._send(422, {"ok": False, "error": str(error)})
                return
            except Exception as error:  # noqa: BLE001 - 任何异常都返回 JSON，别让前端看到裸连接断开
                self._send(500, {"ok": False, "error": f"推理失败: {error}"})
                return
            self._send(200, result)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="prelabel-server", daemon=True)
    thread.start()
    logger(f"预标注服务已启动: http://{host}:{port}/prelabel（供标注页调用）")
    return server
