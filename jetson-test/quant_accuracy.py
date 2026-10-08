"""量化模型测试台 —— 精度对比：量化模型 vs fp32 基线。

============================================================================
「精度的降低」到底怎么测才对
============================================================================
三个必须遵守的口径（本项目既有结论，直接沿用）：

1. **必须用冻结的同一批图片比**。在实时流上比两个模型是无效的（画面在变、
   人在走动）——那测的是场景变化，不是量化误差。所以这里只跑静态图，
   并且两个模型用的是**逐像素相同**的 letterbox 预处理。

2. **目标必须用 IoU 配对**，不能按 x 坐标排序配对（会把画面里的两个人错配，
   算出来的误差纯属噪声）。

3. **验收标准是「决策等价」，不是「像素相等」**。导出/量化必然带来坐标漂移
   （实测 ONNX 导出就有框 Δ8.7px、关键点 Δ26.5px 的漂移）。所以核心指标是：
        posture_agree —— 同一帧上「姿态标签」是否一致
        sleep_agree   —— 睡岗判定（项目真正会用来报警的那个结论）是否一致
   OKS / 关键点误差用来量化「漂移有多大」，但它们不是通过与否的判据。

指标说明：
    oks50        —— COCO 标准 OKS ≥ 0.5 的配对占比（姿态领域的通用精度指标）
    kpt_l2_norm  —— 关键点平均欧氏误差 / 检测框对角线（尺度无关，越小越好）
    iou_mean     —— 配对目标的框平均 IoU
    det_match    —— 基线检出的人有多少被量化模型同样检出（配对率）
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from _paths import AI_SERVICE_DIR, CHANGE_DIR, PROJECT_ROOT

# 必须能 import 到项目的 detector（决策口径要与线上一致）
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

# YOLO 官方 letterbox 填充值（与 onnx_backend.py / ultralytics 对齐）
LETTERBOX_PAD_VALUE = 114
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# COCO 17 关键点的 OKS 标准差（COCO 官方值，索引与本项目一致）
COCO_SIGMAS = np.array([
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
])


# ===========================================================================
# 检测结果与预处理（与项目 onnx_backend.py 逐行对齐）
# ===========================================================================
@dataclass
class Detection:
    bbox: np.ndarray                                  # 归一化 xyxy
    score: float
    kpts: Optional[np.ndarray] = None                 # (K, 3) 归一化 x,y,conf
    posture: str = ""

    def pixel_bbox(self, width: int, height: int) -> np.ndarray:
        return np.array([
            self.bbox[0] * width, self.bbox[1] * height,
            self.bbox[2] * width, self.bbox[3] * height,
        ])

    def pixel_kpts(self, width: int, height: int) -> np.ndarray:
        if self.kpts is None:
            return np.zeros((0, 3))
        scaled = self.kpts.copy()
        scaled[:, 0] *= width
        scaled[:, 1] *= height
        return scaled


def letterbox(frame: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
    """等比缩放 + 填充到 imgsz×imgsz（与 onnx_backend._letterbox 完全一致）。

    直接 resize 会改变长宽比，关键点的几何关系（肩宽、头肩相对位置）会失真 ——
    而睡岗判定正是靠这些比例，所以这里必须 letterbox。
    """
    import cv2

    height, width = frame.shape[:2]
    scale = min(imgsz / width, imgsz / height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w, pad_h = imgsz - new_w, imgsz - new_h
    left, top = pad_w // 2, pad_h // 2
    right, bottom = pad_w - left, pad_h - top
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(LETTERBOX_PAD_VALUE,) * 3)
    return canvas, scale, left, top


def preprocess(frame: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
    """BGR → RGB，/255，HWC→CHW，加 batch 维（与 onnx_backend._preprocess 一致）。"""
    import cv2

    canvas, scale, pad_left, pad_top = letterbox(frame, imgsz)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    return np.ascontiguousarray(blob[None]), scale, pad_left, pad_top


def decode_pose_output(output: np.ndarray, scale: float, pad_left: int, pad_top: int,
                       width: int, height: int, *, conf: float, iou: float,
                       kpt_count: int) -> List[Detection]:
    """把 [1, 5+3K, A] 解成归一化检测框 + 关键点（与 onnx_backend._decode 一致）。"""
    import cv2

    predictions = np.asarray(output, dtype=np.float32)[0]
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.transpose(1, 0)
    if predictions.shape[1] < 5:
        return []

    confidences = predictions[:, 4]
    mask = confidences >= conf
    if not np.any(mask):
        return []
    predictions = predictions[mask]
    confidences = confidences[mask]

    cx, cy, bw, bh = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
    x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
    boxes_for_nms = np.stack([x1, y1, bw, bh], axis=1).tolist()
    keep = cv2.dnn.NMSBoxes(boxes_for_nms, confidences.tolist(), conf, iou)
    if len(keep) == 0:
        return []
    keep = np.array(keep).flatten()

    keypoints_all = None
    if kpt_count > 0 and predictions.shape[1] >= 5 + 3 * kpt_count:
        keypoints_all = predictions[:, 5:5 + 3 * kpt_count].reshape(-1, kpt_count, 3)

    results: List[Detection] = []
    for index in keep:
        px1 = float(np.clip((x1[index] - pad_left) / scale, 0, width))
        py1 = float(np.clip((y1[index] - pad_top) / scale, 0, height))
        px2 = float(np.clip((x2[index] - pad_left) / scale, 0, width))
        py2 = float(np.clip((y2[index] - pad_top) / scale, 0, height))

        keypoints = None
        if keypoints_all is not None:
            raw = keypoints_all[index]
            keypoints = np.array([
                [
                    float(np.clip((point[0] - pad_left) / scale / width, 0.0, 1.0)),
                    float(np.clip((point[1] - pad_top) / scale / height, 0.0, 1.0)),
                    float(point[2]),
                ]
                for point in raw
            ])
        results.append(Detection(
            bbox=np.array([px1 / width, py1 / height, px2 / width, py2 / height]),
            score=float(confidences[index]),
            kpts=keypoints,
        ))
    return results


def _annotate_posture(detections: Iterable[Detection]) -> None:
    """填上项目自己的姿态标签（保证决策口径与线上一致）。"""
    from detector import classify_posture

    for detection in detections:
        keypoints = detection.kpts.tolist() if detection.kpts is not None else None
        detection.posture = classify_posture(keypoints, detection.bbox.tolist())


# ===========================================================================
# 三种执行器：同一份 decode/预处理，只是「怎么算」不同
# ===========================================================================
class Runner:
    label = "runner"

    def detect(self, frame: np.ndarray) -> List[Detection]:  # pragma: no cover - 接口
        raise NotImplementedError

    def close(self) -> None:
        pass


class OnnxRunner(Runner):
    """onnxruntime：fp32 / fp16 / INT8 ONNX 都走这里。"""

    def __init__(self, path: Path, *, imgsz: int = 640, threads: int = 4,
                 providers: Optional[Sequence[str]] = None, kpt_count: int = 17,
                 conf: float = 0.35, iou: float = 0.70) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), options,
                                            providers=list(providers) if providers else None)
        self.input = self.session.get_inputs()[0]
        self.output_names = [item.name for item in self.session.get_outputs()]
        # 输入 dtype 由模型决定：fp16 ONNX 就是 float16，喂 float32 会直接报错
        self.input_dtype = np.float16 if "float16" in self.input.type else np.float32
        self.imgsz, self.kpt_count, self.conf, self.iou = imgsz, kpt_count, conf, iou
        self.label = f"onnxruntime[{','.join(self.session.get_providers())}]"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        height, width = frame.shape[:2]
        blob, scale, pad_left, pad_top = preprocess(frame, self.imgsz)
        output = self.session.run(self.output_names, {self.input.name: blob.astype(self.input_dtype)})[0]
        detections = decode_pose_output(output, scale, pad_left, pad_top, width, height,
                                        conf=self.conf, iou=self.iou, kpt_count=self.kpt_count)
        _annotate_posture(detections)
        return detections


class EngineRunner(Runner):
    """TensorRT 引擎：没法用 python 跑（版本不匹配），改用 trtexec。

    做法：把预处理好的张量写成二进制 blob → trtexec --loadInputs 读进去 →
    --exportOutput 把输出张量写成 JSON → 读回来走同一套解码。
    每张图约 1.5 秒（进程启动开销），所以引擎的精度评测建议只跑十几张。
    """

    def __init__(self, path: Path, *, imgsz: int = 640, kpt_count: int = 17,
                 input_dtype: str = "float32", conf: float = 0.35, iou: float = 0.70,
                 trtexec: str = "", input_name: str = "images",
                 workdir: Optional[Path] = None) -> None:
        from quant_speed import find_trtexec

        self.path = Path(path)
        self.imgsz, self.kpt_count, self.conf, self.iou = imgsz, kpt_count, conf, iou
        self.input_dtype = np.float16 if input_dtype == "float16" else np.float32
        # 留空则自动探测：开发机 /usr/bin，Jetson /usr/src/tensorrt/bin
        self.trtexec = trtexec or find_trtexec()
        self.input_name = input_name
        self.workdir = Path(workdir or (CHANGE_DIR / "experiments" / "quant_cache"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.label = "tensorrt/trtexec"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        height, width = frame.shape[:2]
        blob, scale, pad_left, pad_top = preprocess(frame, self.imgsz)
        with tempfile.TemporaryDirectory() as tmp:
            blob_path = Path(tmp) / "in.bin"
            out_path = Path(tmp) / "out.json"
            blob.astype(self.input_dtype).tofile(blob_path)
            command = [
                self.trtexec,
                f"--loadEngine={self.path}",
                f"--loadInputs={self.input_name}:{blob_path}",
                f"--exportOutput={out_path}",
                "--iterations=1",
            ]
            process = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
            if not out_path.exists():
                tail = "\n".join((process.stdout + process.stderr).strip().splitlines()[-6:])
                raise RuntimeError(
                    f"trtexec 没能导出引擎输出（--exportOutput 在旧版 TRT 上可能写作 --dumpOutput）：{tail}")
            payload = json.loads(out_path.read_text(encoding="utf-8"))

        entry = payload[0] if isinstance(payload, list) else payload
        values = np.asarray(entry["values"], dtype=np.float32)
        shape = [int(part) for part in str(entry["dimensions"]).split("x")]
        output = values.reshape(shape)                      # [1, 5+3K, A]

        detections = decode_pose_output(output, scale, pad_left, pad_top, width, height,
                                        conf=self.conf, iou=self.iou, kpt_count=self.kpt_count)
        _annotate_posture(detections)
        return detections


class TorchRunner(Runner):
    """原始 .pt：交给 ultralytics（含它自己的前后处理），只作参照。"""

    def __init__(self, path: Path, *, imgsz: int = 640, conf: float = 0.35,
                 iou: float = 0.70, device: str = "") -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device
        self.label = "ultralytics/pytorch"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    verbose=False, device=self.device or None)[0]
        detections: List[Detection] = []
        if result.boxes is None or not len(result.boxes):
            return detections
        boxes = result.boxes.xyxyn.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        keypoints = None
        if getattr(result, "keypoints", None) is not None and result.keypoints.xyn is not None:
            xy = result.keypoints.xyn.cpu().numpy()
            conf = result.keypoints.conf
            conf = conf.cpu().numpy()[..., None] if conf is not None else np.ones(xy.shape[:2] + (1,))
            keypoints = np.concatenate([xy, conf], axis=-1)
        for index, box in enumerate(boxes):
            detections.append(Detection(
                bbox=np.asarray(box, dtype=np.float64),
                score=float(scores[index]),
                kpts=keypoints[index] if keypoints is not None else None,
            ))
        _annotate_posture(detections)
        return detections


def build_runner(target, *, imgsz: int = 640, threads: int = 4, conf: float = 0.35,
                 iou: float = 0.70, providers: Optional[Sequence[str]] = None) -> Runner:
    """按 target 的类型造执行器（可扩展到新类型就在这里加一个分支）。"""
    path = target.resolve()
    kpt_count = target.kpt_count() or 17
    if target.kind == "onnx":
        return OnnxRunner(path, imgsz=imgsz, threads=threads, providers=providers,
                          kpt_count=kpt_count, conf=conf, iou=iou)
    if target.kind == "engine":
        from quant_speed import engine_io_info
        from quant_metrics import engine_input_dtype_name

        io_info = engine_io_info(path)
        dtype = engine_input_dtype_name(io_info) or ("float16" if target.precision == "fp16" else "float32")
        return EngineRunner(path, imgsz=imgsz, kpt_count=kpt_count, input_dtype=dtype,
                            conf=conf, iou=iou)
    if target.kind == "pytorch":
        return TorchRunner(path, imgsz=imgsz, conf=conf, iou=iou)
    raise ValueError(f"未知目标类型 {target.kind}")


# ===========================================================================
# 配对与指标
# ===========================================================================
def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections(reference: Sequence[Detection], candidate: Sequence[Detection],
                     iou_threshold: float = 0.5) -> List[Tuple[int, int, float]]:
    """按置信度从高到低做贪心 IoU 配对。

    为什么不能按 x 坐标排序配：画面里两个人左右顺序与模型无关，
    一旦错配，算出来的「精度下降」全是噪声（本项目踩过）。
    """
    pairs: List[Tuple[int, int, float]] = []
    taken = set()
    order = sorted(range(len(reference)), key=lambda i: -reference[i].score)
    for index in order:
        best, best_iou = None, iou_threshold
        for other in range(len(candidate)):
            if other in taken:
                continue
            value = iou_xyxy(reference[index].bbox, candidate[other].bbox)
            if value > best_iou:
                best, best_iou = other, value
        if best is not None:
            taken.add(best)
            pairs.append((index, best, best_iou))
    return pairs


def oks(reference: np.ndarray, candidate: np.ndarray, bbox: np.ndarray) -> Optional[float]:
    """标准 COCO OKS（像素坐标）。"""
    if reference is None or candidate is None:
        return None
    count = min(len(reference), len(candidate))
    if count == 0:
        return None
    sigmas = COCO_SIGMAS[:count]
    dx = reference[:count, 0] - candidate[:count, 0]
    dy = reference[:count, 1] - candidate[:count, 1]
    area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1.0)
    vars_ = (sigmas * 2) ** 2
    e = (dx ** 2 + dy ** 2) / (vars_ * area * 2 + 1e-9)
    return float(np.mean(np.exp(-e)))


def keypoint_error(reference: np.ndarray, candidate: np.ndarray, bbox: np.ndarray) -> Optional[float]:
    """关键点平均欧氏误差 / 框对角线（尺度无关）。"""
    if reference is None or candidate is None:
        return None
    count = min(len(reference), len(candidate))
    if count == 0:
        return None
    diagonal = float(np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    if diagonal <= 0:
        return None
    distances = np.hypot(reference[:count, 0] - candidate[:count, 0],
                         reference[:count, 1] - candidate[:count, 1])
    return float(np.mean(distances) / diagonal)


def _sleeping_flag(detection: Detection) -> Optional[bool]:
    """用项目自己的睡岗规则判定（线上真正会用来报警的结论）。"""
    if detection.kpts is None:
        return None

    from detector import evaluate_sleeping_posture

    return bool(evaluate_sleeping_posture(detection.kpts.tolist())[0])


# ===========================================================================
# 评测主流程
# ===========================================================================
@dataclass
class AccuracyResult:
    frames: int = 0
    reference_dets: int = 0
    candidate_dets: int = 0
    matched: int = 0
    iou_values: List[float] = field(default_factory=list)
    oks_values: List[float] = field(default_factory=list)
    kpt_errors: List[float] = field(default_factory=list)
    posture_pairs: int = 0
    posture_agree: int = 0
    sleep_pairs: int = 0
    sleep_agree: int = 0
    worst: List[Tuple[float, str]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        def mean(values: Sequence[float]) -> Optional[float]:
            return round(float(np.mean(values)), 4) if len(values) else None

        return {
            "frames": self.frames,
            "det_reference": self.reference_dets,
            "det_candidate": self.candidate_dets,
            "det_match_rate": (round(self.matched / self.reference_dets, 4)
                               if self.reference_dets else None),
            "det_count_ratio": (round(self.candidate_dets / self.reference_dets, 4)
                                if self.reference_dets else None),
            "iou_mean": mean(self.iou_values),
            "oks_mean": mean(self.oks_values),
            "oks50": (round(float(np.mean([v >= 0.5 for v in self.oks_values])), 4)
                      if self.oks_values else None),
            "kpt_l2_norm": mean(self.kpt_errors),
            "posture_pairs": self.posture_pairs,
            "posture_agree": (round(self.posture_agree / self.posture_pairs, 4)
                              if self.posture_pairs else None),
            "sleep_pairs": self.sleep_pairs,
            "sleep_agree": (round(self.sleep_agree / self.sleep_pairs, 4)
                            if self.sleep_pairs else None),
            "accuracy_error": "; ".join(self.errors[:3]),
        }


def list_images(directory: Path, limit: int = 30, start: int = 0) -> List[Path]:
    if not directory or not Path(directory).is_dir():
        return []
    images = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if start:
        images = images[start:]
    return images[:limit] if limit else images


def evaluate(reference_runner: Runner, candidate_runner: Runner, images: Sequence[Path],
             *, max_worst: int = 5, verbose: bool = True) -> AccuracyResult:
    """在冻结的同一批图上对比两个模型（参考通常是 fp32 基线）。"""
    import cv2

    result = AccuracyResult()
    for position, image_path in enumerate(images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            result.errors.append(f"读不出来: {image_path.name}")
            continue
        height, width = frame.shape[:2]
        try:
            reference = reference_runner.detect(frame)
            candidate = candidate_runner.detect(frame)
        except Exception as error:  # noqa: BLE001 - 单张失败不该中断整轮评测
            result.errors.append(f"{image_path.name}: {type(error).__name__}: {error}")
            continue
        if position == 0:
            # 先跑一张确认两边都能出结果，否则后面拿到的都是 0 vs 0 的假数据
            if verbose:
                print(f"    首张自检：基线检出 {len(reference)} 人，被测模型检出 {len(candidate)} 人")
                print(f"    执行口径：{reference_runner.label} vs {candidate_runner.label}")

        result.frames += 1
        result.reference_dets += len(reference)
        result.candidate_dets += len(candidate)

        for ref_index, cand_index, iou_value in match_detections(reference, candidate):
            ref_det, cand_det = reference[ref_index], candidate[cand_index]
            result.matched += 1
            result.iou_values.append(iou_value)
            if ref_det.kpts is not None and cand_det.kpts is not None:
                box_px = ref_det.pixel_bbox(width, height)
                value = oks(ref_det.pixel_kpts(width, height), cand_det.pixel_kpts(width, height), box_px)
                if value is not None:
                    result.oks_values.append(value)
                error = keypoint_error(ref_det.pixel_kpts(width, height),
                                       cand_det.pixel_kpts(width, height), box_px)
                if error is not None:
                    result.kpt_errors.append(error)
                    result.worst.append((round(error, 4), image_path.name))
            result.posture_pairs += 1
            if ref_det.posture == cand_det.posture:
                result.posture_agree += 1
            ref_sleep, cand_sleep = _sleeping_flag(ref_det), _sleeping_flag(cand_det)
            if ref_sleep is not None and cand_sleep is not None:
                result.sleep_pairs += 1
                if ref_sleep == cand_sleep:
                    result.sleep_agree += 1
        if verbose and (position + 1) % 10 == 0:
            print(f"    已评测 {position + 1}/{len(images)} 张")
    result.worst.sort(reverse=True)
    result.worst = result.worst[:max_worst]
    return result


def report_accuracy(name: str, metrics: Dict) -> List[str]:
    lines = [f"[{name}] 精度（vs fp32 基线，同一批冻结图片）"]
    if metrics.get("accuracy_error"):
        lines.append(f"  ⚠️ {metrics['accuracy_error']}")
    lines.append(
        f"  评测 : {metrics.get('frames')} 张 | 基线检出 {metrics.get('det_reference')} 人"
        f" / 被测检出 {metrics.get('det_candidate')} 人"
        f" | 配对率 {_pct(metrics.get('det_match_rate'))}"
        f" | 人数比 {metrics.get('det_count_ratio')}"
    )
    lines.append(
        f"  关键点: OKS 均值 {metrics.get('oks_mean')} | OKS@0.5 {_pct(metrics.get('oks50'))}"
        f" | 归一化平均误差 {metrics.get('kpt_l2_norm')}"
    )
    lines.append(
        f"  框    : 平均 IoU {metrics.get('iou_mean')}"
    )
    lines.append(
        f"  决策 : 姿态标签一致 {_pct(metrics.get('posture_agree'))}"
        f"（{metrics.get('posture_pairs')} 对）"
        f" | 睡岗判定一致 {_pct(metrics.get('sleep_agree'))}（{metrics.get('sleep_pairs')} 对）"
    )
    return lines


def _pct(value) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.2f}%"


# ===========================================================================
# 自检：证明本模块的解码与项目后端一致
# ===========================================================================
def verify_decoder_against_project(onnx_path: Path, images: Sequence[Path], *, imgsz: int = 640,
                                   threads: int = 4, conf: float = 0.35, iou: float = 0.70,
                                   kpt_count: int = 17, verbose: bool = True) -> Dict:
    """拿项目自己的 OnnxPoseBackend 与本模块的 Runner 逐张比对。

    为什么值得做：本模块为了支持 fp16 INT8/引擎，自己实现了一份解码。
    如果这份解码和线上后端不一致，那么"精度下降 0.3%"这类结论就是假的。
    这里用同一批图、同一份模型，比检出数量与框坐标，给出可验证的一致性证据。
    """
    import cv2

    from detector import create_detector

    detector = create_detector(weights=str(onnx_path), backend="onnx", num_threads=threads,
                              imgsz=imgsz, kpt_shape=(kpt_count, 3))
    runner = OnnxRunner(onnx_path, imgsz=imgsz, threads=threads, kpt_count=kpt_count,
                        conf=conf, iou=iou)

    record: Dict = {"frames": 0, "count_same": 0, "max_bbox_px": 0.0, "max_kpt_px": 0.0}
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        project_dets = detector.detect(frame)
        mine = runner.detect(frame)
        record["frames"] += 1
        if len(project_dets) == len(mine):
            record["count_same"] += 1
        if len(project_dets) != len(mine):
            continue
        reference = [
            Detection(bbox=np.array(item["bbox"]), score=item["confidence"],
                      kpts=np.array(item["keypoints"]) if item.get("keypoints") else None)
            for item in project_dets
        ]
        for ref_index, cand_index, _ in match_detections(reference, mine):
            project_bbox = np.array(project_dets[ref_index]["bbox"]) * [width, height, width, height]
            mine_bbox = mine[cand_index].pixel_bbox(width, height)
            record["max_bbox_px"] = max(record["max_bbox_px"],
                                        float(np.abs(project_bbox - mine_bbox).max()))
            project_kpts = project_dets[ref_index].get("keypoints")
            if project_kpts and mine[cand_index].kpts is not None:
                a = np.array(project_kpts)[:, :2] * [width, height]
                b = mine[cand_index].kpts[:, :2] * [width, height]
                record["max_kpt_px"] = max(record["max_kpt_px"], float(np.abs(a - b).max()))

    record["max_bbox_px"] = round(record["max_bbox_px"], 4)
    record["max_kpt_px"] = round(record["max_kpt_px"], 4)
    record["consistent"] = (record["frames"] > 0
                            and record["count_same"] == record["frames"]
                            and record["max_bbox_px"] < 1e-6)
    if verbose:
        print(
            f"    解码一致性自检：{record['count_same']}/{record['frames']} 张检出数相同，"
            f"框最大偏差 {record['max_bbox_px']} px，关键点最大偏差 {record['max_kpt_px']} px"
            f" → {'✅ 与项目后端一致' if record['consistent'] else '⚠️ 存在偏差'}"
        )
    return record
