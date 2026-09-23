"""AI 预标注：调用 ai-service 的姿态模型，为冻结帧生成可编辑的关键点初值。

为什么必须做预标注：
    姿态标注要对每个人标 K 个关键点。纯手工一帧要一分钟以上，标几百帧不现实；
    让模型先给出初值、人只拖偏掉的两三个点，一帧降到 5~10 秒。
    这是"标注量能上到几百帧"的前提。

设计要点：
    1. 走 HTTP 调 ai-service（服务端到服务端，不经浏览器）。模型只在 AI 服务
       进程里加载着；后端自己再加载一份会多占几百 MB，还要把
       onnxruntime / opencv 拖进后端依赖。
    2. AI 服务不可用时返回 available=False 而**不是抛错**：
       预标注只是提效手段，不该阻断手工标注。
    3. 模型输出的是 COCO 17 点，本项目方案可能只用 7 点，
       用 keypoint_schema 的 coco_index 按下标取子集（不重排）。
    4. 低置信度的点标成"未标/遮挡"而不是硬塞一个坐标：
       把模型瞎猜的点当成真值存下来，等于往训练集里注入噪声，
       而且这种噪声在训练日志里完全看不出来。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from app.config import settings
from app.keypoint_schema import (
    VISIBLE_LABELED,
    VISIBLE_NOT_LABELED,
    VISIBLE_OCCLUDED,
    current_schema,
)

# 预标注的置信度 → 关键点状态
CONF_LABELED = 0.50      # ≥ 该值：按"已标可见"预填
CONF_OCCLUDED = 0.30     # ≥ 该值：按"已标但遮挡"预填；更低则视为未标

# 预标注是同步请求，标注员在等。给一个不算长的超时，失败就让他手工标。
DEFAULT_TIMEOUT = 20.0


def _visible_from_conf(confidence: float) -> int:
    if confidence >= CONF_LABELED:
        return VISIBLE_LABELED
    if confidence >= CONF_OCCLUDED:
        return VISIBLE_OCCLUDED
    return VISIBLE_NOT_LABELED


class PrelabelService:
    def __init__(self, url: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT):
        self.url = (url or settings.PRELABEL_URL).rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------ 状态

    def health(self) -> Dict[str, Any]:
        """探测 AI 预标注服务是否可用。"""
        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.url}/health")
            if response.status_code != 200:
                return {"available": False, "message": f"AI 服务返回 {response.status_code}"}
            data = response.json()
            return {
                "available": bool(data.get("ok")),
                "model_kpt_count": int(data.get("model_kpt_count") or 0),
                "message": "",
            }
        except httpx.HTTPError as error:
            return {
                "available": False,
                "message": f"AI 服务不可用（{self.url}）：{error.__class__.__name__}",
            }

    # ------------------------------------------------------------------ 推理

    def prelabel(self, image_base64: str, conf: float = 0.35) -> Dict[str, Any]:
        schema = current_schema()
        coco_index: List[int] = schema["coco_index"]
        keypoint_count = schema["keypoint_count"]

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.url}/prelabel",
                    json={"image_base64": image_base64, "conf": conf},
                )
        except httpx.HTTPError as error:
            return {
                "available": False,
                "message": (
                    f"AI 预标注服务不可用（{self.url}），请手工标注。"
                    f"（{error.__class__.__name__}）"
                ),
                "model_kpt_count": 0,
                "persons": [],
            }

        if response.status_code != 200:
            detail = ""
            try:
                detail = response.json().get("error") or ""
            except ValueError:
                detail = response.text[:200]
            return {
                "available": False,
                "message": f"AI 预标注失败（HTTP {response.status_code}）：{detail}",
                "model_kpt_count": 0,
                "persons": [],
            }

        data = response.json()
        model_kpt_count = int(data.get("model_kpt_count") or 0)
        persons = data.get("persons") or []

        # 模型关键点个数与方案不一致时给出明确提示：
        # 索引含义不同，硬映射只会产生错位的关键点。
        if model_kpt_count and model_kpt_count < (max(coco_index) + 1):
            return {
                "available": False,
                "message": (
                    f"预标注模型只有 {model_kpt_count} 个关键点，"
                    f"而当前方案需要 COCO 索引到 {max(coco_index)}。"
                    f"请把 ANNOTATION_KPT_MODE 改成 pose{model_kpt_count}，或换用 17 点模型。"
                ),
                "model_kpt_count": model_kpt_count,
                "persons": [],
            }

        mapped: List[Dict[str, Any]] = []
        for person in persons:
            keypoints = person.get("keypoints") or []
            points: List[Dict[str, Any]] = []
            for coco_position in coco_index:
                if coco_position < len(keypoints):
                    x, y, point_conf = keypoints[coco_position][:3]
                else:
                    x, y, point_conf = 0.0, 0.0, 0.0
                points.append(
                    {
                        "x": float(x),
                        "y": float(y),
                        "visible": _visible_from_conf(float(point_conf)),
                    }
                )
            if len(points) != keypoint_count:  # pragma: no cover - 防御性检查
                continue
            bbox = person.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            mapped.append(
                {
                    "label": person.get("label") or "person",
                    "score": float(person.get("score") or 0.0),
                    "x1": float(bbox[0]),
                    "y1": float(bbox[1]),
                    "x2": float(bbox[2]),
                    "y2": float(bbox[3]),
                    "keypoints": points,
                }
            )

        message = ""
        if not mapped:
            message = "本帧没有检出可预标注的人（可能画面里没人，或置信度偏低）。"
        return {
            "available": True,
            "message": message,
            "model_kpt_count": model_kpt_count,
            "persons": mapped,
        }


def get_prelabel_service() -> PrelabelService:
    return PrelabelService()
