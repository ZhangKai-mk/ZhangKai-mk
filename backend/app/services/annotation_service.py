"""数据标注的业务逻辑 + YOLO 数据集导出。

安全与健壮性要点：
    1. 上传的字节绝不直接信任：复用 SnapshotService 的图片校验（base64 解码 →
       Pillow 校验 → 读真实宽高），避免两处各写一份校验逻辑而漏掉某一处。
    2. 标签必须在白名单内。一个拼错的标签会在 data.yaml 里静默多出一个类别，
       训练不报错，只是模型学不出来 —— 这类问题排查成本极高，所以在入口就拦掉。
    3. 关键点个数必须等于当前方案定义的 K。顺序即语义：
       第 3 个点就是"左耳"，个数对不上意味着语义整体错位，绝不能"能存就存"。
    4. 导出目录必须落在项目目录内（目录穿越防护）。
    5. 列表查询用 load_only 只取元数据列，绝不把 BLOB 拉进内存。
    6. 不改动已存在表的结构（给 annotation_frames 加列需要数据库迁移），
       新增的汇总字段（kpt_count）在查询时聚合回填。
"""

import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from sqlalchemy import distinct, func
from sqlalchemy.orm import Session, load_only

from app.config import PROJECT_ROOT, settings
from app.keypoint_schema import (
    VISIBLE_LABELED,
    VISIBLE_NOT_LABELED,
    VISIBLE_OCCLUDED,
    current_schema,
)
from app.models.annotation import AnnotationBox, AnnotationFrame, AnnotationKeypoint
from app.services.snapshot_service import SnapshotError, decode_and_validate_image

# 归一化坐标下的最小边长。比这更小的框几乎肯定是误拖出来的（1080p 上约 2px），
# 留着只会在训练集里制造噪声。
MIN_BOX_SIDE = 0.002

MIME_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}

# 关键点状态（VISIBLE_* 定义在 keypoint_schema.py，这里只做转出，保持唯一定义源）


class AnnotationError(Exception):
    """标注数据不合法。"""


def get_classes() -> List[str]:
    return list(settings.ANNOTATION_CLASSES)


def get_kpt_schema() -> Dict:
    """当前生效的姿态方案（7 点 / 17 点），前后端与导出共用同一份。"""
    return current_schema()


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def normalize_box(label: str, x1: float, y1: float, x2: float, y2: float):
    """把框规整成"左上/右下 + 0~1 范围内"。

    为什么要做这一步：用户从右下往左上拖框是常见操作，
    前端虽然会排序，但接口不能依赖调用方的自觉 —— 一旦存进 x1>x2 的框，
    导出的标签文件就是错的，而且没有报错，只有训练时效果变差。
    """
    label = (label or "").strip()
    if label not in get_classes():
        raise AnnotationError(f"未知类别 {label!r}，允许的类别：{', '.join(get_classes())}")

    left, right = sorted((_clamp01(float(x1)), _clamp01(float(x2))))
    top, bottom = sorted((_clamp01(float(y1)), _clamp01(float(y2))))
    if right - left < MIN_BOX_SIDE or bottom - top < MIN_BOX_SIDE:
        raise AnnotationError(f"框太小（{right - left:.4f}×{bottom - top:.4f}），已忽略")
    return label, left, top, right, bottom


def _normalize_keypoints(raw_keypoints: Sequence, keypoint_count: int) -> List[dict]:
    """校验并规整一个实例的关键点。

    空列表是有意允许的：只标框不标姿态的样本仍然能用于检测训练。
    但一旦提供了点，个数就必须与方案一致 —— 顺序即语义。
    """
    if not raw_keypoints:
        return []
    if len(raw_keypoints) != keypoint_count:
        raise AnnotationError(
            f"关键点个数不对：本方案要求 {keypoint_count} 个，收到 {len(raw_keypoints)} 个。"
            "关键点的顺序就是定义（第 3 个就是左耳），个数不符会导致语义整体错位。"
        )
    points: List[dict] = []
    for index, point in enumerate(raw_keypoints):
        visible = int(getattr(point, "visible", VISIBLE_LABELED))
        if visible not in (VISIBLE_NOT_LABELED, VISIBLE_OCCLUDED, VISIBLE_LABELED):
            raise AnnotationError(
                f"第 {index + 1} 个关键点的 visible 只能是 0/1/2，收到 {visible}"
            )
        points.append(
            {
                "kp_index": index,
                "x": _clamp01(float(point.x)),
                "y": _clamp01(float(point.y)),
                "visible": visible,
            }
        )
    return points


def clean_boxes(raw_boxes: Sequence, keypoint_count: int) -> Tuple[List[dict], List[str]]:
    """规整框列表，返回 (有效框, 被丢弃的理由)。每个框中带 keypoints 列表。"""
    cleaned: List[dict] = []
    dropped: List[str] = []
    for index, box in enumerate(raw_boxes):
        try:
            label, x1, y1, x2, y2 = normalize_box(
                box.label, box.x1, box.y1, box.x2, box.y2
            )
            keypoints = _normalize_keypoints(
                getattr(box, "keypoints", None) or [], keypoint_count
            )
        except AnnotationError as error:
            dropped.append(f"第 {index + 1} 个框：{error}")
            continue
        cleaned.append(
            {
                "label": label,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "keypoints": keypoints,
            }
        )
    return cleaned, dropped


class AnnotationService:
    def __init__(self, db: Session):
        self.db = db

    # ------------------------------------------------------------------ 写

    def create_frame(
        self,
        camera_id: str,
        image_base64: str,
        raw_boxes: Sequence,
        note: str = "",
    ) -> Tuple[AnnotationFrame, List[str]]:
        try:
            raw, width, height, mime_type = decode_and_validate_image(image_base64)
        except SnapshotError as error:
            raise AnnotationError(str(error)) from error

        keypoint_count = get_kpt_schema()["keypoint_count"]
        boxes, dropped = clean_boxes(raw_boxes, keypoint_count)

        frame = AnnotationFrame(
            camera_id=(camera_id or "")[:64],
            width=width,
            height=height,
            mime_type=mime_type,
            image_size=len(raw),
            note=note[:255],
            box_count=len(boxes),
            image=raw,
        )
        self.db.add(frame)
        self.db.flush()  # 需要 frame.id 才能写框

        self._insert_boxes(frame.id, boxes)
        self.db.commit()
        self.db.refresh(frame)
        return frame, dropped

    def _insert_boxes(self, frame_id: int, boxes: Sequence[dict]) -> None:
        """写入框和它们的关镀点。调用方负责先清掉旧行。"""
        for box in boxes:
            record = AnnotationBox(
                frame_id=frame_id,
                label=box["label"],
                x1=box["x1"],
                y1=box["y1"],
                x2=box["x2"],
                y2=box["y2"],
            )
            self.db.add(record)
            self.db.flush()  # 需要 box.id
            for point in box.get("keypoints") or []:
                self.db.add(
                    AnnotationKeypoint(
                        frame_id=frame_id,
                        box_id=record.id,
                        kp_index=point["kp_index"],
                        x=point["x"],
                        y=point["y"],
                        visible=point["visible"],
                    )
                )

    def replace_boxes(
        self, frame_id: int, raw_boxes: Sequence, note: Optional[str] = None
    ) -> Tuple[Optional[AnnotationFrame], List[str]]:
        frame = self.db.get(AnnotationFrame, frame_id)
        if frame is None:
            return None, []

        keypoint_count = get_kpt_schema()["keypoint_count"]
        boxes, dropped = clean_boxes(raw_boxes, keypoint_count)

        # 先删旧（框 + 关镀点）再插新的（覆盖语义）。
        # 不逐个 diff 的原因是框没有稳定的业务主键，diff 的复杂度远高于收益。
        # 关镀点必须显式删：它绑在 box_id 上，舊 box 行没了就成孤儿。
        self.db.query(AnnotationKeypoint).filter(
            AnnotationKeypoint.frame_id == frame_id
        ).delete(synchronize_session=False)
        self.db.query(AnnotationBox).filter(AnnotationBox.frame_id == frame_id).delete(
            synchronize_session=False
        )
        self.db.flush()
        self._insert_boxes(frame_id, boxes)

        frame.box_count = len(boxes)
        if note is not None:
            frame.note = note[:255]
        self.db.commit()
        self.db.refresh(frame)
        return frame, dropped

    def delete_frame(self, frame_id: int) -> bool:
        frame = self.db.get(AnnotationFrame, frame_id)
        if frame is None:
            return False
        # 显式删子行：SQLite 默认不开外键约束，只靠 CASCADE 会留下孤儿行
        self.db.query(AnnotationKeypoint).filter(
            AnnotationKeypoint.frame_id == frame_id
        ).delete(synchronize_session=False)
        self.db.query(AnnotationBox).filter(AnnotationBox.frame_id == frame_id).delete(
            synchronize_session=False
        )
        self.db.delete(frame)
        self.db.commit()
        return True

    # ------------------------------------------------------------------ 读

    def list_frames(
        self,
        camera_id: Optional[str] = None,
        only_empty: bool = False,
        only_pose: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[int, List[AnnotationFrame], Dict[int, int]]:
        # 只加载元数据列，BLOB 不参与查询
        meta_columns = [
            AnnotationFrame.id,
            AnnotationFrame.camera_id,
            AnnotationFrame.width,
            AnnotationFrame.height,
            AnnotationFrame.mime_type,
            AnnotationFrame.image_size,
            AnnotationFrame.box_count,
            AnnotationFrame.note,
            AnnotationFrame.created_at,
            AnnotationFrame.updated_at,
        ]
        query = self.db.query(AnnotationFrame)
        count_query = self.db.query(func.count(AnnotationFrame.id))

        if only_pose:
            # 只保留"有关键点的帧"。用 EXISTS 而不是 JOIN + DISTINCT：
            # 后者会因一帧对应多行关键点而需要额外去重，容易写错。
            pose_exists = (
                self.db.query(AnnotationKeypoint.id)
                .filter(AnnotationKeypoint.frame_id == AnnotationFrame.id)
                .exists()
            )
            query = query.filter(pose_exists)
            count_query = count_query.filter(pose_exists)
        if camera_id:
            query = query.filter(AnnotationFrame.camera_id == camera_id)
            count_query = count_query.filter(AnnotationFrame.camera_id == camera_id)
        if only_empty:
            query = query.filter(AnnotationFrame.box_count == 0)
            count_query = count_query.filter(AnnotationFrame.box_count == 0)

        total = int(count_query.scalar() or 0)
        records = (
            query.options(load_only(*meta_columns))
            .order_by(AnnotationFrame.id.desc())
            .limit(limit)
            .offset(offset)
            .all()
        )
        return total, records, self.kpt_counts([record.id for record in records])

    def kpt_counts(self, frame_ids: Sequence[int]) -> Dict[int, int]:
        """一次查询把多帧的关键点行数取回来（避免 N+1）。"""
        if not frame_ids:
            return {}
        rows = (
            self.db.query(AnnotationKeypoint.frame_id, func.count(AnnotationKeypoint.id))
            .filter(AnnotationKeypoint.frame_id.in_(list(frame_ids)))
            .group_by(AnnotationKeypoint.frame_id)
            .all()
        )
        return {int(frame_id): int(count) for frame_id, count in rows}

    def get_frame(self, frame_id: int) -> Optional[AnnotationFrame]:
        return self.db.get(AnnotationFrame, frame_id)

    def get_boxes_with_keypoints(self, frame_id: int) -> List[dict]:
        """返回 [{id, label, x1..y2, keypoints:[{kp_index,x,y,visible}]}]。"""
        boxes = (
            self.db.query(AnnotationBox)
            .filter(AnnotationBox.frame_id == frame_id)
            .order_by(AnnotationBox.id)
            .all()
        )
        if not boxes:
            return []

        rows = (
            self.db.query(AnnotationKeypoint)
            .filter(AnnotationKeypoint.box_id.in_([box.id for box in boxes]))
            .order_by(AnnotationKeypoint.kp_index)
            .all()
        )
        by_box: Dict[int, List[dict]] = defaultdict(list)
        for row in rows:
            by_box[row.box_id].append(
                {
                    "kp_index": row.kp_index,
                    "x": row.x,
                    "y": row.y,
                    "visible": row.visible,
                }
            )

        return [
            {
                "id": box.id,
                "label": box.label,
                "x1": box.x1,
                "y1": box.y1,
                "x2": box.x2,
                "y2": box.y2,
                "keypoints": by_box.get(box.id, []),
            }
            for box in boxes
        ]

    def get_image(self, frame_id: int) -> Optional[Tuple[bytes, str]]:
        row = (
            self.db.query(AnnotationFrame.image, AnnotationFrame.mime_type)
            .filter(AnnotationFrame.id == frame_id)
            .first()
        )
        if row is None or row[0] is None:
            return None
        return bytes(row[0]), row[1] or "image/jpeg"

    def stats(self) -> dict:
        frames = int(self.db.query(func.count(AnnotationFrame.id)).scalar() or 0)
        boxes = int(self.db.query(func.count(AnnotationBox.id)).scalar() or 0)
        keypoints = int(self.db.query(func.count(AnnotationKeypoint.id)).scalar() or 0)
        labeled = int(
            self.db.query(func.count(distinct(AnnotationBox.frame_id))).scalar() or 0
        )
        pose_frames = int(
            self.db.query(func.count(distinct(AnnotationKeypoint.frame_id))).scalar() or 0
        )
        per_class = (
            self.db.query(AnnotationBox.label, func.count(AnnotationBox.id))
            .group_by(AnnotationBox.label)
            .order_by(func.count(AnnotationBox.id).desc())
            .all()
        )
        cameras = [
            row[0]
            for row in self.db.query(distinct(AnnotationFrame.camera_id)).all()
            if row[0]
        ]
        return {
            "frames": frames,
            "boxes": boxes,
            "labeled_frames": labeled,
            # 无框帧是"负样本"，不是脏数据，单独报出来让使用者在导出时能判断
            "empty_frames": frames - labeled,
            # 姿态相关的两个数：有多少帧标了关键点、总共多少行关键点。
            # 训姿态模型时这两个数比"帧数"更有意义。
            "pose_frames": pose_frames,
            "keypoints": keypoints,
            "cameras": sorted(cameras),
            "per_class": [{"label": label, "count": count} for label, count in per_class],
        }

    # -------------------------------------------------------- 难例导入 / 预标注

    def import_from_snapshots(
        self,
        limit: int = 20,
        camera_id: Optional[str] = None,
        alarm_type: Optional[str] = None,
        prelabel: bool = True,
    ) -> dict:
        """把告警截图批量导入标注队列（可选自动预标注）。

        为什么要做这件事：
            告警截图恰好是"模型拿不准"的难例（能触发告警说明它给出了错误或
            可疑的判断）。用它们做标注，每一帧的信息量都远高于随机抽帧，
            而且省掉了"再去翻录像找难例"的成本。

        去重：用 note = "snapshot:<id>" 记录来源。这样不用改已有表结构
        （加列需要数据库迁移），代价是 note 字段被占用了 —— 标注页不会展示它。
        """
        import base64

        from app.models.snapshot import SnapshotRecord
        from app.schemas.annotation import BoxIn, KeypointIn

        # 找出已经导入过的截图 id
        imported: set = set()
        for (note,) in self.db.query(AnnotationFrame.note).filter(
            AnnotationFrame.note.like("snapshot:%")
        ).all():
            try:
                imported.add(int(str(note).split(":", 1)[1]))
            except (ValueError, IndexError):
                continue

        meta_query = self.db.query(SnapshotRecord.id, SnapshotRecord.camera_id)
        if camera_id:
            meta_query = meta_query.filter(SnapshotRecord.camera_id == camera_id)
        if alarm_type:
            meta_query = meta_query.filter(SnapshotRecord.alarm_type == alarm_type)
        # 多取一些再过滤，避免"前 N 条都已导入"时导入数量不足
        candidates = meta_query.order_by(SnapshotRecord.id.desc()).limit(limit * 5).all()

        prelabel_service = None
        prelabel_available = False
        prelabel_message = ""
        if prelabel:
            from app.services.prelabel_service import PrelabelService

            prelabel_service = PrelabelService()
            health = prelabel_service.health()
            prelabel_available = bool(health.get("available"))
            prelabel_message = str(health.get("message") or "")

        frame_ids: List[int] = []
        prelabeled_frames = 0
        skipped = 0

        for snapshot_id, snapshot_camera in candidates:
            if len(frame_ids) >= limit:
                break
            if int(snapshot_id) in imported:
                skipped += 1
                continue

            row = (
                self.db.query(SnapshotRecord.image, SnapshotRecord.mime_type)
                .filter(SnapshotRecord.id == snapshot_id)
                .first()
            )
            if row is None or row[0] is None:
                skipped += 1
                continue
            image_base64 = base64.b64encode(bytes(row[0])).decode("ascii")

            boxes: List = []
            if prelabel_available and prelabel_service is not None:
                result = prelabel_service.prelabel(image_base64)
                for person in result.get("persons") or []:
                    try:
                        boxes.append(
                            BoxIn(
                                label=person["label"],
                                x1=person["x1"],
                                y1=person["y1"],
                                x2=person["x2"],
                                y2=person["y2"],
                                keypoints=[KeypointIn(**point) for point in person["keypoints"]],
                            )
                        )
                    except Exception:  # noqa: BLE001 - 单个目标异常不应中断整批导入
                        continue

            try:
                frame, _ = self.create_frame(
                    camera_id=snapshot_camera or "",
                    image_base64=image_base64,
                    raw_boxes=boxes,
                    note=f"snapshot:{snapshot_id}",
                )
            except AnnotationError:
                skipped += 1
                continue

            frame_ids.append(frame.id)
            if boxes:
                prelabeled_frames += 1

        message = ""
        if not frame_ids:
            message = "没有可导入的告警截图（可能都没有截图，或已全部导入过）。"
        elif prelabel and not prelabel_available:
            # 必须明确警告：空框的帧在训练时会被当作"负样本"，
            # 如果使用者以为已经预标注好了，就会往训练集里注入一批假负样本。
            message = (
                f"已导入 {len(frame_ids)} 帧，但 AI 预标注不可用"
                f"（{prelabel_message}），这些帧目前是**空框**。"
                "请先启动 AI 服务再导入，或手工补标 —— 空框会被当成负样本参与训练。"
            )
        elif prelabeled_frames < len(frame_ids):
            message = (
                f"已导入 {len(frame_ids)} 帧，其中 {prelabeled_frames} 帧预标注到了人，"
                f"其余 {len(frame_ids) - prelabeled_frames} 帧需要手工检查。"
            )
        else:
            message = f"已导入 {len(frame_ids)} 帧，均已预标注，请到标注页逐个核对关键点。"

        return {
            "imported": len(frame_ids),
            "frame_ids": frame_ids,
            "prelabeled_frames": prelabeled_frames,
            "skipped": skipped,
            "message": message,
        }

    # ------------------------------------------------------------ 数据集导出

    def _resolve_output_dir(self, output_dir: Optional[str]) -> Path:
        candidate = Path(output_dir or settings.ANNOTATION_EXPORT_DIR).expanduser()
        if not candidate.is_absolute():
            # 相对路径按"项目根目录"解析，而不是按后端进程的工作目录。
            # 后端可能从 backend/ 启动也可能从项目根启动，按 cwd 解析会让
            # 同一个输入落到两个不同位置（实测踩过：写进了 backend/ai-service/...，
            # 使用者按项目相对路径去找永远找不到）。
            candidate = PROJECT_ROOT / candidate
        resolved = candidate.resolve()
        # 目录穿越防护：接口允许传自定义目录，但绝不能写到项目外
        if not any(
            resolved == root or root in resolved.parents
            for root in settings.ANNOTATION_EXPORT_ROOTS
        ):
            raise AnnotationError(
                f"导出目录必须位于项目目录 {PROJECT_ROOT} 内，收到：{resolved}"
            )
        return resolved

    @staticmethod
    def _is_val(frame_id: int, val_percent: int) -> bool:
        """按 frame id 做确定性划分。

        为什么用哈希而不是"每隔 5 张抽 1 张"：同一个人/同一场景的相邻帧高度相似，
        按顺序切会让验证集和训练集来自同一段时间，验证指标虚高。
        用 id 的乘法哈希打散，同时保证反复导出时划分结果稳定（可复现）。
        """
        return (frame_id * 2654435761) % 100 < val_percent

    def export_yolo(
        self,
        output_dir: Optional[str] = None,
        task: str = "pose",
        val_percent: int = 20,
        include_empty: bool = True,
        clean: bool = True,
    ) -> dict:
        if task not in ("detect", "pose"):
            raise AnnotationError(f"未知的导出任务 {task!r}，只能是 detect 或 pose")

        target = self._resolve_output_dir(output_dir)
        images_train = target / "images" / "train"
        images_val = target / "images" / "val"
        labels_train = target / "labels" / "train"
        labels_val = target / "labels" / "val"

        if clean:
            # 只删自己管理的 images/ 和 labels/ 子目录。
            # 直接 rmtree(output_dir) 太危险：如果用户把导出目录填成了项目根目录，
            # 那就是把整个项目删了。
            for sub in (target / "images", target / "labels"):
                if sub.exists():
                    shutil.rmtree(sub)
        for directory in (images_train, images_val, labels_train, labels_val):
            directory.mkdir(parents=True, exist_ok=True)

        classes = get_classes()
        class_index: Dict[str, int] = {name: index for index, name in enumerate(classes)}
        schema = get_kpt_schema()
        keypoint_count = schema["keypoint_count"]

        # 先取 id 列表，再逐帧单独取图片 BLOB。
        # 一次性 all() 把上千张 300KB 的图读进内存，会有几百 MB 的峰值占用；
        # 逐帧取则内存占用恒定。
        all_ids = [
            row[0]
            for row in self.db.query(AnnotationFrame.id).order_by(AnnotationFrame.id).all()
        ]

        train_count = 0
        val_count = 0
        total_boxes = 0
        total_keypoints = 0
        boxes_without_keypoints = 0
        skipped_empty = 0
        skipped_bad_label = 0

        for frame_id in all_ids:
            boxes = self.get_boxes_with_keypoints(frame_id)
            if not boxes and not include_empty:
                skipped_empty += 1
                continue

            is_val = self._is_val(frame_id, val_percent)
            image_dir = images_val if is_val else images_train
            label_dir = labels_val if is_val else labels_train

            row = (
                self.db.query(AnnotationFrame.image, AnnotationFrame.mime_type)
                .filter(AnnotationFrame.id == frame_id)
                .first()
            )
            if row is None or row[0] is None:
                continue
            ext = MIME_TO_EXT.get(row[1] or "", ".jpg")
            stem = f"frame_{frame_id:07d}"
            (image_dir / f"{stem}{ext}").write_bytes(bytes(row[0]))

            lines = []
            for box in boxes:
                index = class_index.get(box["label"])
                if index is None:
                    # 理论上进不来：入库时已校验过白名单。
                    # 除非有人在库里直接改了数据，或者后来把类别从配置里删掉了。
                    skipped_bad_label += 1
                    continue
                width = box["x2"] - box["x1"]
                height = box["y2"] - box["y1"]
                cx = box["x1"] + width / 2
                cy = box["y1"] + height / 2
                parts = [f"{index} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"]

                if task == "pose":
                    # 每个点 3 列：x y visible，顺序与 keypoint_schema.names 一致。
                    # 没标的点写 v=0：YOLO 会忽略它，既不产生 loss 也不会
                    # 把"没标"误当成"这个位置没有人体结构"。
                    points = {point["kp_index"]: point for point in box["keypoints"]}
                    if not points:
                        boxes_without_keypoints += 1
                    for kp_index in range(keypoint_count):
                        point = points.get(kp_index)
                        if point is None:
                            parts.append("0.000000 0.000000 0")
                        else:
                            parts.append(
                                f"{point['x']:.6f} {point['y']:.6f} {int(point['visible'])}"
                            )
                            if int(point["visible"]) > 0:
                                total_keypoints += 1
                lines.append(" ".join(parts))
            # 无框帧也要写出空的 .txt：YOLO 把"图片存在但标签为空"当作负样本，
            # 这是有意为之，不是遗漏。
            (label_dir / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

            total_boxes += len(lines)
            if is_val:
                val_count += 1
            else:
                train_count += 1

        # 验证集为空时（样本太少或 val_percent=0），把 val 指到 train 上。
        # 不能留空目录：ultralytics 会直接报 "No images found in val"，训练起不来。
        effective_val_percent = val_percent
        if val_count == 0:
            val_images_path = "images/train"
            effective_val_percent = 0
        else:
            val_images_path = "images/val"

        data_yaml = target / "data.yaml"
        lines = [
            "# 由「数据标注」页面导出的 YOLO 数据集（backend/app/services/annotation_service.py 生成）",
            "# 注意：这是一份快照。DB 里新增/修改标注后必须重新导出，否则训练用的是旧数据。",
            f"path: {target}",
            "train: images/train",
            f"val: {val_images_path}",
            f"# 任务 {task}；训练集 {train_count} 张 / 验证集 {val_count} 张 / "
            f"共 {total_boxes} 个框 / {total_keypoints} 个已标关键点",
        ]
        if task == "pose":
            # kpt_shape 必须与权重结构一致，否则训练直接报错；
            # flip_idx 不写会默认成恒等映射，水平翻转增强时左右关键点标签会错位
            # —— 训练不报错，只是模型学出左右不一致的解剖结构。
            lines.append(f"kpt_shape: {schema['kpt_shape']}")
            lines.append(f"flip_idx: {schema['flip_idx']}")
        lines += [
            f"nc: {len(classes)}",
            "names:",
        ]
        lines += [f"  {index}: {name}" for index, name in enumerate(classes)]
        data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # classes.txt 是 labelImg 等工具的通用类别清单，顺手写一份便于交叉检查
        (target / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
        if task == "pose":
            (target / "keypoints.txt").write_text(
                "\n".join(
                    f"{index}: {name}（{zh}）"
                    for index, (name, zh) in enumerate(
                        zip(schema["names"], schema["names_zh"])
                    )
                )
                + "\n",
                encoding="utf-8",
            )

        return {
            "output_dir": str(target),
            "data_yaml": str(data_yaml),
            "task": task,
            "classes": classes,
            "kpt_shape": schema["kpt_shape"] if task == "pose" else None,
            "flip_idx": schema["flip_idx"] if task == "pose" else None,
            "train_images": train_count,
            "val_images": val_count,
            "total_boxes": total_boxes,
            "total_keypoints": total_keypoints,
            "boxes_without_keypoints": boxes_without_keypoints,
            "skipped_empty": skipped_empty,
            "empty_included": include_empty,
            "effective_val_percent": effective_val_percent,
            "skipped_bad_label": skipped_bad_label,
        }
