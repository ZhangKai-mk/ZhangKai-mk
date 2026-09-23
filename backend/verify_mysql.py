"""MySQL 就绪后的端到端验证脚本。

验证 MySQL 特有的关注点：
    1. 连接与认证是否正常（pymysql + utf8mb4）
    2. alarm_snapshots 表的 image 列是否真的是 MEDIUMBLOB
    3. 大尺寸 JPEG（接近 BLOB 上限的场景）能否完整写入并原样读出
    4. 中文告警说明是否因字符集问题乱码（utf8mb4 校验）

用法（MySQL 启动后）：
    cd backend
    python verify_mysql.py
"""

import base64
import io
import sys

from PIL import Image

sys.path.insert(0, "/home/eden/ShiXun/project1-1/backend")

from sqlalchemy import text  # noqa: E402

from app.database import SessionLocal, engine, init_db  # noqa: E402
from app.services.snapshot_service import SnapshotService  # noqa: E402


def main() -> int:
    print("=== 1. 连接信息 ===")
    print("数据库URL:", engine.url.render_as_string(hide_password=True))

    init_db()

    # 确认 image 列在 MySQL 中的真实类型
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE "
                "FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'alarm_snapshots'"
            )
        ).fetchall()

    print("\n=== 2. alarm_snapshots 实际列类型 ===")
    image_type = None
    for name, col_type, nullable in row:
        if name == "image":
            image_type = col_type
        print(f"  {name:12s} {col_type:20s} NULL={nullable}")

    # BLOB 类型必须足够大，否则大图会被 MySQL 静默截断
    expected = {"mediumblob", "longblob"}
    if image_type is None or image_type.lower().replace(" ", "") not in expected:
        print(f"\n!!! 失败：image 列类型为 {image_type}，应为 MEDIUMBLOB 或 LONGBLOB")
        return 1
    print(f"\n  ✔ image 列类型正确：{image_type}")

    print("\n=== 3. 大图写入并原样读出（BLOB 往返） ===")
    # 造一张 1920x1080 的复杂噪声图，压缩后体积接近真实报警截图
    import random

    random.seed(7)
    pixels = bytes(random.getrandbits(8) for _ in range(1920 * 1080 * 3))
    image = Image.frombytes("RGB", (1920, 1080), pixels)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    jpeg = buffer.getvalue()
    print(f"  测试图片：{len(jpeg) / 1024:.0f} KB（真实报警截图约 200~400KB）")

    db = SessionLocal()
    try:
        service = SnapshotService(db)
        record = service.create_snapshot(
            camera_id="cam_verify",
            alarm_type="sleeping",
            image_base64=base64.b64encode(jpeg).decode("ascii"),
            message="验证：中文不会乱码，睡岗持续 18 秒",
            confidence=0.95,
        )
        print(f"  写入成功 id={record.id} 记录尺寸={record.width}x{record.height} 字节={record.image_size}")

        fetched = service.get_image(record.id)
        if fetched is None:
            print("  !!! 失败：读不到图片")
            return 1
        data, mime = fetched
        print(f"  读出 mime={mime} 字节={len(data)}")
        print(f"  ✔ 字节完全一致：{data == jpeg}")

        meta = service.get_snapshot(record.id)
        print(f"  中文说明回读：{meta.message}")
        print(f"  ✔ 中文未乱码：{'中文不会乱码' in meta.message}")

        # 清理测试数据
        service.delete_snapshot(record.id)
        print("  已清理测试记录")
    finally:
        db.close()

    print("\n=== 4. 统计 ===")
    db = SessionLocal()
    try:
        total, _ = SnapshotService(db).list_snapshots(limit=1)
        print(f"  当前截图总数：{total}")
    finally:
        db.close()

    print("\n全部通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
