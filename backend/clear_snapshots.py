"""清空数据库中的告警截图（alarm_snapshots 表）。

为什么做成命令行脚本而不是前端按钮：
    "清空全部数据"属于不可逆操作。放在前端一个按钮上，误点代价太大；
    命令行必须显式带 --yes 才执行，且默认是预览模式，安全得多。

用法：
    cd backend
    python clear_snapshots.py                    # 预览（不删除）
    python clear_snapshots.py --yes              # 确认删除截图
    python clear_snapshots.py --yes --with-alarms  # 连告警记录一起清理
"""

import argparse
import sys

sys.path.insert(0, "/home/eden/ShiXun/project1-1/backend")

from sqlalchemy import text  # noqa: E402

from app.database import SessionLocal, engine  # noqa: E402
from app.models.alarm import AlarmRecord  # noqa: E402
from app.models.snapshot import SnapshotRecord  # noqa: E402


def _reset_autoincrement(db, table: str) -> None:
    """重置自增主键，让新数据的 id 从 1 开始（纯观感优化，失败不影响功能）。"""
    try:
        if engine.dialect.name == "mysql":
            db.execute(text(f"ALTER TABLE {table} AUTO_INCREMENT = 1"))
        elif engine.dialect.name == "sqlite":
            db.execute(text(f"DELETE FROM sqlite_sequence WHERE name='{table}'"))
        db.commit()
    except Exception as error:  # noqa: BLE001
        db.rollback()
        print(f"    重置自增失败（可忽略）: {error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="清空告警截图")
    parser.add_argument("--yes", action="store_true", help="确认执行删除（不加则只预览）")
    parser.add_argument("--with-alarms", action="store_true", help="同时清理 alarms 告警记录")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        snapshot_count = db.query(SnapshotRecord).count()
        alarm_count = db.query(AlarmRecord).count()

        print(f"数据库   : {engine.url.render_as_string(hide_password=True)}")
        print(f"截图记录 : {snapshot_count} 条")
        print(f"告警记录 : {alarm_count} 条")

        if snapshot_count == 0 and (not args.with_alarms or alarm_count == 0):
            print("\n没有需要清理的数据")
            return 0

        if not args.yes:
            print("\n【预览模式】未删除任何数据。确认清理请执行：")
            print("    python clear_snapshots.py --yes")
            if not args.with_alarms:
                print("    （如需连告警记录一起清理，追加 --with-alarms）")
            return 0

        deleted = db.query(SnapshotRecord).delete()
        db.commit()
        print(f"\n已删除 {deleted} 条截图记录")
        _reset_autoincrement(db, SnapshotRecord.__tablename__)

        if args.with_alarms:
            deleted_alarms = db.query(AlarmRecord).delete()
            db.commit()
            print(f"已删除 {deleted_alarms} 条告警记录")
            _reset_autoincrement(db, AlarmRecord.__tablename__)

        print(f"\n清理后截图数量: {db.query(SnapshotRecord).count()}")
        print(f"清理后告警数量: {db.query(AlarmRecord).count()}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
