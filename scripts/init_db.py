#!/usr/bin/env python3
"""初始化数据库与默认账号。

用法：
    python3 scripts/init_db.py
    python3 scripts/init_db.py --db data/custom.db --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.audit.logger import AuditLogger  # noqa: E402
from app.auth.service import AuthService  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.db.connection import Database  # noqa: E402
from app.db.schema import TABLE_NAMES  # noqa: E402

DEFAULT_ACCOUNTS = [
    {
        "username": "admin",
        "password": "Admin@123456",
        "role": "admin",
        "display_name": "系统管理员",
    },
    {
        "username": "auditor",
        "password": "Auditor@123456",
        "role": "auditor",
        "display_name": "审核员",
    },
    {
        "username": "investigator",
        "password": "Investigator@123456",
        "role": "investigator",
        "display_name": "取证人员",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="初始化 VerifyVision 数据库")
    parser.add_argument("--db", default=None, help="数据库文件路径，默认读取 config/settings.yaml")
    parser.add_argument("--reset", action="store_true", help="删除并重建全部数据表（会清空数据）")
    parser.add_argument("--no-seed", action="store_true", help="只建表，不创建默认账号")
    parser.add_argument("--admin-password", default=None, help="自定义 admin 初始密码")
    parser.add_argument("--auditor-password", default=None, help="自定义 auditor 初始密码")
    parser.add_argument("--investigator-password", default=None, help="自定义 investigator 初始密码")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    settings.ensure_directories()
    db_path = Path(args.db).expanduser().resolve() if args.db else settings.database_path
    db = Database(db_path)
    if args.reset:
        db.reset()
        print(f"已重建数据库: {db_path}")
    else:
        db.initialize()
        print(f"数据库已初始化: {db_path}")

    print(f"数据表（{len(TABLE_NAMES)} 张）: {', '.join(db.table_names())}")
    print(f"schema 版本: {db.schema_version()}")

    if args.no_seed:
        print("跳过默认账号创建（--no-seed）")
        return 0

    accounts = [dict(item) for item in DEFAULT_ACCOUNTS]
    overrides = {
        "admin": args.admin_password,
        "auditor": args.auditor_password,
        "investigator": args.investigator_password,
    }
    for account in accounts:
        custom = overrides.get(account["username"])
        if custom:
            account["password"] = custom

    audit = AuditLogger(db, enabled=True)
    auth = AuthService(db, settings=settings, audit=audit)
    created = auth.ensure_default_users(accounts)
    if created:
        print("\n已创建默认账号：")
        for item in created:
            matched = next(acc for acc in accounts if acc["username"] == item["username"])
            print(f"  {item['username']:<14} 角色={item['role']:<13} 初始密码={matched['password']}")
    else:
        print("默认账号均已存在，未做修改。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
