"""SQLite 数据库表结构定义。

表清单：
    user          用户表（F1）
    session       会话表（F1）
    case_record   案件表（对应 E-R 的 CASE 实体）
    image         图片信息表（F2，主键为内容 SHA-256）
    detection     检测记录表（F4/F5）
    task          检测任务表（I2/I3 异步任务状态）
    review        人工复核表（F7）
    report        检测报告表（F6，对应 E-R 的 REPORT 实体）
    audit         审计日志表（F9）
    system_config 系统配置表（F8，阈值与模型版本覆盖值）
"""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 1

TABLE_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS user (
        user_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        username        TEXT NOT NULL UNIQUE,
        password_hash   TEXT NOT NULL,
        role            TEXT NOT NULL CHECK (role IN ('auditor', 'investigator', 'admin')),
        display_name    TEXT NOT NULL DEFAULT '',
        is_active       INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        failed_attempts INTEGER NOT NULL DEFAULT 0,
        locked_until    TEXT,
        created_at      TEXT NOT NULL,
        updated_at      TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS session (
        token_hash  TEXT PRIMARY KEY,
        user_id     INTEGER NOT NULL,
        created_at  TEXT NOT NULL,
        expires_at  TEXT NOT NULL,
        revoked_at  TEXT,
        client_info TEXT NOT NULL DEFAULT '',
        FOREIGN KEY (user_id) REFERENCES user(user_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_session_user ON session(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_session_expires ON session(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS case_record (
        case_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        case_no     TEXT NOT NULL UNIQUE,
        title       TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'archived')),
        created_by  TEXT NOT NULL DEFAULT '',
        created_at  TEXT NOT NULL,
        updated_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS image (
        image_hash  TEXT PRIMARY KEY,
        file_path   TEXT NOT NULL,
        width       INTEGER NOT NULL CHECK (width > 0),
        height      INTEGER NOT NULL CHECK (height > 0),
        source      TEXT NOT NULL,
        case_id     INTEGER,
        created_at  TEXT NOT NULL,
        FOREIGN KEY (case_id) REFERENCES case_record(case_id) ON DELETE SET NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_image_case ON image(case_id)",
    "CREATE INDEX IF NOT EXISTS idx_image_created ON image(created_at)",
    """
    CREATE TABLE IF NOT EXISTS detection (
        detection_id  INTEGER PRIMARY KEY AUTOINCREMENT,
        image_hash    TEXT NOT NULL,
        verdict       TEXT NOT NULL CHECK (verdict IN ('real', 'forged')),
        confidence    REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
        model_version TEXT NOT NULL,
        created_at    TEXT NOT NULL,
        FOREIGN KEY (image_hash) REFERENCES image(image_hash) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_detection_image ON detection(image_hash)",
    "CREATE INDEX IF NOT EXISTS idx_detection_created ON detection(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_detection_verdict ON detection(verdict)",
    """
    CREATE TABLE IF NOT EXISTS task (
        task_id      TEXT PRIMARY KEY,
        image_hash   TEXT NOT NULL,
        status       TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
        detection_id INTEGER,
        operator     TEXT NOT NULL DEFAULT '',
        error        TEXT,
        created_at   TEXT NOT NULL,
        started_at   TEXT,
        finished_at  TEXT,
        FOREIGN KEY (image_hash) REFERENCES image(image_hash) ON DELETE CASCADE,
        FOREIGN KEY (detection_id) REFERENCES detection(detection_id) ON DELETE SET NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_task_status ON task(status)",
    "CREATE INDEX IF NOT EXISTS idx_task_hash ON task(image_hash)",
    """
    CREATE TABLE IF NOT EXISTS review (
        review_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id  INTEGER NOT NULL UNIQUE,
        reviewer      TEXT NOT NULL,
        final_verdict TEXT NOT NULL CHECK (final_verdict IN ('real', 'forged')),
        note          TEXT NOT NULL DEFAULT '',
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        FOREIGN KEY (detection_id) REFERENCES detection(detection_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS report (
        report_id    INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id INTEGER NOT NULL UNIQUE,
        report_no    TEXT NOT NULL UNIQUE,
        title        TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        json_path    TEXT NOT NULL DEFAULT '',
        pdf_path     TEXT NOT NULL DEFAULT '',
        created_by   TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        FOREIGN KEY (detection_id) REFERENCES detection(detection_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_report_created ON report(created_at)",
    """
    CREATE TABLE IF NOT EXISTS audit (
        log_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        operator   TEXT NOT NULL,
        action     TEXT NOT NULL,
        target     TEXT,
        result     TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_operator ON audit(operator)",
    "CREATE INDEX IF NOT EXISTS idx_audit_action ON audit(action)",
    "CREATE INDEX IF NOT EXISTS idx_audit_created ON audit(created_at)",
    """
    CREATE TABLE IF NOT EXISTS system_config (
        config_key   TEXT PRIMARY KEY,
        config_value TEXT NOT NULL,
        updated_by   TEXT NOT NULL DEFAULT '',
        updated_at   TEXT NOT NULL
    )
    """,
]

TABLE_NAMES: tuple[str, ...] = (
    "user",
    "session",
    "case_record",
    "image",
    "detection",
    "task",
    "review",
    "report",
    "audit",
    "system_config",
)


def initialize_schema(connection: sqlite3.Connection) -> None:
    """在给定连接上执行建表语句并记录 schema 版本号。"""
    for statement in TABLE_STATEMENTS:
        connection.execute(statement)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def drop_schema(connection: sqlite3.Connection) -> None:
    """按外键依赖倒序删除全部业务表，仅用于测试或重建。"""
    for table in reversed(TABLE_NAMES):
        connection.execute(f'DROP TABLE IF EXISTS "{table}"')
    connection.execute("PRAGMA user_version = 0")


def schema_version(connection: sqlite3.Connection) -> int:
    """读取当前数据库的 schema 版本号。"""
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row else 0


def describe_tables() -> dict[str, list[str]]:
    """返回表名到表定义的映射，便于脚本生成文档。"""
    result: dict[str, list[str]] = {}
    for statement in TABLE_STATEMENTS:
        stripped = statement.strip()
        if not stripped.upper().startswith("CREATE TABLE"):
            continue
        name = stripped.split("IF NOT EXISTS", 1)[1].strip().split()[0]
        name = name.strip('"')
        result[name] = stripped.splitlines()
    return result
