"""SQLite 连接管理、事务封装与时间工具。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from app.db.schema import SCHEMA_VERSION, drop_schema, initialize_schema, schema_version

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def utc_now() -> datetime:
    """返回当前 UTC 时间（秒级精度，移除微秒）。"""
    return datetime.now(timezone.utc).replace(microsecond=0)


def to_db_time(value: datetime) -> str:
    """把 datetime 转为数据库存储的文本格式（统一 UTC）。"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.strftime(TIME_FORMAT)


def from_db_time(text: str) -> datetime:
    """把数据库文本时间解析为带 UTC 时区的 datetime。"""
    return datetime.strptime(text, TIME_FORMAT).replace(tzinfo=timezone.utc)


def now_db_time() -> str:
    """当前 UTC 时间的数据库文本表示。"""
    return to_db_time(utc_now())


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """把 sqlite3.Row 转为普通字典。"""
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


class Database:
    """面向单个 SQLite 文件的轻量数据访问封装。

    每次操作按需打开连接并保证关闭，配合 WAL 模式与 busy_timeout
    支持接口线程与后台检测线程的并发读写。
    """

    def __init__(self, db_path: Path | str, *, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path)
        self.busy_timeout_ms = busy_timeout_ms

    def connect(self) -> sqlite3.Connection:
        """打开一个配置好外键与行工厂的连接。"""
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        if str(self.db_path) != ":memory:":
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.DatabaseError:
                pass
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """只读或自动提交场景下的连接上下文，结束时关闭连接。"""
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """事务上下文：正常退出提交，异常回滚。"""
        connection = self.connect()
        try:
            if immediate:
                connection.execute("BEGIN IMMEDIATE")
            else:
                connection.execute("BEGIN")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    # ---------- 通用查询便捷方法 ----------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        """执行写入语句，返回 lastrowid。"""
        with self.transaction() as connection:
            cursor = connection.execute(sql, tuple(params))
            return int(cursor.lastrowid or 0)

    def execute_rowcount(self, sql: str, params: Sequence[Any] = ()) -> int:
        """执行写入语句，返回受影响行数。"""
        with self.transaction() as connection:
            cursor = connection.execute(sql, tuple(params))
            return int(cursor.rowcount)

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> int:
        """批量执行写入语句，返回受影响行数。"""
        payload = [tuple(row) for row in rows]
        if not payload:
            return 0
        with self.transaction() as connection:
            cursor = connection.executemany(sql, payload)
            return int(cursor.rowcount)

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        """查询多行并转为字典列表。"""
        with self.connection() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()
            return [{key: row[key] for key in row.keys()} for row in rows]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        """查询单行并转为字典。"""
        with self.connection() as connection:
            row = connection.execute(sql, tuple(params)).fetchone()
            return row_to_dict(row)

    def scalar(self, sql: str, params: Sequence[Any] = (), default: Any = None) -> Any:
        """查询单个标量值。"""
        with self.connection() as connection:
            row = connection.execute(sql, tuple(params)).fetchone()
            if row is None or row[0] is None:
                return default
            return row[0]

    # ---------- 初始化与维护 ----------
    def initialize(self) -> "Database":
        """创建全部数据表（幂等）。"""
        with self.transaction() as connection:
            initialize_schema(connection)
        return self

    def drop_all(self) -> None:
        """删除全部业务表（仅用于测试）。"""
        with self.transaction() as connection:
            drop_schema(connection)

    def reset(self) -> "Database":
        """删除并重建全部表。"""
        self.drop_all()
        self.initialize()
        return self

    def schema_version(self) -> int:
        with self.connection() as connection:
            return schema_version(connection)

    def table_names(self) -> list[str]:
        rows = self.query_all(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [row["name"] for row in rows]

    def is_initialized(self) -> bool:
        return self.schema_version() >= 1

    def health_check(self) -> dict[str, Any]:
        """数据库健康检查，供概览与运维接口使用。"""
        version = self.schema_version()
        return {
            "path": str(self.db_path),
            "schema_version": version,
            "expected_schema_version": SCHEMA_VERSION,
            "tables": self.table_names(),
            "ok": version >= 1,
        }


_DEFAULT_DATABASE: Database | None = None


def get_database(refresh: bool = False) -> Database:
    """获取默认数据库访问对象（路径来自全局配置）。"""
    global _DEFAULT_DATABASE
    if _DEFAULT_DATABASE is None or refresh:
        from app.config import get_settings

        settings = get_settings()
        settings.ensure_directories()
        _DEFAULT_DATABASE = Database(settings.database_path)
    return _DEFAULT_DATABASE


def configure_database(database: Database) -> None:
    """替换全局数据库对象（测试时指向临时库）。"""
    global _DEFAULT_DATABASE
    _DEFAULT_DATABASE = database


def reset_database_cache() -> None:
    global _DEFAULT_DATABASE
    _DEFAULT_DATABASE = None
