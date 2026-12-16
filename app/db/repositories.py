"""数据仓储层：用户、会话与审计日志的 SQL 操作封装。"""

from __future__ import annotations

from typing import Any

from app.db.connection import Database, get_database, now_db_time
from app.errors import ConflictError, NotFoundError

USER_FIELDS = (
    "user_id",
    "username",
    "password_hash",
    "role",
    "display_name",
    "is_active",
    "failed_attempts",
    "locked_until",
    "created_at",
    "updated_at",
)


class UserRepository:
    """用户表读写。"""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()

    def create(
        self,
        username: str,
        password_hash: str,
        role: str,
        display_name: str = "",
    ) -> dict[str, Any]:
        now = now_db_time()
        try:
            user_id = self.db.execute(
                """
                INSERT INTO user (username, password_hash, role, display_name, is_active,
                                  failed_attempts, locked_until, created_at, updated_at)
                VALUES (?, ?, ?, ?, 1, 0, NULL, ?, ?)
                """,
                (username, password_hash, role, display_name or username, now, now),
            )
        except Exception as exc:  # sqlite3.IntegrityError
            if "UNIQUE" in str(exc).upper():
                raise ConflictError(f"用户名已存在: {username}") from exc
            raise
        return self.get_by_id(user_id)  # type: ignore[return-value]

    def get_by_id(self, user_id: int) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM user WHERE user_id = ?", (user_id,))

    def get_by_username(self, username: str) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM user WHERE username = ?", (username,))

    def exists(self, username: str) -> bool:
        return self.db.scalar("SELECT COUNT(*) FROM user WHERE username = ?", (username,), 0) > 0

    def list_users(
        self,
        *,
        role: str | None = None,
        active_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if role:
            clauses.append("role = ?")
            params.append(role)
        if active_only:
            clauses.append("is_active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, limit), max(0, offset)])
        return self.db.query_all(
            f"SELECT * FROM user {where} ORDER BY user_id ASC LIMIT ? OFFSET ?",
            params,
        )

    def count(self, active_only: bool = False) -> int:
        sql = "SELECT COUNT(*) FROM user" + (" WHERE is_active = 1" if active_only else "")
        return int(self.db.scalar(sql, (), 0))

    def update_role(self, user_id: int, role: str) -> dict[str, Any]:
        updated = self.db.execute_rowcount(
            "UPDATE user SET role = ?, updated_at = ? WHERE user_id = ?",
            (role, now_db_time(), user_id),
        )
        if updated == 0:
            raise NotFoundError(f"用户不存在: {user_id}")
        return self.get_by_id(user_id)  # type: ignore[return-value]

    def set_active(self, user_id: int, is_active: bool) -> dict[str, Any]:
        updated = self.db.execute_rowcount(
            "UPDATE user SET is_active = ?, updated_at = ? WHERE user_id = ?",
            (1 if is_active else 0, now_db_time(), user_id),
        )
        if updated == 0:
            raise NotFoundError(f"用户不存在: {user_id}")
        return self.get_by_id(user_id)  # type: ignore[return-value]

    def update_password(self, user_id: int, password_hash: str) -> None:
        updated = self.db.execute_rowcount(
            "UPDATE user SET password_hash = ?, updated_at = ? WHERE user_id = ?",
            (password_hash, now_db_time(), user_id),
        )
        if updated == 0:
            raise NotFoundError(f"用户不存在: {user_id}")

    def record_login_failure(
        self,
        user_id: int,
        *,
        failed_attempts: int,
        locked_until: str | None,
    ) -> None:
        self.db.execute_rowcount(
            """
            UPDATE user
               SET failed_attempts = ?, locked_until = ?, updated_at = ?
             WHERE user_id = ?
            """,
            (failed_attempts, locked_until, now_db_time(), user_id),
        )

    def reset_login_failures(self, user_id: int) -> None:
        self.db.execute_rowcount(
            "UPDATE user SET failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE user_id = ?",
            (now_db_time(), user_id),
        )


class SessionRepository:
    """会话表读写，令牌仅保存 SHA-256 摘要。"""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()

    def create(
        self,
        token_hash: str,
        user_id: int,
        expires_at: str,
        client_info: str = "",
    ) -> dict[str, Any]:
        now = now_db_time()
        self.db.execute(
            """
            INSERT INTO session (token_hash, user_id, created_at, expires_at, revoked_at, client_info)
            VALUES (?, ?, ?, ?, NULL, ?)
            """,
            (token_hash, user_id, now, expires_at, client_info),
        )
        return {
            "token_hash": token_hash,
            "user_id": user_id,
            "created_at": now,
            "expires_at": expires_at,
            "revoked_at": None,
            "client_info": client_info,
        }

    def get(self, token_hash: str) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM session WHERE token_hash = ?", (token_hash,))

    def revoke(self, token_hash: str) -> bool:
        changed = self.db.execute_rowcount(
            "UPDATE session SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
            (now_db_time(), token_hash),
        )
        return changed > 0

    def revoke_all_for_user(self, user_id: int) -> int:
        return self.db.execute_rowcount(
            "UPDATE session SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
            (now_db_time(), user_id),
        )

    def list_for_user(self, user_id: int, *, active_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM session WHERE user_id = ?"
        params: list[Any] = [user_id]
        if active_only:
            sql += " AND revoked_at IS NULL AND expires_at > ?"
            params.append(now_db_time())
        sql += " ORDER BY created_at DESC"
        return self.db.query_all(sql, params)

    def count_active(self, user_id: int | None = None) -> int:
        now = now_db_time()
        if user_id is None:
            return int(
                self.db.scalar(
                    "SELECT COUNT(*) FROM session WHERE revoked_at IS NULL AND expires_at > ?",
                    (now,),
                    0,
                )
            )
        return int(
            self.db.scalar(
                "SELECT COUNT(*) FROM session WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ?",
                (user_id, now),
                0,
            )
        )

    def purge_expired(self) -> int:
        """清理已过期或已撤销且超过一天的历史会话。"""
        return self.db.execute_rowcount(
            "DELETE FROM session WHERE expires_at < ? OR (revoked_at IS NOT NULL AND revoked_at < ?)",
            (now_db_time(), now_db_time()),
        )


class AuditRepository:
    """审计日志表读写。"""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()

    def insert(
        self,
        operator: str,
        action: str,
        target: str | None = None,
        result: str = "success",
    ) -> int:
        return self.db.execute(
            "INSERT INTO audit (operator, action, target, result, created_at) VALUES (?, ?, ?, ?, ?)",
            (operator or "anonymous", action, target, result, now_db_time()),
        )

    @staticmethod
    def _build_filters(
        *,
        operator: str | None,
        action: str | None,
        result: str | None,
        keyword: str | None,
        start_time: str | None,
        end_time: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if operator:
            clauses.append("operator = ?")
            params.append(operator)
        if action:
            clauses.append("action = ?")
            params.append(action)
        if result:
            clauses.append("result = ?")
            params.append(result)
        if start_time:
            clauses.append("created_at >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("created_at <= ?")
            params.append(end_time)
        if keyword:
            clauses.append("(target LIKE ? OR operator LIKE ? OR action LIKE ?)")
            like = f"%{keyword}%"
            params.extend([like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def query(
        self,
        *,
        operator: str | None = None,
        action: str | None = None,
        result: str | None = None,
        keyword: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where, params = self._build_filters(
            operator=operator,
            action=action,
            result=result,
            keyword=keyword,
            start_time=start_time,
            end_time=end_time,
        )
        params.extend([max(1, limit), max(0, offset)])
        return self.db.query_all(
            f"SELECT * FROM audit {where} ORDER BY log_id DESC LIMIT ? OFFSET ?",
            params,
        )

    def count(
        self,
        *,
        operator: str | None = None,
        action: str | None = None,
        result: str | None = None,
        keyword: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> int:
        where, params = self._build_filters(
            operator=operator,
            action=action,
            result=result,
            keyword=keyword,
            start_time=start_time,
            end_time=end_time,
        )
        return int(self.db.scalar(f"SELECT COUNT(*) FROM audit {where}", params, 0))

    def distinct_actions(self) -> list[str]:
        rows = self.db.query_all("SELECT DISTINCT action FROM audit ORDER BY action")
        return [row["action"] for row in rows]

    def distinct_operators(self) -> list[str]:
        rows = self.db.query_all("SELECT DISTINCT operator FROM audit ORDER BY operator")
        return [row["operator"] for row in rows]
