"""F1 用户与权限业务逻辑：注册、登录、会话校验、角色管理与口令维护。"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from app.audit.logger import AuditAction, AuditLogger
from app.auth.models import (
    AuthContext,
    ROLE_LABELS,
    User,
    VALID_ROLES,
)
from app.auth.password import (
    generate_temp_password,
    hash_password,
    validate_password_strength,
    validate_username,
    verify_password,
)
from app.auth.tokens import decode_token, hash_token, issue_token
from app.db.connection import (
    Database,
    from_db_time,
    get_database,
    to_db_time,
    utc_now,
)
from app.db.repositories import SessionRepository, UserRepository
from app.errors import (
    AuthenticationError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    TooManyRequestsError,
    ValidationError,
)


class AuthService:
    """认证与授权服务。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.users = UserRepository(self.db)
        self.sessions = SessionRepository(self.db)
        self.audit = audit or AuditLogger(self.db)

    # ---------- 内部配置读取 ----------
    @property
    def _secret_key(self) -> str:
        return str(self.settings.get("auth.secret_key"))

    @property
    def _ttl_minutes(self) -> int:
        return int(self.settings.get("auth.token_ttl_minutes"))

    @property
    def _iterations(self) -> int:
        return int(self.settings.get("auth.pbkdf2_iterations"))

    @property
    def _max_failures(self) -> int:
        return int(self.settings.get("auth.max_login_failures"))

    @property
    def _lock_minutes(self) -> int:
        return int(self.settings.get("auth.lock_minutes"))

    # ---------- 注册 ----------
    def register(
        self,
        username: str,
        password: str,
        role: str = "auditor",
        display_name: str = "",
        *,
        operator: str | None = None,
    ) -> dict[str, Any]:
        """注册新用户，默认角色为审核员。"""
        clean_username = validate_username(username)
        if role not in VALID_ROLES:
            raise ValidationError(f"非法角色: {role}", details={"allowed": list(VALID_ROLES)})
        validate_password_strength(password)
        password_hash = hash_password(password, iterations=self._iterations)
        try:
            record = self.users.create(
                clean_username,
                password_hash,
                role,
                display_name.strip() or clean_username,
            )
        except ConflictError:
            self.audit.record(
                operator or clean_username,
                AuditAction.REGISTER,
                f"user:{clean_username},role:{role}",
                "failure",
            )
            raise
        self.audit.log_register(clean_username, role)
        return User.from_record(record).to_dict()

    # ---------- 登录与登出 ----------
    def login(
        self,
        username: str,
        password: str,
        *,
        client_info: str = "",
    ) -> dict[str, Any]:
        """校验账号密码并签发会话令牌。"""
        clean_username = (username or "").strip()
        record = self.users.get_by_username(clean_username)
        if record is None:
            self.audit.log_login(clean_username or "anonymous", False, "user_not_found")
            raise AuthenticationError("用户名或密码错误")

        now = utc_now()
        locked_until = record.get("locked_until")
        if locked_until:
            try:
                lock_time = from_db_time(str(locked_until))
            except ValueError:
                lock_time = None
            if lock_time is not None and lock_time > now:
                remaining = int((lock_time - now).total_seconds()) + 1
                minutes = max(1, (remaining + 59) // 60)
                self.audit.log_login(clean_username, False, "account_locked")
                raise TooManyRequestsError(f"账户已锁定，请约 {minutes} 分钟后重试")

        if not int(record.get("is_active", 1)):
            self.audit.log_login(clean_username, False, "account_disabled")
            raise PermissionDeniedError("账户已停用，请联系系统管理员")

        if not verify_password(password, str(record["password_hash"])):
            attempts = int(record.get("failed_attempts") or 0) + 1
            if attempts >= self._max_failures:
                new_lock = to_db_time(now + timedelta(minutes=self._lock_minutes))
                self.users.record_login_failure(int(record["user_id"]), failed_attempts=0, locked_until=new_lock)
                self.audit.log_login(clean_username, False, "locked_after_failures")
                raise TooManyRequestsError(
                    f"密码连续错误次数过多，账户已锁定 {self._lock_minutes} 分钟"
                )
            self.users.record_login_failure(
                int(record["user_id"]),
                failed_attempts=attempts,
                locked_until=None,
            )
            self.audit.log_login(clean_username, False, f"invalid_password,attempt:{attempts}")
            raise AuthenticationError("用户名或密码错误")

        self.users.reset_login_failures(int(record["user_id"]))
        issued = issue_token(
            int(record["user_id"]),
            clean_username,
            str(record["role"]),
            secret_key=self._secret_key,
            ttl_minutes=self._ttl_minutes,
        )
        self.sessions.create(
            issued.token_hash,
            int(record["user_id"]),
            issued.payload.expires_at_db,
            client_info=(client_info or "")[:256],
        )
        self.audit.log_login(clean_username, True)
        user = User.from_record(record)
        return {
            "token": issued.token,
            "token_type": "Bearer",
            "expires_at": issued.payload.expires_at_db,
            "expires_in": self._ttl_minutes * 60,
            "user": user.to_dict(),
        }

    def logout(self, token: str | None) -> bool:
        """注销当前令牌对应的会话。"""
        if not token:
            return False
        token_digest = hash_token(token.strip())
        session = self.sessions.get(token_digest)
        if session is None or session.get("revoked_at"):
            return False
        self.sessions.revoke(token_digest)
        user = self.users.get_by_id(int(session["user_id"]))
        username = str(user["username"]) if user else "unknown"
        self.audit.log_logout(username)
        return True

    # ---------- 会话校验 ----------
    def authenticate(self, token: str | None) -> AuthContext:
        """校验令牌签名、会话记录与用户状态，返回认证上下文。"""
        if not token:
            raise AuthenticationError("未提供登录令牌", error_code="token_missing")
        payload = decode_token(token, secret_key=self._secret_key)
        token_digest = hash_token(token.strip())
        session = self.sessions.get(token_digest)
        if session is None:
            raise AuthenticationError("会话不存在或已注销，请重新登录", error_code="session_invalid")
        if session.get("revoked_at"):
            raise AuthenticationError("会话已注销，请重新登录", error_code="session_revoked")
        try:
            expires_at = from_db_time(str(session["expires_at"]))
        except ValueError as exc:
            raise AuthenticationError("会话有效期异常", error_code="session_invalid") from exc
        if expires_at <= utc_now():
            self.sessions.revoke(token_digest)
            raise AuthenticationError("会话已过期，请重新登录", error_code="session_expired")
        record = self.users.get_by_id(int(payload.user_id))
        if record is None:
            raise AuthenticationError("用户不存在", error_code="user_not_found")
        user = User.from_record(record)
        if not user.is_active:
            raise AuthenticationError("账户已停用", error_code="account_disabled")
        return AuthContext(
            user=user,
            token_hash=token_digest,
            expires_at=str(session["expires_at"]),
            client_info=str(session.get("client_info") or ""),
        )

    def require_permission(self, context: AuthContext, permission: str) -> None:
        """校验认证上下文是否拥有指定权限点。"""
        context.require_permission(permission)

    def purge_expired_sessions(self) -> int:
        return self.sessions.purge_expired()

    # ---------- 用户管理（管理员） ----------
    def list_users(
        self,
        *,
        role: str | None = None,
        active_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        records = self.users.list_users(role=role, active_only=active_only, limit=limit, offset=offset)
        return {
            "items": [User.from_record(item).to_dict() for item in records],
            "total": self.users.count(active_only=active_only),
            "roles": {key: label for key, label in ROLE_LABELS.items()},
        }

    def get_user(self, user_id: int) -> dict[str, Any]:
        record = self.users.get_by_id(int(user_id))
        if record is None:
            raise NotFoundError(f"用户不存在: {user_id}")
        return User.from_record(record).to_dict()

    def _active_admin_count(self, exclude_user_id: int | None = None) -> int:
        rows = self.users.list_users(role="admin", active_only=True, limit=1000)
        return sum(1 for row in rows if int(row["user_id"]) != exclude_user_id)

    def set_role(self, user_id: int, new_role: str, *, operator: str = "system") -> dict[str, Any]:
        """修改用户角色，并保证系统至少保留一名管理员。"""
        if new_role not in VALID_ROLES:
            raise ValidationError(f"非法角色: {new_role}", details={"allowed": list(VALID_ROLES)})
        target = self.users.get_by_id(int(user_id))
        if target is None:
            raise NotFoundError(f"用户不存在: {user_id}")
        if (
            str(target["role"]) == "admin"
            and new_role != "admin"
            and self._active_admin_count(exclude_user_id=int(user_id)) == 0
        ):
            raise ValidationError("系统必须至少保留一名启用状态的系统管理员")
        record = self.users.update_role(int(user_id), new_role)
        self.audit.log_user_manage(operator, str(target["username"]), f"role->{new_role}")
        return User.from_record(record).to_dict()

    def set_active(self, user_id: int, is_active: bool, *, operator: str = "system") -> dict[str, Any]:
        """启用或停用用户，停用时强制注销该用户全部会话。"""
        target = self.users.get_by_id(int(user_id))
        if target is None:
            raise NotFoundError(f"用户不存在: {user_id}")
        if not is_active:
            if str(target["username"]) == operator:
                raise ValidationError("不能停用当前登录的账号")
            if str(target["role"]) == "admin" and self._active_admin_count(exclude_user_id=int(user_id)) == 0:
                raise ValidationError("系统必须至少保留一名启用状态的系统管理员")
        record = self.users.set_active(int(user_id), is_active)
        if not is_active:
            self.sessions.revoke_all_for_user(int(user_id))
        self.audit.log_user_manage(
            operator,
            str(target["username"]),
            "activate" if is_active else "deactivate",
        )
        return User.from_record(record).to_dict()

    def change_password(
        self,
        user_id: int,
        old_password: str,
        new_password: str,
        *,
        operator: str | None = None,
    ) -> None:
        """用户修改本人口令，成功后注销该用户全部会话。"""
        record = self.users.get_by_id(int(user_id))
        if record is None:
            raise NotFoundError(f"用户不存在: {user_id}")
        if not verify_password(old_password, str(record["password_hash"])):
            raise AuthenticationError("原密码不正确")
        validate_password_strength(new_password)
        if old_password == new_password:
            raise ValidationError("新密码不能与原密码相同")
        self.users.update_password(int(user_id), hash_password(new_password, iterations=self._iterations))
        self.sessions.revoke_all_for_user(int(user_id))
        self.audit.record(
            operator or str(record["username"]),
            AuditAction.PASSWORD_CHANGE,
            f"user:{record['username']}",
        )

    def reset_password(
        self,
        user_id: int,
        *,
        new_password: str | None = None,
        operator: str = "system",
    ) -> dict[str, Any]:
        """管理员重置用户密码；未指定新密码时生成随机临时密码。"""
        record = self.users.get_by_id(int(user_id))
        if record is None:
            raise NotFoundError(f"用户不存在: {user_id}")
        password = new_password or generate_temp_password(12)
        validate_password_strength(password)
        self.users.update_password(int(user_id), hash_password(password, iterations=self._iterations))
        self.sessions.revoke_all_for_user(int(user_id))
        self.audit.log_user_manage(operator, str(record["username"]), "password_reset")
        return {"user_id": int(user_id), "username": str(record["username"]), "password": password}

    def ensure_default_users(self, defaults: list[dict[str, str]]) -> list[dict[str, Any]]:
        """初始化场景下按需创建默认账号，已存在的账号保持不变。"""
        created: list[dict[str, Any]] = []
        for item in defaults:
            username = item["username"]
            if self.users.exists(username):
                continue
            created.append(
                self.register(
                    username,
                    item["password"],
                    role=item.get("role", "auditor"),
                    display_name=item.get("display_name", username),
                    operator="system",
                )
            )
        return created
