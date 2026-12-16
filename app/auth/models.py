"""认证领域模型：角色、权限矩阵与用户/会话上下文。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.errors import PermissionDeniedError

ROLE_AUDITOR = "auditor"
ROLE_INVESTIGATOR = "investigator"
ROLE_ADMIN = "admin"

VALID_ROLES: tuple[str, ...] = (ROLE_AUDITOR, ROLE_INVESTIGATOR, ROLE_ADMIN)

ROLE_LABELS: dict[str, str] = {
    ROLE_AUDITOR: "审核员",
    ROLE_INVESTIGATOR: "取证人员",
    ROLE_ADMIN: "系统管理员",
}

# 权限点定义
PERM_IMAGE_IMPORT = "image:import"
PERM_DETECT_SUBMIT = "detect:submit"
PERM_RECORD_VIEW_ALL = "record:view_all"
PERM_RECORD_VIEW_OWN = "record:view_own"
PERM_REPORT_CREATE = "report:create"
PERM_REPORT_EXPORT = "report:export"
PERM_REVIEW_SUBMIT = "review:submit"
PERM_CONFIG_READ = "config:read"
PERM_CONFIG_THRESHOLD = "config:update_threshold"
PERM_CONFIG_MODEL = "config:update_model"
PERM_USER_MANAGE = "user:manage"
PERM_AUDIT_VIEW = "audit:view"
PERM_STATS_VIEW = "stats:view"
PERM_CASE_MANAGE = "case:manage"

ALL_PERMISSIONS: frozenset[str] = frozenset(
    {
        PERM_IMAGE_IMPORT,
        PERM_DETECT_SUBMIT,
        PERM_RECORD_VIEW_ALL,
        PERM_RECORD_VIEW_OWN,
        PERM_REPORT_CREATE,
        PERM_REPORT_EXPORT,
        PERM_REVIEW_SUBMIT,
        PERM_CONFIG_READ,
        PERM_CONFIG_THRESHOLD,
        PERM_CONFIG_MODEL,
        PERM_USER_MANAGE,
        PERM_AUDIT_VIEW,
        PERM_STATS_VIEW,
        PERM_CASE_MANAGE,
    }
)

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    ROLE_AUDITOR: frozenset(
        {
            PERM_IMAGE_IMPORT,
            PERM_DETECT_SUBMIT,
            PERM_RECORD_VIEW_ALL,
            PERM_RECORD_VIEW_OWN,
            PERM_REPORT_CREATE,
            PERM_REPORT_EXPORT,
            PERM_REVIEW_SUBMIT,
            PERM_CONFIG_READ,
            PERM_CONFIG_THRESHOLD,
            PERM_STATS_VIEW,
            PERM_CASE_MANAGE,
        }
    ),
    ROLE_INVESTIGATOR: frozenset(
        {
            PERM_IMAGE_IMPORT,
            PERM_DETECT_SUBMIT,
            PERM_RECORD_VIEW_OWN,
            PERM_REPORT_CREATE,
            PERM_REPORT_EXPORT,
            PERM_CONFIG_READ,
        }
    ),
    ROLE_ADMIN: ALL_PERMISSIONS,
}


@dataclass(frozen=True)
class User:
    """对外可见的用户信息对象，不包含密码哈希。"""

    user_id: int
    username: str
    role: str
    display_name: str
    is_active: bool
    created_at: str
    locked_until: str | None = None
    failed_attempts: int = 0

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "User":
        return cls(
            user_id=int(record["user_id"]),
            username=str(record["username"]),
            role=str(record["role"]),
            display_name=str(record.get("display_name") or record["username"]),
            is_active=bool(record.get("is_active", 1)),
            created_at=str(record.get("created_at") or ""),
            locked_until=record.get("locked_until"),
            failed_attempts=int(record.get("failed_attempts") or 0),
        )

    @property
    def role_label(self) -> str:
        return ROLE_LABELS.get(self.role, self.role)

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    def permissions(self) -> frozenset[str]:
        return ROLE_PERMISSIONS.get(self.role, frozenset())

    def has_permission(self, permission: str) -> bool:
        return permission in self.permissions()

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "role": self.role,
            "role_label": self.role_label,
            "display_name": self.display_name,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "permissions": sorted(self.permissions()),
        }


@dataclass(frozen=True)
class AuthContext:
    """一次已认证请求的上下文，供接口依赖注入使用。"""

    user: User
    token_hash: str
    expires_at: str
    client_info: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def has_permission(self, permission: str) -> bool:
        return self.user.has_permission(permission)

    def require_permission(self, permission: str) -> None:
        if not self.has_permission(permission):
            raise PermissionDeniedError(
                f"当前角色（{self.user.role_label}）无权执行该操作",
                details={"required_permission": permission, "role": self.user.role},
            )

    @property
    def username(self) -> str:
        return self.user.username

    @property
    def is_admin(self) -> bool:
        return self.user.is_admin

    def to_dict(self) -> dict[str, Any]:
        return {
            "user": self.user.to_dict(),
            "expires_at": self.expires_at,
        }


def role_has_permission(role: str, permission: str) -> bool:
    """检查指定角色是否拥有某权限点。"""
    return permission in ROLE_PERMISSIONS.get(role, frozenset())
