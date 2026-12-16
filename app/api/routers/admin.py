"""I5/I6 管理接口：配置、审计日志、概览、用户管理与案件管理。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import (
    get_app_settings,
    get_audit_logger,
    get_auth_service,
    get_config_service,
    get_current_context,
    get_db,
    get_statistics_service,
    require_permission,
)
from app.api.schemas import (
    CaseCreateRequest,
    ConfigUpdateRequest,
    ResetPasswordRequest,
    UserActiveUpdateRequest,
    UserRoleUpdateRequest,
)
from app.audit.logger import AuditLogger
from app.audit.statistics import StatisticsService
from app.auth.models import (
    PERM_AUDIT_VIEW,
    PERM_CASE_MANAGE,
    PERM_CONFIG_MODEL,
    PERM_CONFIG_READ,
    PERM_CONFIG_THRESHOLD,
    PERM_STATS_VIEW,
    PERM_USER_MANAGE,
    AuthContext,
)
from app.auth.service import AuthService
from app.config import Settings
from app.db.connection import Database
from app.db.repositories import CaseRepository
from app.errors import PermissionDeniedError, ValidationError
from app.services.config_service import ConfigService

router = APIRouter(prefix="/api/admin", tags=["后台管理"])
cases_router = APIRouter(prefix="/api/cases", tags=["案件管理"])


@router.get("/config")
def get_config(
    context: AuthContext = Depends(require_permission(PERM_CONFIG_READ)),
    config_service: ConfigService = Depends(get_config_service),
) -> dict:
    return {
        "effective": config_service.get_effective_config(),
        "versions": config_service.list_model_versions(),
    }


@router.put("/config")
def update_config(
    payload: ConfigUpdateRequest,
    context: AuthContext = Depends(require_permission(PERM_CONFIG_READ)),
    config_service: ConfigService = Depends(get_config_service),
) -> dict:
    changes = payload.to_changes()
    if not changes:
        raise ValidationError("至少提供一个需要更新的配置项")
    model_related = {"active_model_version", "max_batch_size"}
    if any(key in changes for key in model_related) and not context.has_permission(PERM_CONFIG_MODEL):
        raise PermissionDeniedError("只有系统管理员可以修改模型版本或批量检测预算")
    if "confidence_threshold" in changes and not (
        context.has_permission(PERM_CONFIG_THRESHOLD) or context.has_permission(PERM_CONFIG_MODEL)
    ):
        raise PermissionDeniedError("当前角色无权修改置信度阈值")
    effective = config_service.update_config(changes, operator=context.username)
    return {"message": "配置已更新", "effective": effective}


@router.post("/config/reset")
def reset_config(
    context: AuthContext = Depends(require_permission(PERM_CONFIG_MODEL)),
    config_service: ConfigService = Depends(get_config_service),
) -> dict:
    effective = config_service.reset_defaults(operator=context.username)
    return {"message": "已恢复默认配置", "effective": effective}


@router.get("/audit")
def query_audit(
    operator: str | None = Query(default=None),
    action: str | None = Query(default=None),
    result: str | None = Query(default=None),
    keyword: str | None = Query(default=None),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    context: AuthContext = Depends(require_permission(PERM_AUDIT_VIEW)),
    audit: AuditLogger = Depends(get_audit_logger),
    settings: Settings = Depends(get_app_settings),
) -> dict:
    page_result = audit.query_logs(
        operator=operator,
        action=action,
        result=result,
        keyword=keyword,
        start_time=start_time,
        end_time=end_time,
        page=page,
        page_size=page_size,
        max_page_size=int(settings.get("audit.max_page_size", 200)),
    )
    return {
        **page_result,
        "available_actions": audit.available_actions(),
        "available_operators": audit.available_operators(),
    }


@router.get("/overview")
def overview(
    days: int = Query(default=7, ge=1, le=30),
    context: AuthContext = Depends(require_permission(PERM_STATS_VIEW)),
    stats: StatisticsService = Depends(get_statistics_service),
    config_service: ConfigService = Depends(get_config_service),
    db: Database = Depends(get_db),
) -> dict:
    return {
        "overview": stats.overview(),
        "verdict_distribution": stats.verdict_distribution(),
        "model_distribution": stats.model_distribution(),
        "daily": stats.daily_detection_counts(days=days),
        "confidence_histogram": stats.confidence_histogram(bins=10),
        "audit_summary": stats.audit_summary(days=days),
        "config": config_service.get_effective_config(),
        "database": db.health_check(),
    }


@router.get("/users")
def list_users(
    role: str | None = Query(default=None),
    active_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(require_permission(PERM_USER_MANAGE)),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    return auth_service.list_users(role=role, active_only=active_only, limit=limit, offset=offset)


@router.put("/users/{user_id}/role")
def update_user_role(
    user_id: int,
    payload: UserRoleUpdateRequest,
    context: AuthContext = Depends(require_permission(PERM_USER_MANAGE)),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    user = auth_service.set_role(user_id, payload.role, operator=context.username)
    return {"message": "角色已更新", "user": user}


@router.put("/users/{user_id}/active")
def update_user_active(
    user_id: int,
    payload: UserActiveUpdateRequest,
    context: AuthContext = Depends(require_permission(PERM_USER_MANAGE)),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    user = auth_service.set_active(user_id, payload.is_active, operator=context.username)
    return {"message": "账号状态已更新", "user": user}


@router.post("/users/{user_id}/reset-password")
def reset_user_password(
    user_id: int,
    payload: ResetPasswordRequest,
    context: AuthContext = Depends(require_permission(PERM_USER_MANAGE)),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    result = auth_service.reset_password(
        user_id,
        new_password=payload.new_password,
        operator=context.username,
    )
    return {"message": "密码已重置", **result}


@cases_router.get("")
def list_cases(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(get_current_context),
    db: Database = Depends(get_db),
) -> dict:
    repository = CaseRepository(db)
    return {
        "items": repository.list_cases(status=status_filter, limit=limit, offset=offset),
        "total": repository.count(status=status_filter),
        "limit": limit,
        "offset": offset,
    }


@cases_router.post("", status_code=status.HTTP_201_CREATED)
def create_case(
    payload: CaseCreateRequest,
    context: AuthContext = Depends(require_permission(PERM_CASE_MANAGE)),
    db: Database = Depends(get_db),
) -> dict:
    repository = CaseRepository(db)
    try:
        return repository.create(
            payload.case_no,
            payload.title,
            payload.description,
            created_by=context.username,
        )
    except Exception as exc:
        if "UNIQUE" in str(exc).upper():
            raise ValidationError(f"案件编号已存在: {payload.case_no}") from exc
        raise
