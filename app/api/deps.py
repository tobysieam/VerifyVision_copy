"""FastAPI 依赖注入：数据库、配置、认证上下文与业务服务。"""

from __future__ import annotations

from fastapi import Depends, Header, Query

from app.audit.logger import AuditLogger
from app.audit.statistics import StatisticsService
from app.auth.models import (
    PERM_RECORD_VIEW_ALL,
    AuthContext,
)
from app.auth.service import AuthService
from app.config import Settings, get_settings
from app.db.connection import Database, get_database
from app.errors import AuthenticationError
from app.models.predictor import PredictorPool
from app.services.config_service import ConfigService
from app.services.detection import DetectionService
from app.services.report_service import ReportService
from app.services.review import ReviewService

_PREDICTOR_POOL: PredictorPool | None = None


def get_db() -> Database:
    return get_database()


def get_app_settings() -> Settings:
    return get_settings()


def get_audit_logger(db: Database = Depends(get_db)) -> AuditLogger:
    return AuditLogger(db)


def get_auth_service(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> AuthService:
    return AuthService(db, settings=settings, audit=audit)


def get_config_service(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> ConfigService:
    return ConfigService(db, settings=settings, audit=audit)


def get_predictor_pool(
    settings: Settings = Depends(get_app_settings),
) -> PredictorPool:
    global _PREDICTOR_POOL
    if _PREDICTOR_POOL is None:
        _PREDICTOR_POOL = PredictorPool(settings=settings, device="cpu")
    return _PREDICTOR_POOL


def reset_predictor_pool() -> None:
    global _PREDICTOR_POOL
    if _PREDICTOR_POOL is not None:
        _PREDICTOR_POOL.clear()
    _PREDICTOR_POOL = None


def get_detection_service(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
    config_service: ConfigService = Depends(get_config_service),
    predictor_pool: PredictorPool = Depends(get_predictor_pool),
) -> DetectionService:
    return DetectionService(
        db,
        settings=settings,
        audit=audit,
        config_service=config_service,
        predictor_pool=predictor_pool,
    )


def get_review_service(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
    config_service: ConfigService = Depends(get_config_service),
) -> ReviewService:
    return ReviewService(db, settings=settings, audit=audit, config_service=config_service)


def get_report_service(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> ReportService:
    return ReportService(db, settings=settings, audit=audit)


def get_statistics_service(db: Database = Depends(get_db)) -> StatisticsService:
    return StatisticsService(db)


def get_bearer_token(
    authorization: str | None = Header(default=None, description="Bearer <token>"),
    token: str | None = Query(default=None, description="查询参数令牌（便于下载链接）"),
) -> str:
    if authorization:
        value = authorization.strip()
        if value.lower().startswith("bearer "):
            value = value[7:].strip()
        if value:
            return value
    if token:
        return token.strip()
    raise AuthenticationError("未提供登录令牌", error_code="token_missing")


def get_current_context(
    token: str = Depends(get_bearer_token),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthContext:
    return auth_service.authenticate(token)


def require_permission(permission: str):
    """生成校验指定权限点的依赖。"""

    def _dependency(context: AuthContext = Depends(get_current_context)) -> AuthContext:
        context.require_permission(permission)
        return context

    return _dependency


def has_view_all(context: AuthContext) -> bool:
    return context.has_permission(PERM_RECORD_VIEW_ALL)
