"""审计日志写入与查询封装（F9）。"""

from __future__ import annotations

from typing import Any

from app.db.connection import Database, get_database
from app.db.repositories import AuditRepository


class AuditAction:
    """审计动作常量，统一文案便于前端筛选与统计。"""

    REGISTER = "auth.register"
    LOGIN = "auth.login"
    LOGIN_FAILED = "auth.login_failed"
    LOGOUT = "auth.logout"
    PASSWORD_CHANGE = "auth.password_change"
    USER_CREATE = "user.create"
    USER_UPDATE = "user.update"
    IMAGE_IMPORT = "image.import"
    DETECT_SUBMIT = "detect.submit"
    DETECT_BATCH = "detect.batch_submit"
    DETECT_COMPLETE = "detect.complete"
    DETECT_FAILED = "detect.failed"
    REVIEW_SUBMIT = "review.submit"
    REPORT_CREATE = "report.create"
    REPORT_EXPORT_JSON = "report.export_json"
    REPORT_EXPORT_PDF = "report.export_pdf"
    CONFIG_UPDATE = "config.update"
    MODEL_SWITCH = "config.model_switch"


class AuditLogger:
    """审计写入器，任何关键业务操作均可通过它留痕。"""

    def __init__(self, db: Database | None = None, *, enabled: bool | None = None) -> None:
        self.db = db or get_database()
        self.repository = AuditRepository(self.db)
        if enabled is None:
            try:
                from app.config import get_settings

                enabled = bool(get_settings().get("audit.enabled", True))
            except Exception:
                enabled = True
        self.enabled = enabled

    def record(
        self,
        operator: str,
        action: str,
        target: str | None = None,
        result: str = "success",
    ) -> int:
        """写入一条审计日志，返回 log_id；禁用时返回 0。"""
        if not self.enabled:
            return 0
        target_text = str(target) if target is not None else None
        return self.repository.insert(operator or "anonymous", action, target_text, result)

    # ---------- 业务语义便捷方法 ----------
    def log_register(self, username: str, role: str) -> int:
        return self.record(username, AuditAction.REGISTER, f"user:{username},role:{role}")

    def log_login(self, username: str, success: bool, reason: str = "") -> int:
        if success:
            return self.record(username, AuditAction.LOGIN, f"user:{username}", "success")
        detail = f"user:{username}" + (f",reason:{reason}" if reason else "")
        return self.record(username, AuditAction.LOGIN_FAILED, detail, "failure")

    def log_logout(self, username: str) -> int:
        return self.record(username, AuditAction.LOGOUT, f"user:{username}")

    def log_image_import(
        self,
        operator: str,
        imported: int,
        duplicated: int,
        failed: int,
        source: str,
    ) -> int:
        target = f"source:{source},imported:{imported},duplicated:{duplicated},failed:{failed}"
        return self.record(operator, AuditAction.IMAGE_IMPORT, target)

    def log_detect_submit(self, operator: str, task_id: str, image_hash: str) -> int:
        return self.record(operator, AuditAction.DETECT_SUBMIT, f"task:{task_id},image:{image_hash}")

    def log_detect_complete(
        self,
        operator: str,
        task_id: str,
        detection_id: int,
        verdict: str,
        confidence: float,
    ) -> int:
        target = f"task:{task_id},detection:{detection_id},verdict:{verdict},confidence:{confidence:.4f}"
        return self.record(operator, AuditAction.DETECT_COMPLETE, target)

    def log_detect_failed(self, operator: str, task_id: str, reason: str) -> int:
        return self.record(operator, AuditAction.DETECT_FAILED, f"task:{task_id},reason:{reason}", "failure")

    def log_review(self, operator: str, detection_id: int, final_verdict: str) -> int:
        return self.record(
            operator,
            AuditAction.REVIEW_SUBMIT,
            f"detection:{detection_id},final:{final_verdict}",
        )

    def log_report_create(self, operator: str, report_id: int, report_no: str) -> int:
        return self.record(operator, AuditAction.REPORT_CREATE, f"report:{report_id},no:{report_no}")

    def log_report_export(self, operator: str, report_id: int, fmt: str) -> int:
        action = AuditAction.REPORT_EXPORT_PDF if fmt.lower() == "pdf" else AuditAction.REPORT_EXPORT_JSON
        return self.record(operator, action, f"report:{report_id},format:{fmt.lower()}")

    def log_config_update(self, operator: str, summary: str) -> int:
        return self.record(operator, AuditAction.CONFIG_UPDATE, summary)

    def log_user_manage(self, operator: str, target_user: str, change: str) -> int:
        return self.record(operator, AuditAction.USER_UPDATE, f"user:{target_user},change:{change}")

    # ---------- 查询 ----------
    def query_logs(
        self,
        *,
        operator: str | None = None,
        action: str | None = None,
        result: str | None = None,
        keyword: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        page: int = 1,
        page_size: int = 50,
        max_page_size: int = 200,
    ) -> dict[str, Any]:
        """分页查询审计日志，返回统一分页结构。"""
        page = max(1, int(page))
        page_size = min(max(1, int(page_size)), max(1, int(max_page_size)))
        offset = (page - 1) * page_size
        filters = {
            "operator": operator or None,
            "action": action or None,
            "result": result or None,
            "keyword": keyword or None,
            "start_time": start_time or None,
            "end_time": end_time or None,
        }
        items = self.repository.query(**filters, limit=page_size, offset=offset)
        total = self.repository.count(**filters)
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": (total + page_size - 1) // page_size if total else 0,
        }

    def available_actions(self) -> list[str]:
        return self.repository.distinct_actions()

    def available_operators(self) -> list[str]:
        return self.repository.distinct_operators()
