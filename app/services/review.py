"""F7 人工复核服务：低置信度结果查询与复核备注。"""

from __future__ import annotations

from typing import Any

from app.audit.logger import AuditLogger
from app.db.connection import Database, get_database
from app.db.repositories import DetectionRepository, ReviewRepository
from app.errors import NotFoundError, ValidationError
from app.services.config_service import ConfigService

VALID_FINAL_VERDICTS: tuple[str, ...] = ("real", "forged")
MAX_NOTE_LENGTH = 500


class ReviewService:
    """审核员对低置信度检测结果进行最终判定与备注。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
        config_service: ConfigService | None = None,
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.audit = audit or AuditLogger(self.db)
        self.config_service = config_service or ConfigService(self.db, settings=settings, audit=self.audit)
        self.detections = DetectionRepository(self.db)
        self.reviews = ReviewRepository(self.db)

    def low_confidence_threshold(self) -> float:
        return float(self.config_service.get_confidence_threshold())

    def list_low_confidence(
        self,
        *,
        include_reviewed: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """查询置信度低于阈值的检测记录，可按是否已复核过滤。"""
        threshold = self.low_confidence_threshold()
        reviewed_filter = None if include_reviewed else False
        records = self.detections.list_records(
            confidence_below=threshold,
            reviewed=reviewed_filter,
            limit=limit,
            offset=offset,
        )
        total = self.detections.count_records(
            confidence_below=threshold,
            reviewed=reviewed_filter,
        )
        return {
            "items": records,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
            "threshold": threshold,
        }

    def list_pending(self, *, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        """查询待复核队列：低置信度且尚未复核的记录。"""
        threshold = self.low_confidence_threshold()
        records = self.detections.list_records(
            confidence_below=threshold,
            pending_review=True,
            limit=limit,
            offset=offset,
        )
        total = self.detections.count_records(
            confidence_below=threshold,
            pending_review=True,
        )
        return {
            "items": records,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
            "threshold": threshold,
        }

    def submit_review(
        self,
        detection_id: int,
        final_verdict: str,
        note: str = "",
        *,
        reviewer: str,
    ) -> dict[str, Any]:
        """提交人工复核结果并写入审计日志。"""
        verdict = (final_verdict or "").strip().lower()
        if verdict not in VALID_FINAL_VERDICTS:
            raise ValidationError(
                f"最终判定只能是 real 或 forged，收到: {final_verdict}",
                details={"allowed": list(VALID_FINAL_VERDICTS)},
            )
        clean_note = (note or "").strip()
        if len(clean_note) > MAX_NOTE_LENGTH:
            raise ValidationError(f"复核备注不能超过 {MAX_NOTE_LENGTH} 字")
        detection = self.detections.get(int(detection_id))
        if detection is None:
            raise NotFoundError(f"检测记录不存在: {detection_id}")
        threshold = self.low_confidence_threshold()
        confidence = float(detection["confidence"])
        if confidence >= threshold:
            raise ValidationError(
                f"该检测结果置信度 {confidence:.4f} 不低于阈值 {threshold:.2f}，无需人工复核",
                error_code="review_not_required",
            )
        record = self.reviews.upsert(int(detection_id), reviewer, verdict, clean_note)
        self.audit.log_review(reviewer, int(detection_id), verdict)
        detailed = self.detections.get_detailed(int(detection_id)) or {}
        return {
            "review": record,
            "detection": detailed,
        }

    def get_review(self, detection_id: int) -> dict[str, Any]:
        record = self.reviews.get_by_detection(int(detection_id))
        if record is None:
            raise NotFoundError(f"该检测记录尚无复核信息: {detection_id}")
        return record

    def list_reviews(self, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        records = self.reviews.list_reviews(limit=limit, offset=offset)
        return {
            "items": records,
            "total": self.reviews.count(),
            "limit": int(limit),
            "offset": int(offset),
        }
