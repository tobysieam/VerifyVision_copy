"""F5 检测记录查询与 F7 人工复核接口。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import (
    get_config_service,
    get_current_context,
    get_detection_service,
    get_review_service,
    require_permission,
)
from app.api.schemas import ReviewSubmitRequest
from app.auth.models import (
    PERM_RECORD_VIEW_ALL,
    PERM_RECORD_VIEW_OWN,
    PERM_REVIEW_SUBMIT,
    AuthContext,
)
from app.services.config_service import ConfigService
from app.services.detection import DetectionService
from app.services.review import ReviewService

router = APIRouter(prefix="/api", tags=["检测记录与复核"])


@router.get("/records")
def list_records(
    verdict: str | None = Query(default=None),
    model_version: str | None = Query(default=None),
    operator: str | None = Query(default=None),
    image_hash: str | None = Query(default=None),
    source: str | None = Query(default=None),
    keyword: str | None = Query(default=None),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
    low_confidence: bool = Query(default=False),
    pending_review: bool = Query(default=False),
    reviewed: bool | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(require_permission(PERM_RECORD_VIEW_OWN)),
    service: DetectionService = Depends(get_detection_service),
    config_service: ConfigService = Depends(get_config_service),
) -> dict:
    can_view_all = context.has_permission(PERM_RECORD_VIEW_ALL)
    effective_operator = operator if can_view_all else context.username
    confidence_below = config_service.get_confidence_threshold() if low_confidence else None
    return service.list_records(
        verdict=verdict,
        model_version=model_version,
        operator=effective_operator,
        image_hash=image_hash,
        source=source,
        keyword=keyword,
        start_time=start_time,
        end_time=end_time,
        confidence_below=confidence_below,
        pending_review=pending_review,
        reviewed=reviewed,
        limit=limit,
        offset=offset,
    )


@router.get("/records/{detection_id}")
def get_record(
    detection_id: int,
    context: AuthContext = Depends(require_permission(PERM_RECORD_VIEW_OWN)),
    service: DetectionService = Depends(get_detection_service),
) -> dict:
    return service.get_detection(
        detection_id,
        operator=context.username,
        can_view_all=context.has_permission(PERM_RECORD_VIEW_ALL),
    )


@router.get("/reviews/pending")
def list_pending_reviews(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(require_permission(PERM_REVIEW_SUBMIT)),
    service: ReviewService = Depends(get_review_service),
) -> dict:
    return service.list_pending(limit=limit, offset=offset)


@router.get("/reviews/low-confidence")
def list_low_confidence(
    include_reviewed: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(require_permission(PERM_REVIEW_SUBMIT)),
    service: ReviewService = Depends(get_review_service),
) -> dict:
    return service.list_low_confidence(include_reviewed=include_reviewed, limit=limit, offset=offset)


@router.post("/reviews/{detection_id}")
def submit_review(
    detection_id: int,
    payload: ReviewSubmitRequest,
    context: AuthContext = Depends(require_permission(PERM_REVIEW_SUBMIT)),
    service: ReviewService = Depends(get_review_service),
) -> dict:
    return service.submit_review(
        detection_id,
        payload.final_verdict,
        payload.note,
        reviewer=context.username,
    )
