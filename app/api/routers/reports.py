"""I4 检测报告接口：创建、获取、导出 JSON/PDF 与哈希校验。"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.deps import (
    get_current_context,
    get_detection_service,
    get_report_service,
    require_permission,
)
from app.api.schemas import ReportCreateRequest
from app.auth.models import PERM_RECORD_VIEW_ALL, PERM_REPORT_CREATE, PERM_REPORT_EXPORT, AuthContext
from app.services.detection import DetectionService
from app.services.report_service import ReportService

router = APIRouter(prefix="/api/reports", tags=["检测报告"])


@router.post("", status_code=status.HTTP_201_CREATED)
def create_report(
    payload: ReportCreateRequest,
    context: AuthContext = Depends(require_permission(PERM_REPORT_CREATE)),
    detection_service: DetectionService = Depends(get_detection_service),
    report_service: ReportService = Depends(get_report_service),
) -> dict:
    detection_service.get_detection(
        payload.detection_id,
        operator=context.username,
        can_view_all=context.has_permission(PERM_RECORD_VIEW_ALL),
    )
    return report_service.create_report(
        payload.detection_id,
        operator=context.username,
        title=payload.title,
    )


@router.get("")
def list_reports(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(require_permission(PERM_REPORT_CREATE)),
    report_service: ReportService = Depends(get_report_service),
) -> dict:
    return report_service.list_reports(
        operator=context.username,
        can_view_all=context.has_permission(PERM_RECORD_VIEW_ALL),
        limit=limit,
        offset=offset,
    )


@router.get("/{report_id}/verify")
def verify_report(
    report_id: int,
    expected_hash: str | None = Query(default=None),
    context: AuthContext = Depends(require_permission(PERM_REPORT_EXPORT)),
    report_service: ReportService = Depends(get_report_service),
) -> dict:
    return report_service.verify_report(
        report_id,
        expected_hash=expected_hash,
        operator=context.username,
        can_view_all=context.has_permission(PERM_RECORD_VIEW_ALL),
    )


@router.get("/{report_id}", response_model=None)
def get_report(
    report_id: int,
    format: Literal["detail", "json", "pdf"] = Query(default="detail"),
    context: AuthContext = Depends(require_permission(PERM_REPORT_EXPORT)),
    report_service: ReportService = Depends(get_report_service),
) -> Response | dict:
    can_view_all = context.has_permission(PERM_RECORD_VIEW_ALL)
    if format == "detail":
        return report_service.get_report(
            report_id,
            operator=context.username,
            can_view_all=can_view_all,
        )
    if format == "json":
        exported = report_service.export_json(
            report_id,
            operator=context.username,
            can_view_all=can_view_all,
        )
        headers = {
            "Content-Disposition": f'attachment; filename="{exported["filename"]}"',
            "X-Report-Hash": exported["content_hash"],
        }
        return Response(
            content=exported["bytes"],
            media_type="application/json; charset=utf-8",
            headers=headers,
        )
    exported = report_service.export_pdf(
        report_id,
        operator=context.username,
        can_view_all=can_view_all,
    )
    headers = {
        "Content-Disposition": f'attachment; filename="{exported["filename"]}"',
        "X-Report-Hash": exported["content_hash"],
    }
    return Response(
        content=exported["bytes"],
        media_type="application/pdf",
        headers=headers,
    )
