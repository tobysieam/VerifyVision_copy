"""F2 图片入库相关接口。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app.api.deps import (
    get_app_settings,
    get_audit_logger,
    get_current_context,
    get_db,
    require_permission,
)
from app.audit.logger import AuditLogger
from app.auth.models import PERM_IMAGE_IMPORT, AuthContext
from app.config import Settings
from app.data_utils.importer import ImageImporter
from app.db.connection import Database
from app.errors import ValidationError

router = APIRouter(prefix="/api/images", tags=["图片入库"])


def _parse_case_id(raw: str | int | None) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"非法案件编号: {raw}") from exc


@router.post("/import")
async def import_images(
    files: list[UploadFile] = File(..., description="一个或多个待入库图片文件"),
    source: str = Form(default="audit", description="来源：audit/forensics/crawl/api"),
    case_id: str | None = Form(default=None, description="可选案件编号"),
    context: AuthContext = Depends(require_permission(PERM_IMAGE_IMPORT)),
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> dict:
    if not files:
        raise ValidationError("至少上传一个图片文件")
    max_batch = int(settings.get("detection.max_batch_size", 200))
    if len(files) > max_batch:
        raise ValidationError(f"单次导入数量 {len(files)} 超过上限 {max_batch}")
    payloads: list[tuple[str, bytes]] = []
    for upload in files:
        data = await upload.read()
        payloads.append((upload.filename or "upload.bin", data))
    importer = ImageImporter(db, settings=settings, audit=audit)
    result = importer.import_upload_files(
        payloads,
        source=source,
        case_id=_parse_case_id(case_id),
        operator=context.username,
    )
    return result.to_dict()


@router.get("")
def list_images(
    source: str | None = Query(default=None),
    case_id: int | None = Query(default=None),
    keyword: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(get_current_context),
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> dict:
    importer = ImageImporter(db, settings=settings, audit=audit)
    return importer.list_images(source=source, case_id=case_id, keyword=keyword, limit=limit, offset=offset)


@router.get("/{image_hash}")
def get_image(
    image_hash: str,
    context: AuthContext = Depends(get_current_context),
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> dict:
    importer = ImageImporter(db, settings=settings, audit=audit)
    return importer.get_image(image_hash)
