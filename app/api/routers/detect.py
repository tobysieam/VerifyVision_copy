"""I2/I3 检测任务接口。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.deps import (
    get_current_context,
    get_detection_service,
    require_permission,
)
from app.api.schemas import BatchDetectRequest, DetectRequest
from app.auth.models import PERM_DETECT_SUBMIT, PERM_RECORD_VIEW_ALL, AuthContext
from app.errors import ValidationError
from app.services.detection import DetectionService

router = APIRouter(prefix="/api/detect", tags=["真伪检测"])


@router.post("", status_code=202)
def submit_detection(
    payload: DetectRequest,
    context: AuthContext = Depends(require_permission(PERM_DETECT_SUBMIT)),
    service: DetectionService = Depends(get_detection_service),
) -> dict:
    task = service.submit_detection(
        image_hash=payload.image_hash,
        source=payload.source,
        case_id=payload.case_id,
        operator=context.username,
    )
    return {"task_id": task["task_id"], "status": task["status"], "task": task}


@router.post("/upload", status_code=202)
async def submit_detection_upload(
    file: UploadFile = File(..., description="待检图片"),
    source: str = Form(default="api"),
    context: AuthContext = Depends(require_permission(PERM_DETECT_SUBMIT)),
    service: DetectionService = Depends(get_detection_service),
) -> dict:
    data = await file.read()
    if not data:
        raise ValidationError("上传文件为空")
    task = service.submit_detection(
        image_bytes=data,
        filename=file.filename or "upload.png",
        source=source,
        operator=context.username,
    )
    return {"task_id": task["task_id"], "status": task["status"], "task": task}


@router.post("/batch", status_code=202)
def submit_batch_detection(
    payload: BatchDetectRequest,
    context: AuthContext = Depends(require_permission(PERM_DETECT_SUBMIT)),
    service: DetectionService = Depends(get_detection_service),
) -> dict:
    result = service.submit_batch(payload.image_hashes, operator=context.username)
    return {
        "total": result["total"],
        "tasks": [
            {"task_id": task["task_id"], "status": task["status"], "image_hash": task.get("image_hash")}
            for task in result["tasks"]
        ],
    }


@router.get("/{task_id}")
def get_detection_task(
    task_id: str,
    context: AuthContext = Depends(get_current_context),
    service: DetectionService = Depends(get_detection_service),
) -> dict:
    can_view_all = context.has_permission(PERM_RECORD_VIEW_ALL)
    return service.get_task(task_id, operator=context.username, can_view_all=can_view_all)
