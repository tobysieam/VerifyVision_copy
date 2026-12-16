"""F4 真伪检测与 F5 检测记录服务：任务提交、推理执行、记录查询。"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

from app.audit.logger import AuditLogger
from app.data_utils.importer import ImageImporter
from app.db.connection import Database, get_database
from app.db.repositories import DetectionRepository, ImageRepository, TaskRepository
from app.errors import (
    NotFoundError,
    PermissionDeniedError,
    TaskFailedError,
    ValidationError,
)
from app.models.predictor import ModelPredictor, PredictorPool
from app.services.config_service import ConfigService
from app.services.task_queue import TaskQueue, get_task_queue

logger = logging.getLogger(__name__)


class DetectionService:
    """检测任务编排服务。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
        config_service: ConfigService | None = None,
        predictor_pool: PredictorPool | None = None,
        predictor_factory: Callable[[str], Any] | None = None,
        queue: TaskQueue | None = None,
        run_sync: bool = False,
        device: str = "cpu",
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.audit = audit or AuditLogger(self.db)
        self.config_service = config_service or ConfigService(self.db, settings=settings, audit=self.audit)
        self.images = ImageRepository(self.db)
        self.tasks = TaskRepository(self.db)
        self.detections = DetectionRepository(self.db)
        self.importer = ImageImporter(self.db, settings=settings, audit=self.audit)
        self.queue = queue or get_task_queue()
        self.run_sync = bool(run_sync)
        self.predictor_factory = predictor_factory
        self.predictor_pool = predictor_pool or PredictorPool(settings=settings, device=device)
        self.device = device

    # ---------- 预测器管理 ----------
    def _get_predictor(self, version: str) -> Any:
        if self.predictor_factory is not None:
            predictor = self.predictor_factory(version)
            if hasattr(predictor, "load") and hasattr(predictor, "is_loaded") and not predictor.is_loaded:
                predictor.load()
            return predictor
        predictor = self.predictor_pool.get(version)
        predictor.load()
        return predictor

    def _new_task_id(self) -> str:
        return f"T{uuid.uuid4().hex[:16]}"

    # ---------- 提交检测 ----------
    def submit_detection(
        self,
        *,
        image_hash: str | None = None,
        image_bytes: bytes | None = None,
        filename: str | None = None,
        source: str = "audit",
        case_id: int | None = None,
        operator: str = "system",
    ) -> dict[str, Any]:
        """提交单图检测任务；可直接上传字节流并自动完成入库判重。"""
        target_hash = image_hash
        if image_bytes is not None:
            item = self.importer.import_bytes(
                image_bytes,
                filename or "upload.png",
                source=source,
                case_id=case_id,
                operator=operator,
            )
            if item.status == "failed":
                raise ValidationError(item.message or "图片入库失败", error_code="image_import_failed")
            target_hash = item.image_hash
        if not target_hash:
            raise ValidationError("必须提供 image_hash 或图片内容")
        image = self.images.get(str(target_hash))
        if image is None:
            raise NotFoundError(f"图片不存在: {target_hash}")

        version_info = self.config_service.get_active_version_info()
        version = str(version_info["version"])
        weights_path = self.settings.resolve_path(str(version_info.get("weights", "")))
        if self.predictor_factory is None and not weights_path.exists():
            raise TaskFailedError(
                f"当前模型版本 {version} 的权重文件不存在: {weights_path}",
                error_code="model_weights_missing",
            )

        task_id = self._new_task_id()
        self.tasks.create(task_id, str(target_hash), operator)
        self.audit.log_detect_submit(operator, task_id, str(target_hash))
        if self.run_sync:
            self._execute_task(task_id)
        else:
            self.queue.submit(task_id, self._execute_task, task_id)
        return self.get_task(task_id, operator=operator, can_view_all=True)

    def submit_batch(
        self,
        image_hashes: list[str],
        *,
        operator: str = "system",
    ) -> dict[str, Any]:
        """批量提交已入库图片的检测任务。"""
        max_batch = self.config_service.get_max_batch_size()
        if len(image_hashes) > max_batch:
            raise ValidationError(
                f"批量检测数量 {len(image_hashes)} 超过上限 {max_batch}",
                error_code="batch_limit_exceeded",
            )
        tasks: list[dict[str, Any]] = []
        for image_hash in image_hashes:
            tasks.append(self.submit_detection(image_hash=image_hash, operator=operator))
        return {
            "total": len(tasks),
            "tasks": tasks,
        }

    # ---------- 任务执行 ----------
    def _execute_task(self, task_id: str) -> int | None:
        task = self.tasks.get(task_id)
        if task is None:
            return None
        if task.get("status") in ("succeeded", "failed"):
            return task.get("detection_id")
        self.tasks.mark_running(task_id)
        try:
            image = self.images.get(str(task["image_hash"]))
            if image is None:
                raise NotFoundError(f"图片不存在: {task['image_hash']}")
            version = self.config_service.get_active_version()
            predictor = self._get_predictor(version)
            image_path = self.settings.resolve_path(str(image["file_path"]))
            if not image_path.exists():
                raise NotFoundError(f"图片文件缺失: {image_path}")
            prediction = predictor.predict(image_path)
            detection = self.detections.insert(
                image_hash=str(task["image_hash"]),
                verdict=str(prediction.verdict),
                confidence=float(prediction.confidence),
                model_version=str(getattr(prediction, "model_version", version) or version),
            )
            self.tasks.mark_succeeded(task_id, int(detection["detection_id"]))
            self.audit.log_detect_complete(
                str(task["operator"]),
                task_id,
                int(detection["detection_id"]),
                str(prediction.verdict),
                float(prediction.confidence),
            )
            return int(detection["detection_id"])
        except Exception as exc:  # 单任务失败需落库并留痕，不能影响调度线程
            logger.exception("检测任务失败 task_id=%s", task_id)
            self.tasks.mark_failed(task_id, str(exc))
            self.audit.log_detect_failed(str(task["operator"]), task_id, str(exc))
            return None

    # ---------- 查询 ----------
    def get_task(
        self,
        task_id: str,
        *,
        operator: str | None = None,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        task = self.tasks.get_detailed(task_id)
        if task is None:
            raise NotFoundError(f"检测任务不存在: {task_id}")
        if not can_view_all and operator is not None and str(task["operator"]) != operator:
            raise PermissionDeniedError("无权查看他人提交的检测任务")
        return task

    def wait_for_task(self, task_id: str, *, timeout: float = 60.0, poll_interval: float = 0.05) -> dict[str, Any]:
        """轮询等待任务完成，返回包含检测结果的任务详情。"""
        deadline = time.time() + float(timeout)
        while True:
            task = self.tasks.get_detailed(task_id)
            if task is None:
                raise NotFoundError(f"检测任务不存在: {task_id}")
            if task.get("status") in ("succeeded", "failed"):
                return task
            if time.time() > deadline:
                raise TaskFailedError(f"等待检测任务超时: {task_id}", error_code="task_timeout")
            time.sleep(max(0.01, float(poll_interval)))

    def list_tasks(
        self,
        *,
        operator: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        records = self.tasks.list_tasks(operator=operator, status=status, limit=limit, offset=offset)
        return {
            "items": records,
            "total": self.tasks.count(operator=operator, status=status),
            "limit": int(limit),
            "offset": int(offset),
        }

    def get_detection(
        self,
        detection_id: int,
        *,
        operator: str | None = None,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        record = self.detections.get_detailed(int(detection_id))
        if record is None:
            raise NotFoundError(f"检测记录不存在: {detection_id}")
        if not can_view_all and operator is not None and str(record.get("operator") or "") != operator:
            raise PermissionDeniedError("无权查看他人的检测记录")
        return record

    def get_records_by_image(self, image_hash: str, *, limit: int = 50) -> list[dict[str, Any]]:
        return self.detections.list_by_image(image_hash, limit=limit)

    def list_records(
        self,
        *,
        verdict: str | None = None,
        model_version: str | None = None,
        operator: str | None = None,
        image_hash: str | None = None,
        source: str | None = None,
        keyword: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        confidence_below: float | None = None,
        pending_review: bool = False,
        reviewed: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        items = self.detections.list_records(
            verdict=verdict,
            model_version=model_version,
            operator=operator,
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
        total = self.detections.count_records(
            verdict=verdict,
            model_version=model_version,
            operator=operator,
            image_hash=image_hash,
            source=source,
            keyword=keyword,
            start_time=start_time,
            end_time=end_time,
            confidence_below=confidence_below,
            pending_review=pending_review,
            reviewed=reviewed,
        )
        return {
            "items": items,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
        }
