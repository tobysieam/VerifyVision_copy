"""F6 检测报告服务：报告生成、JSON/PDF 导出与完整性校验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app import __version__
from app.audit.logger import AuditAction, AuditLogger
from app.db.connection import Database, get_database, now_db_time, utc_now
from app.db.repositories import DetectionRepository, ReportRepository
from app.errors import NotFoundError, PermissionDeniedError, ValidationError
from app.models.registry import resolve_version
from app.reports.integrity import attach_integrity, verify_integrity
from app.reports.json_export import read_json_file, to_json_bytes, write_json_file
from app.reports.pdf_export import build_pdf_bytes, write_pdf_file

VERDICT_LABELS: dict[str, str] = {"real": "真实", "forged": "伪造"}


class ReportService:
    """检测报告生成与导出服务。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.audit = audit or AuditLogger(self.db)
        self.reports = ReportRepository(self.db)
        self.detections = DetectionRepository(self.db)

    # ---------- 路径工具 ----------
    @property
    def reports_dir(self) -> Path:
        directory = self.settings.reports_dir
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _stored_path(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.settings.root_dir))
        except ValueError:
            return str(path.resolve())

    def _backbone_for_version(self, version: str) -> str:
        try:
            info = resolve_version(str(version), settings=self.settings)
            return str(info.get("backbone", "unknown"))
        except Exception:
            return "unknown"

    # ---------- 构建报告内容 ----------
    def _build_payload(
        self,
        detail: dict[str, Any],
        report_no: str,
        title: str,
        operator: str,
    ) -> dict[str, Any]:
        verdict = str(detail.get("verdict"))
        confidence = float(detail.get("confidence") or 0.0)
        forged_probability = confidence if verdict == "forged" else 1.0 - confidence
        review = None
        if detail.get("review_id"):
            review = {
                "reviewer": detail.get("reviewer"),
                "final_verdict": detail.get("final_verdict"),
                "note": detail.get("review_note") or "",
                "updated_at": detail.get("review_updated_at"),
            }
        payload: dict[str, Any] = {
            "report_no": report_no,
            "title": title,
            "generated_at": now_db_time(),
            "generator": {"name": self.settings.app_name, "version": __version__},
            "operator": operator or detail.get("operator") or "system",
            "image": {
                "image_hash": detail.get("image_hash"),
                "width": detail.get("width"),
                "height": detail.get("height"),
                "source": detail.get("source"),
                "case_id": detail.get("case_id"),
                "created_at": detail.get("image_created_at"),
            },
            "detection": {
                "detection_id": int(detail["detection_id"]),
                "verdict": verdict,
                "verdict_label": VERDICT_LABELS.get(verdict, verdict),
                "confidence": round(confidence, 6),
                "forged_probability": round(float(forged_probability), 6),
                "model_version": detail.get("model_version"),
                "backbone": self._backbone_for_version(str(detail.get("model_version") or "")),
                "created_at": detail.get("detected_at"),
            },
            "review": review,
        }
        return attach_integrity(payload)

    def _report_meta(self, record: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "report_id",
            "detection_id",
            "report_no",
            "title",
            "content_hash",
            "json_path",
            "pdf_path",
            "created_by",
            "created_at",
        )
        meta = {key: record.get(key) for key in keys}
        meta["operator"] = record.get("operator")
        meta["verdict"] = record.get("verdict")
        meta["confidence"] = record.get("confidence")
        meta["model_version"] = record.get("model_version")
        meta["image_hash"] = record.get("image_hash")
        return meta

    # ---------- 生成报告 ----------
    def create_report(
        self,
        detection_id: int,
        *,
        operator: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        """为一条检测记录生成报告；若已存在则直接返回已有报告。"""
        detail = self.detections.get_detailed(int(detection_id))
        if detail is None:
            raise NotFoundError(f"检测记录不存在: {detection_id}")
        existing = self.reports.get_by_detection(int(detection_id))
        if existing is not None:
            meta = self._report_meta(existing)
            meta["created"] = False
            return meta

        report_title = (title or "").strip() or "图像伪造检测报告"
        report_no = f"RPT-{utc_now().strftime('%Y%m%d')}-{int(detection_id):06d}"
        payload = self._build_payload(detail, report_no, report_title, operator)
        content_hash = payload["integrity"]["content_hash"]

        json_file = self.reports_dir / f"{report_no}.json"
        write_json_file(json_file, payload)
        stored_json = self._stored_path(json_file)
        record = self.reports.create(
            detection_id=int(detection_id),
            report_no=report_no,
            title=report_title,
            content_hash=content_hash,
            created_by=operator,
            json_path=stored_json,
        )
        self.audit.log_report_create(operator, int(record["report_id"]), report_no)
        meta = self._report_meta(record)
        meta["created"] = True
        meta["detection"] = detail
        return meta

    def _get_record_checked(
        self,
        report_id: int,
        *,
        operator: str | None,
        can_view_all: bool,
    ) -> dict[str, Any]:
        record = self.reports.get_detailed(int(report_id))
        if record is None:
            raise NotFoundError(f"报告不存在: {report_id}")
        if not can_view_all and operator is not None:
            owner = str(record.get("operator") or record.get("created_by") or "")
            if owner and owner != operator:
                raise PermissionDeniedError("无权访问他人的检测报告")
        return record

    def _load_payload(self, record: dict[str, Any]) -> dict[str, Any]:
        json_path = str(record.get("json_path") or "")
        if not json_path:
            raise ValidationError("报告缺少 JSON 存储路径", error_code="report_file_missing")
        path = self.settings.resolve_path(json_path)
        if not path.exists():
            raise NotFoundError(f"报告文件不存在: {path}", error_code="report_file_missing")
        payload = read_json_file(path)
        return payload

    def get_report(
        self,
        report_id: int,
        *,
        operator: str | None = None,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        """获取报告元数据、内容与完整性校验结果。"""
        record = self._get_record_checked(report_id, operator=operator, can_view_all=can_view_all)
        payload = self._load_payload(record)
        verification = verify_integrity(payload, expected_hash=str(record["content_hash"]))
        return {
            "report": self._report_meta(record),
            "payload": payload,
            "verification": verification,
            "detection": {
                "detection_id": record.get("detection_id"),
                "verdict": record.get("verdict"),
                "confidence": record.get("confidence"),
                "model_version": record.get("model_version"),
                "image_hash": record.get("image_hash"),
                "task_id": record.get("task_id"),
                "operator": record.get("operator"),
            },
        }

    # ---------- 导出 ----------
    def export_json(
        self,
        report_id: int,
        *,
        operator: str,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        """导出 JSON 报告，返回字节内容与摘要信息。"""
        record = self._get_record_checked(report_id, operator=operator, can_view_all=can_view_all)
        payload = self._load_payload(record)
        verification = verify_integrity(payload, expected_hash=str(record["content_hash"]))
        if not verification["valid"]:
            raise ValidationError("报告完整性校验失败，拒绝导出", error_code="report_integrity_failed")
        enriched = attach_integrity(payload)
        json_bytes = to_json_bytes(enriched)
        json_file = self.reports_dir / f"{record['report_no']}.json"
        json_file.write_bytes(json_bytes)
        self.reports.update_paths(int(record["report_id"]), json_path=self._stored_path(json_file))
        self.audit.log_report_export(operator, int(report_id), "json")
        return {
            "report_id": int(report_id),
            "report_no": record["report_no"],
            "format": "json",
            "filename": f"{record['report_no']}.json",
            "content_hash": enriched["integrity"]["content_hash"],
            "bytes": json_bytes,
            "content": enriched,
        }

    def export_pdf(
        self,
        report_id: int,
        *,
        operator: str,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        """导出 PDF 报告并保存到报告目录。"""
        record = self._get_record_checked(report_id, operator=operator, can_view_all=can_view_all)
        payload = self._load_payload(record)
        verification = verify_integrity(payload, expected_hash=str(record["content_hash"]))
        if not verification["valid"]:
            raise ValidationError("报告完整性校验失败，拒绝导出", error_code="report_integrity_failed")
        pdf_file = self.reports_dir / f"{record['report_no']}.pdf"
        write_pdf_file(pdf_file, payload)
        self.reports.update_paths(int(record["report_id"]), pdf_path=self._stored_path(pdf_file))
        self.audit.log_report_export(operator, int(report_id), "pdf")
        return {
            "report_id": int(report_id),
            "report_no": record["report_no"],
            "format": "pdf",
            "filename": f"{record['report_no']}.pdf",
            "content_hash": payload["integrity"]["content_hash"],
            "bytes": pdf_file.read_bytes(),
            "path": self._stored_path(pdf_file),
        }

    def verify_report(
        self,
        report_id: int,
        *,
        expected_hash: str | None = None,
        operator: str | None = None,
        can_view_all: bool = False,
    ) -> dict[str, Any]:
        """校验报告 JSON 内容哈希是否一致。"""
        record = self._get_record_checked(report_id, operator=operator, can_view_all=can_view_all)
        payload = self._load_payload(record)
        target_hash = expected_hash or str(record["content_hash"])
        verification = verify_integrity(payload, expected_hash=target_hash)
        verification["report_id"] = int(report_id)
        verification["report_no"] = record["report_no"]
        verification["stored_hash"] = record["content_hash"]
        verification["valid"] = bool(
            verification["valid"] and verification["stored_hash"] == verification["computed_hash"]
        )
        return verification

    def list_reports(
        self,
        *,
        operator: str | None = None,
        can_view_all: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        filter_creator = None if can_view_all else operator
        records = self.reports.list_reports(created_by=filter_creator, limit=limit, offset=offset)
        return {
            "items": [self._report_meta(record) for record in records],
            "total": self.reports.count(created_by=filter_creator),
            "limit": int(limit),
            "offset": int(offset),
        }

    def audit_export_action(self, operator: str, report_id: int, fmt: str) -> None:
        if fmt.lower() == "pdf":
            self.audit.record(operator, AuditAction.REPORT_EXPORT_PDF, f"report:{report_id}")
        else:
            self.audit.record(operator, AuditAction.REPORT_EXPORT_JSON, f"report:{report_id}")
