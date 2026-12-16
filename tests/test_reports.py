"""F6 报告生成、PDF/JSON 导出与哈希校验测试（T4 核心部分）。"""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from app.models.predictor import PredictionResult
from app.reports.integrity import attach_integrity, compute_content_hash, verify_integrity
from app.reports.json_export import export_payload
from app.services.detection import DetectionService
from app.services.report_service import ReportService
from app.services.review import ReviewService
from app.errors import NotFoundError, PermissionDeniedError, ValidationError


def make_image_bytes(size=(40, 30), color=(20, 40, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakePredictor:
    def __init__(self, probability=0.97, verdict="forged"):
        self.probability = probability
        self.verdict = verdict
        self.model_version = "v1"
        self.is_loaded = True

    def predict(self, source):
        forged = self.verdict == "forged"
        return PredictionResult(
            verdict=self.verdict,
            confidence=self.probability if forged else 1.0 - self.probability,
            forged_probability=self.probability,
            model_version="v1",
            backbone="efficientnet_b0",
            img_size=256,
            latency_ms=1.5,
            width=40,
            height=30,
            orientation_corrected=False,
        )


def create_detection(db, settings, audit, *, probability=0.97, verdict="forged", operator="auditor"):
    service = DetectionService(
        db,
        settings=settings,
        audit=audit,
        predictor_factory=lambda version: FakePredictor(probability=probability, verdict=verdict),
        run_sync=True,
    )
    task = service.submit_detection(
        image_bytes=make_image_bytes(color=(int(probability * 200), 10, 20)),
        filename=f"test_{probability}.png",
        operator=operator,
    )
    assert task["status"] == "succeeded"
    return int(task["detection_id"])


def test_integrity_hash_stability():
    payload = {
        "report_no": "RPT-1",
        "title": "检测报告",
        "nested": {"b": 2, "a": 1},
    }
    first = compute_content_hash(payload)
    reordered = {"nested": {"a": 1, "b": 2}, "title": "检测报告", "report_no": "RPT-1"}
    assert compute_content_hash(reordered) == first
    assert len(first) == 64

    enriched = attach_integrity(payload)
    assert enriched["integrity"]["content_hash"] == first
    assert compute_content_hash(enriched) == first
    assert verify_integrity(enriched)["valid"] is True
    tampered = dict(enriched, title="被篡改的标题")
    assert verify_integrity(tampered)["valid"] is False
    assert verify_integrity(enriched, expected_hash="0" * 64)["valid"] is False
    exported = export_payload(payload)
    assert export_payload(exported)["integrity"]["content_hash"] == first


def test_report_creation_export_and_verify(db, settings, audit, tmp_path):
    detection_id = create_detection(db, settings, audit)
    service = ReportService(db, settings=settings, audit=audit)
    created = service.create_report(detection_id, operator="auditor")
    assert created["created"] is True
    report_id = int(created["report_id"])
    assert created["report_no"].startswith("RPT-")
    assert created["report_no"].endswith(f"-{detection_id:06d}")
    assert len(created["content_hash"]) == 64

    again = service.create_report(detection_id, operator="auditor")
    assert again["created"] is False
    assert int(again["report_id"]) == report_id

    detail = service.get_report(report_id, operator="auditor")
    assert detail["verification"]["valid"] is True
    payload = detail["payload"]
    assert payload["detection"]["verdict"] == "forged"
    assert payload["detection"]["forged_probability"] == pytest.approx(0.97)
    assert payload["image"]["width"] == 40
    assert payload["image"]["height"] == 30
    assert payload["review"] is None

    exported_json = service.export_json(report_id, operator="auditor")
    parsed = json.loads(exported_json["bytes"].decode("utf-8"))
    assert parsed["integrity"]["content_hash"] == created["content_hash"]
    assert exported_json["content_hash"] == created["content_hash"]
    assert exported_json["filename"].endswith(".json")

    exported_pdf = service.export_pdf(report_id, operator="auditor")
    assert exported_pdf["bytes"].startswith(b"%PDF")
    assert len(exported_pdf["bytes"]) > 1000
    assert exported_pdf["filename"].endswith(".pdf")
    assert settings.resolve_path(exported_pdf["path"]).exists()

    verify = service.verify_report(report_id, operator="auditor")
    assert verify["valid"] is True
    assert verify["stored_hash"] == verify["computed_hash"] == created["content_hash"]
    wrong = service.verify_report(report_id, expected_hash="0" * 64, operator="auditor")
    assert wrong["valid"] is False

    actions = set(audit.available_actions())
    assert {"report.create", "report.export_json", "report.export_pdf"}.issubset(actions)

    with pytest.raises(PermissionDeniedError):
        service.get_report(report_id, operator="other_user", can_view_all=False)
    assert service.get_report(report_id, operator="other_user", can_view_all=True)["report"]["report_id"] == report_id

    with pytest.raises(NotFoundError):
        service.create_report(9999, operator="auditor")
    with pytest.raises(NotFoundError):
        service.get_report(9999, operator="auditor")

    # 篡改报告文件内容后校验应失败，且拒绝导出
    json_file = settings.resolve_path(created["json_path"])
    data = json.loads(json_file.read_text(encoding="utf-8"))
    data["title"] = "篡改后的标题"
    json_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tampered_verify = service.verify_report(report_id, operator="auditor")
    assert tampered_verify["valid"] is False
    with pytest.raises(ValidationError):
        service.export_json(report_id, operator="auditor")


def test_report_includes_review_and_list(db, settings, audit):
    detection_id = create_detection(db, settings, audit, probability=0.6, verdict="forged")
    review_service = ReviewService(db, settings=settings, audit=audit)
    review_service.submit_review(detection_id, "real", "人工确认未篡改", reviewer="auditor")

    service = ReportService(db, settings=settings, audit=audit)
    created = service.create_report(detection_id, operator="auditor", title="专项报告")
    detail = service.get_report(int(created["report_id"]), operator="auditor")
    payload = detail["payload"]
    assert payload["title"] == "专项报告"
    assert payload["review"]["final_verdict"] == "real"
    assert payload["review"]["note"] == "人工确认未篡改"

    listing = service.list_reports(operator="auditor", can_view_all=True)
    assert listing["total"] == 1
    assert listing["items"][0]["report_no"] == created["report_no"]
    assert service.list_reports(operator="auditor", can_view_all=False)["total"] == 1
    assert service.list_reports(operator="other", can_view_all=False)["total"] == 0
