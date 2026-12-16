"""F4/F5/F7/F8 服务层测试：检测任务、记录查询、人工复核与配置管理。"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.db.repositories import CaseRepository
from app.errors import (
    NotFoundError,
    PermissionDeniedError,
    TaskFailedError,
    ValidationError,
)
from app.models.predictor import PredictionResult
from app.services.config_service import ConfigService
from app.services.detection import DetectionService
from app.services.review import ReviewService


def make_image_bytes(size=(48, 36), color=(10, 20, 30), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


class FakePredictor:
    def __init__(self, verdict="forged", probability=0.96, version="v1"):
        self.verdict = verdict
        self.probability = probability
        self.model_version = version
        self.version = version
        self.is_loaded = False
        self.calls = 0

    def load(self):
        self.is_loaded = True
        return self

    def predict(self, source):
        self.calls += 1
        forged = self.verdict == "forged"
        confidence = self.probability if forged else 1.0 - self.probability
        return PredictionResult(
            verdict=self.verdict,
            confidence=confidence,
            forged_probability=self.probability,
            model_version=self.model_version,
            backbone="efficientnet_b0",
            img_size=256,
            latency_ms=2.5,
            width=48,
            height=36,
            orientation_corrected=False,
        )


def build_detection_service(db, settings, audit, probability=0.96, verdict="forged"):
    predictor = FakePredictor(verdict=verdict, probability=probability)
    service = DetectionService(
        db,
        settings=settings,
        audit=audit,
        predictor_factory=lambda version: predictor,
        run_sync=True,
    )
    service._fake_predictor = predictor  # 便于断言调用次数
    return service


def test_submit_detection_and_record_query(db, settings, audit):
    service = build_detection_service(db, settings, audit)
    task = service.submit_detection(image_bytes=make_image_bytes(), filename="a.png", operator="auditor")
    assert task["status"] == "succeeded"
    assert task["detection_id"] is not None
    assert task["verdict"] == "forged"
    assert task["confidence"] == pytest.approx(0.96)
    assert task["model_version"] == "v1"
    assert service._fake_predictor.calls == 1

    detection_id = int(task["detection_id"])
    record = service.get_detection(detection_id, operator="auditor")
    assert record["detection_id"] == detection_id
    assert record["width"] == 48

    listing = service.list_records(operator="auditor", verdict="forged")
    assert listing["total"] == 1
    assert listing["items"][0]["task_id"] == task["task_id"]
    assert service.list_records(verdict="real")["total"] == 0
    assert service.list_records(keyword=task["image_hash"][:8])["total"] == 1
    assert service.list_records(model_version="v1")["total"] == 1

    actions = set(audit.available_actions())
    assert {"image.import", "detect.submit", "detect.complete"}.issubset(actions)


def test_submit_detection_with_image_hash_and_permissions(db, settings, audit):
    service = build_detection_service(db, settings, audit)
    importer = service.importer
    item = importer.import_bytes(make_image_bytes(), "b.png", operator="investigator")
    task = service.submit_detection(image_hash=item.image_hash, operator="investigator")
    assert task["status"] == "succeeded"

    with pytest.raises(PermissionDeniedError):
        service.get_task(task["task_id"], operator="someone_else", can_view_all=False)
    allowed = service.get_task(task["task_id"], operator="auditor", can_view_all=True)
    assert allowed["task_id"] == task["task_id"]

    with pytest.raises(PermissionDeniedError):
        service.get_detection(int(task["detection_id"]), operator="someone_else", can_view_all=False)
    with pytest.raises(NotFoundError):
        service.submit_detection(image_hash="0" * 64, operator="investigator")
    with pytest.raises(ValidationError):
        service.submit_detection(image_bytes=b"broken", filename="x.png", operator="auditor")
    with pytest.raises(ValidationError):
        service.submit_detection(operator="auditor")


def test_task_failure_recording(db, settings, audit):
    def broken_factory(version):
        class Broken:
            model_version = version
            is_loaded = True

            def predict(self, source):
                raise RuntimeError("推理失败模拟")

        return Broken()

    service = DetectionService(db, settings=settings, audit=audit, predictor_factory=broken_factory, run_sync=True)
    task = service.submit_detection(image_bytes=make_image_bytes(), filename="c.png", operator="auditor")
    assert task["status"] == "failed"
    assert "推理失败模拟" in (task.get("error") or "")
    failed_logs = audit.query_logs(action="detect.failed")
    assert failed_logs["total"] == 1


def test_missing_weights_reports_error(db, settings, audit):
    settings.merge(
        {
            "models": {
                "versions": [
                    {
                        "version": "v1",
                        "backbone": "efficientnet_b0",
                        "input_size": 256,
                        "weights": "checkpoints/definitely_missing_unit_test.pt",
                        "description": "缺失权重测试",
                    }
                ]
            }
        }
    )
    service = DetectionService(db, settings=settings, audit=audit, run_sync=True)
    with pytest.raises(TaskFailedError):
        service.submit_detection(image_bytes=make_image_bytes(), filename="d.png", operator="auditor")


def test_batch_submit_limit(db, settings, audit):
    service = build_detection_service(db, settings, audit)
    hashes = [
        service.importer.import_bytes(make_image_bytes(color=(i, i, i)), f"img{i}.png", operator="auditor").image_hash
        for i in range(3)
    ]
    result = service.submit_batch([h for h in hashes if h], operator="auditor")
    assert result["total"] == 3
    assert all(task["status"] == "succeeded" for task in result["tasks"])
    settings.set("detection.max_batch_size", 2)
    with pytest.raises(ValidationError):
        service.submit_batch([h for h in hashes if h], operator="auditor")


def test_review_flow(db, settings, audit):
    # 低置信度样本：伪造概率 0.6 -> 置信度 0.6 < 0.85
    service = build_detection_service(db, settings, audit, probability=0.6, verdict="forged")
    task = service.submit_detection(image_bytes=make_image_bytes(), filename="low.png", operator="auditor")
    detection_id = int(task["detection_id"])

    review_service = ReviewService(db, settings=settings, audit=audit)
    pending = review_service.list_pending()
    assert pending["total"] == 1
    assert pending["threshold"] == 0.85
    assert pending["items"][0]["detection_id"] == detection_id

    with pytest.raises(ValidationError):
        review_service.submit_review(detection_id, "unknown", "x", reviewer="auditor")
    with pytest.raises(ValidationError):
        review_service.submit_review(detection_id, "real", "x" * 501, reviewer="auditor")

    result = review_service.submit_review(detection_id, "real", "人工确认未篡改", reviewer="auditor")
    assert result["review"]["final_verdict"] == "real"
    assert result["review"]["note"] == "人工确认未篡改"
    assert review_service.list_pending()["total"] == 0
    assert review_service.list_low_confidence()["total"] == 1
    assert review_service.get_review(detection_id)["reviewer"] == "auditor"

    # 更新复核意见（upsert）
    review_service.submit_review(detection_id, "forged", "再次复核", reviewer="auditor2")
    assert review_service.get_review(detection_id)["final_verdict"] == "forged"

    # 高置信度样本不允许进入复核
    high_service = build_detection_service(db, settings, audit, probability=0.99, verdict="forged")
    high_task = high_service.submit_detection(image_bytes=make_image_bytes(color=(1, 2, 3)), filename="high.png", operator="auditor")
    with pytest.raises(ValidationError):
        review_service.submit_review(int(high_task["detection_id"]), "real", "", reviewer="auditor")
    with pytest.raises(NotFoundError):
        review_service.submit_review(9999, "real", "", reviewer="auditor")


def test_config_service_updates_and_audit(db, settings, audit):
    settings.merge(
        {
            "models": {
                "versions": [
                    {
                        "version": "v1",
                        "backbone": "efficientnet_b0",
                        "input_size": 256,
                        "weights": "checkpoints/v1.pt",
                        "description": "基线",
                    },
                    {
                        "version": "v2",
                        "backbone": "resnet18",
                        "input_size": 256,
                        "weights": "checkpoints/v2.pt",
                        "description": "候选",
                    },
                ]
            }
        }
    )
    service = ConfigService(db, settings=settings, audit=audit)
    effective = service.get_effective_config()
    assert effective["confidence_threshold"] == 0.85
    assert effective["active_model_version"] == "v1"
    assert effective["max_batch_size"] == 200
    assert effective["overridden"] == {
        "confidence_threshold": False,
        "active_model_version": False,
        "max_batch_size": False,
    }

    updated = service.update_config(
        {"confidence_threshold": 0.9, "active_model_version": "v2", "max_batch_size": 80},
        operator="admin",
    )
    assert updated["confidence_threshold"] == 0.9
    assert updated["active_model_version"] == "v2"
    assert updated["max_batch_size"] == 80
    assert updated["overridden"]["confidence_threshold"] is True
    assert service.get_active_version_info()["backbone"] == "resnet18"
    assert service.get_confidence_threshold() == 0.9
    assert service.get_max_batch_size() == 80

    versions = service.list_model_versions()
    assert next(item for item in versions if item["version"] == "v2")["active"] is True
    assert next(item for item in versions if item["version"] == "v1")["active"] is False

    logs = audit.query_logs(action="config.update")
    assert logs["total"] == 1
    target = logs["items"][0]["target"]
    assert "confidence_threshold:0.85->0.9" in target
    assert "model_version:v1" in target

    with pytest.raises(ValidationError):
        service.update_config({"confidence_threshold": 1.5}, operator="admin")
    with pytest.raises(ValidationError):
        service.update_config({"unknown_key": 1}, operator="admin")
    with pytest.raises(NotFoundError):
        service.update_config({"active_model_version": "v9"}, operator="admin")
    with pytest.raises(ValidationError):
        service.update_config({}, operator="admin")

    reset = service.reset_defaults(operator="admin")
    assert reset["confidence_threshold"] == 0.85
    assert reset["active_model_version"] == "v1"
    assert audit.query_logs(action="config.update")["total"] == 2


def test_case_repository_basic(db):
    repo = CaseRepository(db)
    case = repo.create("CASE-001", "测试案件", created_by="auditor")
    assert repo.get(case["case_id"])["title"] == "测试案件"
    assert repo.get_by_no("CASE-001")["case_id"] == case["case_id"]
    assert len(repo.list_cases()) == 1
    assert repo.count() == 1
    assert repo.update_status(case["case_id"], "archived")["status"] == "archived"
    with pytest.raises(ValueError):
        repo.create("CASE-002", "x", status="bad")
