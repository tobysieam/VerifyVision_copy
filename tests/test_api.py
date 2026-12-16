"""FastAPI 接口测试：I1-I6 与 T1-T5 验收测试用例。"""

from __future__ import annotations

import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.deps import (
    get_app_settings,
    get_audit_logger,
    get_db,
    get_predictor_pool,
)
from app.api.main import create_app
from app.auth.service import AuthService
from app.models.predictor import PredictionResult
from app.services.task_queue import reset_task_queue


def make_image_bytes(size=(40, 32), color=(30, 60, 90), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


class FakePredictor:
    def __init__(self, verdict: str = "forged", probability: float = 0.96):
        self.verdict = verdict
        self.probability = probability
        self.model_version = "v1"
        self.version = "v1"
        self.is_loaded = True

    def load(self):
        self.is_loaded = True
        return self

    def predict(self, source):
        forged = self.verdict == "forged"
        confidence = self.probability if forged else 1.0 - self.probability
        return PredictionResult(
            verdict=self.verdict,
            confidence=confidence,
            forged_probability=self.probability,
            model_version=self.model_version,
            backbone="efficientnet_b0",
            img_size=256,
            latency_ms=3.0,
            width=40,
            height=32,
            orientation_corrected=False,
        )


class FakePool:
    def __init__(self, predictor: FakePredictor):
        self.predictor = predictor
        self.requested_versions: list[str] = []

    def get(self, version: str):
        self.requested_versions.append(version)
        self.predictor.model_version = version
        self.predictor.version = version
        return self.predictor

    def clear(self, version=None):
        return None

    def loaded_versions(self):
        return sorted(set(self.requested_versions))


@pytest.fixture()
def client_factory(db, settings, audit, tmp_path):
    """构造带依赖覆盖与假预测器的 TestClient 工厂。"""
    weights = tmp_path / "dummy_weights.pt"
    weights.write_bytes(b"fake-weight-placeholder")
    settings.merge(
        {
            "models": {
                "active_version": "v1",
                "versions": [
                    {
                        "version": "v1",
                        "backbone": "efficientnet_b0",
                        "input_size": 256,
                        "weights": str(weights),
                        "description": "接口测试假权重",
                    }
                ],
            }
        }
    )
    created_clients: list[TestClient] = []

    def _factory(predictor: FakePredictor | None = None):
        fake = predictor or FakePredictor()
        pool = FakePool(fake)
        application = create_app()
        application.dependency_overrides[get_db] = lambda: db
        application.dependency_overrides[get_app_settings] = lambda: settings
        application.dependency_overrides[get_audit_logger] = lambda: audit
        application.dependency_overrides[get_predictor_pool] = lambda: pool
        test_client = TestClient(application)
        created_clients.append(test_client)
        return test_client, fake, pool

    yield _factory
    for test_client in created_clients:
        test_client.close()
    reset_task_queue()


def register_and_login(client, username, password, *, role="auditor", display_name="", db=None, settings=None, audit=None):
    if role == "admin":
        service = AuthService(db, settings=settings, audit=audit)
        service.register(username, password, role="admin", display_name=display_name or username, operator="system")
    else:
        response = client.post(
            "/api/auth/register",
            json={"username": username, "password": password, "role": role, "display_name": display_name},
        )
        assert response.status_code == 201, response.text
    login = client.post("/api/auth/login", json={"username": username, "password": password})
    assert login.status_code == 200, login.text
    payload = login.json()
    return {"Authorization": f"Bearer {payload['token']}"}, payload["user"], payload["token"]


def upload_images(client, headers, *, count=1, base_color=20, source="audit", case_id=None, prefix="img"):
    files = []
    for index in range(count):
        color = ((base_color + index * 37) % 255, (base_color + index * 53) % 255, (50 + index * 11) % 255)
        files.append(("files", (f"{prefix}_{index}.png", make_image_bytes(color=color), "image/png")))
    data = {"source": source}
    if case_id is not None:
        data["case_id"] = str(case_id)
    response = client.post("/api/images/import", headers=headers, files=files, data=data)
    assert response.status_code == 200, response.text
    return response.json()


def poll_task(client, headers, task_id, *, timeout=8.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        response = client.get(f"/api/detect/{task_id}", headers=headers)
        assert response.status_code == 200, response.text
        last = response.json()
        if last.get("status") in ("succeeded", "failed"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"任务超时未完成: {last}")


def test_t5_unauthenticated_and_role_interception(client_factory, db, settings, audit):
    client, _, _ = client_factory()
    # 未登录访问全部被拦截
    assert client.get("/api/records").status_code == 401
    assert client.get("/api/admin/audit").status_code == 401
    assert client.post("/api/detect", json={"image_hash": "a" * 64}).status_code == 401
    assert client.get("/api/reports/1").status_code == 401
    assert client.put("/api/admin/config", json={"confidence_threshold": 0.9}).status_code == 401
    assert client.get("/api/health").status_code == 200

    admin_headers, _, _ = register_and_login(client, "admin1", "Admin@12345", role="admin", db=db, settings=settings, audit=audit)
    auditor_headers, _, _ = register_and_login(client, "auditor1", "Auditor@123", role="auditor")
    investigator_headers, _, _ = register_and_login(client, "investigator1", "Invest@123", role="investigator")

    # 角色权限拦截
    assert client.get("/api/admin/audit", headers=investigator_headers).status_code == 403
    assert client.get("/api/admin/audit", headers=auditor_headers).status_code == 403
    assert client.get("/api/admin/users", headers=auditor_headers).status_code == 403
    assert client.get("/api/admin/overview", headers=investigator_headers).status_code == 403
    assert client.get("/api/admin/overview", headers=auditor_headers).status_code == 200
    assert client.get("/api/admin/overview", headers=admin_headers).status_code == 200
    assert client.get("/api/admin/audit", headers=admin_headers).status_code == 200

    # 取证人员只能查看本人任务
    imported = upload_images(client, auditor_headers, count=1, prefix="t5")
    image_hash = imported["items"][0]["image_hash"]
    submit = client.post("/api/detect", headers=auditor_headers, json={"image_hash": image_hash})
    assert submit.status_code == 202
    task_id = submit.json()["task_id"]
    task = poll_task(client, auditor_headers, task_id)
    assert task["status"] == "succeeded"
    assert client.get(f"/api/detect/{task_id}", headers=investigator_headers).status_code == 403
    assert client.get(f"/api/detect/{task_id}", headers=auditor_headers).status_code == 200
    assert client.get(f"/api/records/{task['detection_id']}", headers=investigator_headers).status_code == 403

    # 注销后令牌失效
    logout = client.post("/api/auth/logout", headers=investigator_headers)
    assert logout.status_code == 200 and logout.json()["success"] is True
    assert client.get("/api/auth/me", headers=investigator_headers).status_code == 401


def test_i1_i2_i3_single_and_batch_detection(client_factory, db, settings, audit):
    client, fake, pool = client_factory()
    auditor_headers, auditor, _ = register_and_login(client, "auditor2", "Auditor@123", role="auditor")
    assert auditor["role"] == "auditor"

    # 注册校验：管理员不能公开注册
    assert client.post(
        "/api/auth/register",
        json={"username": "badadmin", "password": "Admin@12345", "role": "admin"},
    ).status_code == 403

    # 案件创建与关联 + 批量导入判重（I1）
    case_response = client.post(
        "/api/cases",
        headers=auditor_headers,
        json={"case_no": "CASE-API-001", "title": "接口测试案件"},
    )
    assert case_response.status_code == 201
    case_id = case_response.json()["case_id"]
    first = upload_images(client, auditor_headers, count=2, prefix="batch", case_id=case_id, source="forensics")
    assert first["imported"] == 2 and first["failed"] == 0
    assert all(item["case_id"] == case_id for item in first["items"])

    duplicate_files = [("files", ("batch_0.png", make_image_bytes(color=(20, 20, 50)), "image/png"))]
    duplicate = client.post("/api/images/import", headers=auditor_headers, files=duplicate_files, data={"source": "audit"})
    assert duplicate.status_code == 200
    assert duplicate.json()["duplicated"] == 1 and duplicate.json()["imported"] == 0

    # T1 单图检测（I2 提交 + I3 查询）
    image_hash = first["items"][0]["image_hash"]
    submit = client.post("/api/detect", headers=auditor_headers, json={"image_hash": image_hash})
    assert submit.status_code == 202
    body = submit.json()
    assert body["task_id"].startswith("T")
    task = poll_task(client, auditor_headers, body["task_id"])
    assert task["status"] == "succeeded"
    assert task["detection_id"] is not None
    assert task["verdict"] == "forged"
    assert task["confidence"] == pytest.approx(0.96)
    assert task["model_version"] == "v1"
    assert fake.version == "v1" and pool.requested_versions == ["v1"]

    # T2 批量检测（4 张图片一次提交）
    more = upload_images(client, auditor_headers, count=4, base_color=100, prefix="more")
    hashes = [item["image_hash"] for item in more["items"]]
    batch = client.post("/api/detect/batch", headers=auditor_headers, json={"image_hashes": hashes})
    assert batch.status_code == 202
    batch_tasks = batch.json()["tasks"]
    assert len(batch_tasks) == 4
    for task_info in batch_tasks:
        finished = poll_task(client, auditor_headers, task_info["task_id"])
        assert finished["status"] == "succeeded"

    records = client.get("/api/records", headers=auditor_headers, params={"limit": 50})
    assert records.status_code == 200
    payload = records.json()
    assert payload["total"] == 5
    assert all(item["verdict"] == "forged" for item in payload["items"])
    filtered = client.get("/api/records", headers=auditor_headers, params={"verdict": "forged", "keyword": "more"})
    assert filtered.status_code == 200

    # 上传文件直接检测
    upload_detect = client.post(
        "/api/detect/upload",
        headers=auditor_headers,
        files={"file": ("direct.png", make_image_bytes(color=(11, 22, 33)), "image/png")},
        data={"source": "api"},
    )
    assert upload_detect.status_code == 202
    direct_task = poll_task(client, auditor_headers, upload_detect.json()["task_id"])
    assert direct_task["status"] == "succeeded"


def test_t3_verdict_forged_and_real(client_factory):
    forged_client, _, _ = client_factory(FakePredictor(verdict="forged", probability=0.95))
    headers, _, _ = register_and_login(forged_client, "auditor3", "Auditor@123", role="auditor")
    imported = upload_images(forged_client, headers, count=1, prefix="t3f")
    forged_hash = imported["items"][0]["image_hash"]
    task_id = forged_client.post("/api/detect", headers=headers, json={"image_hash": forged_hash}).json()["task_id"]
    forged_task = poll_task(forged_client, headers, task_id)
    assert forged_task["status"] == "succeeded"
    assert forged_task["verdict"] == "forged"

    real_client, _, _ = client_factory(FakePredictor(verdict="real", probability=0.08))
    real_headers, _, _ = register_and_login(real_client, "auditor4", "Auditor@123", role="auditor")
    imported_real = upload_images(real_client, real_headers, count=1, prefix="t3r")
    real_hash = imported_real["items"][0]["image_hash"]
    task_id = real_client.post("/api/detect", headers=real_headers, json={"image_hash": real_hash}).json()["task_id"]
    real_task = poll_task(real_client, real_headers, task_id)
    assert real_task["status"] == "succeeded"
    assert real_task["verdict"] == "real"
    assert real_task["confidence"] == pytest.approx(0.92)


def test_t4_report_export_and_hash_consistency(client_factory):
    client, _, _ = client_factory(FakePredictor(verdict="forged", probability=0.97))
    headers, _, _ = register_and_login(client, "auditor5", "Auditor@123", role="auditor")
    imported = upload_images(client, headers, count=1, prefix="t4")
    image_hash = imported["items"][0]["image_hash"]
    task_id = client.post("/api/detect", headers=headers, json={"image_hash": image_hash}).json()["task_id"]
    task = poll_task(client, headers, task_id)
    detection_id = int(task["detection_id"])

    created = client.post("/api/reports", headers=headers, json={"detection_id": detection_id, "title": "接口导出测试"})
    assert created.status_code == 201
    report = created.json()
    report_id = int(report["report_id"])
    content_hash = report["content_hash"]
    assert len(content_hash) == 64

    detail = client.get(f"/api/reports/{report_id}", headers=headers)
    assert detail.status_code == 200
    detail_payload = detail.json()
    assert detail_payload["verification"]["valid"] is True
    assert detail_payload["payload"]["integrity"]["content_hash"] == content_hash

    json_response = client.get(f"/api/reports/{report_id}", headers=headers, params={"format": "json"})
    assert json_response.status_code == 200
    assert json_response.headers["content-type"].startswith("application/json")
    assert json_response.headers["x-report-hash"] == content_hash
    json_payload = json.loads(json_response.content.decode("utf-8"))
    assert json_payload["integrity"]["content_hash"] == content_hash
    assert f"{report['report_no']}.json" in json_response.headers["content-disposition"]

    pdf_response = client.get(f"/api/reports/{report_id}", headers=headers, params={"format": "pdf"})
    assert pdf_response.status_code == 200
    assert pdf_response.headers["content-type"].startswith("application/pdf")
    assert pdf_response.content.startswith(b"%PDF")
    assert pdf_response.headers["x-report-hash"] == content_hash
    assert f"{report['report_no']}.pdf" in pdf_response.headers["content-disposition"]

    verify = client.get(f"/api/reports/{report_id}/verify", headers=headers)
    assert verify.status_code == 200
    verify_payload = verify.json()
    assert verify_payload["valid"] is True
    assert verify_payload["computed_hash"] == content_hash
    assert verify_payload["stored_hash"] == content_hash
    wrong = client.get(
        f"/api/reports/{report_id}/verify",
        headers=headers,
        params={"expected_hash": "0" * 64},
    )
    assert wrong.json()["valid"] is False

    listing = client.get("/api/reports", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] == 1


def test_review_and_records_api(client_factory):
    client, _, _ = client_factory(FakePredictor(verdict="forged", probability=0.62))
    auditor_headers, _, _ = register_and_login(client, "auditor6", "Auditor@123", role="auditor")
    investigator_headers, _, _ = register_and_login(client, "investigator6", "Invest@123", role="investigator")

    imported = upload_images(client, auditor_headers, count=1, prefix="low")
    image_hash = imported["items"][0]["image_hash"]
    task_id = client.post("/api/detect", headers=auditor_headers, json={"image_hash": image_hash}).json()["task_id"]
    task = poll_task(client, auditor_headers, task_id)
    detection_id = int(task["detection_id"])
    assert task["confidence"] == pytest.approx(0.62)

    pending = client.get("/api/reviews/pending", headers=auditor_headers)
    assert pending.status_code == 200
    assert pending.json()["total"] == 1
    assert pending.json()["items"][0]["detection_id"] == detection_id
    assert client.get("/api/reviews/pending", headers=investigator_headers).status_code == 403

    review = client.post(
        f"/api/reviews/{detection_id}",
        headers=auditor_headers,
        json={"final_verdict": "real", "note": "人工复核为真实图片"},
    )
    assert review.status_code == 200, review.text
    assert review.json()["review"]["final_verdict"] == "real"

    pending_after = client.get("/api/reviews/pending", headers=auditor_headers)
    assert pending_after.json()["total"] == 0

    record = client.get(f"/api/records/{detection_id}", headers=auditor_headers).json()
    assert record["review_id"] is not None
    assert record["final_verdict"] == "real"
    assert record["review_note"] == "人工复核为真实图片"

    # 取证人员查看低置信度列表被拒绝，且记录查询仅返回本人数据
    investigator_records = client.get("/api/records", headers=investigator_headers)
    assert investigator_records.status_code == 200
    assert investigator_records.json()["total"] == 0
    invalid_review = client.post(
        f"/api/reviews/{detection_id}",
        headers=auditor_headers,
        json={"final_verdict": "bad", "note": ""},
    )
    assert invalid_review.status_code == 400


def test_config_and_audit_admin_api(client_factory, db, settings, audit):
    client, _, _ = client_factory()
    admin_headers, _, _ = register_and_login(client, "admin2", "Admin@12345", role="admin", db=db, settings=settings, audit=audit)
    auditor_headers, _, _ = register_and_login(client, "auditor7", "Auditor@123", role="auditor")

    config = client.get("/api/admin/config", headers=auditor_headers)
    assert config.status_code == 200
    effective = config.json()["effective"]
    assert effective["confidence_threshold"] == 0.85
    assert effective["active_model_version"] == "v1"

    # 审核员可改阈值，但不能改模型版本或批量预算
    ok = client.put("/api/admin/config", headers=auditor_headers, json={"confidence_threshold": 0.9})
    assert ok.status_code == 200, ok.text
    assert ok.json()["effective"]["confidence_threshold"] == 0.9
    denied = client.put("/api/admin/config", headers=auditor_headers, json={"active_model_version": "v1"})
    assert denied.status_code == 403
    denied_budget = client.put("/api/admin/config", headers=auditor_headers, json={"max_batch_size": 50})
    assert denied_budget.status_code == 403

    # I5 管理员配置
    admin_update = client.put(
        "/api/admin/config",
        headers=admin_headers,
        json={"active_model_version": "v1", "max_batch_size": 60, "threshold": 0.87},
    )
    assert admin_update.status_code == 200, admin_update.text
    updated = admin_update.json()["effective"]
    assert updated["max_batch_size"] == 60
    assert updated["confidence_threshold"] == 0.87
    assert updated["overridden"]["max_batch_size"] is True
    invalid = client.put("/api/admin/config", headers=admin_headers, json={"confidence_threshold": 1.2})
    assert invalid.status_code == 400

    # I6 审计日志查询
    audit_response = client.get("/api/admin/audit", headers=admin_headers, params={"action": "config.update"})
    assert audit_response.status_code == 200
    audit_payload = audit_response.json()
    assert audit_payload["total"] >= 1
    targets = [item["target"] for item in audit_payload["items"]]
    assert any("confidence_threshold:0.85->0.9" in target for target in targets)
    assert any("max_batch_size:200->60" in target for target in targets)
    assert "config.update" in audit_payload["available_actions"]

    # 审计日志在 I6 中可按操作人过滤
    by_operator = client.get("/api/admin/audit", headers=admin_headers, params={"operator": "auditor7"})
    assert by_operator.status_code == 200
    assert all(item["operator"] == "auditor7" for item in by_operator.json()["items"])

    # 用户管理接口
    users = client.get("/api/admin/users", headers=admin_headers)
    assert users.status_code == 200
    target = next(item for item in users.json()["items"] if item["username"] == "auditor7")
    role_update = client.put(
        f"/api/admin/users/{target['user_id']}/role",
        headers=admin_headers,
        json={"role": "investigator"},
    )
    assert role_update.status_code == 200
    assert role_update.json()["user"]["role"] == "investigator"
    reset = client.post(
        f"/api/admin/users/{target['user_id']}/reset-password",
        headers=admin_headers,
        json={"new_password": "NewAudit@123"},
    )
    assert reset.status_code == 200
    assert client.post("/api/auth/login", json={"username": "auditor7", "password": "NewAudit@123"}).status_code == 200
