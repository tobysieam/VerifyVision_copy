#!/usr/bin/env python3
"""端到端联调冒烟脚本：使用真实模型权重与真实 FastAPI 应用跑通完整业务链路。

链路：注册 -> 登录 -> 创建案件 -> 导入真实数据集图片 -> 批量检测 -> 查询记录 ->
低置信度复核（若存在） -> 生成报告 -> 导出 JSON/PDF 并校验哈希 -> 更新配置 -> 查询审计与概览。
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from app.api.deps import (  # noqa: E402
    get_app_settings,
    get_audit_logger,
    get_db,
    reset_predictor_pool,
)
from app.api.main import create_app  # noqa: E402
from app.audit.logger import AuditLogger  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.db.connection import Database, configure_database  # noqa: E402
from app.services.task_queue import reset_task_queue  # noqa: E402


def poll(client: TestClient, headers: dict, task_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/detect/{task_id}", headers=headers)
        response.raise_for_status()
        last = response.json()
        if last.get("status") in ("succeeded", "failed"):
            return last
        time.sleep(0.1)
    raise RuntimeError(f"任务超时: {last}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vv_e2e_") as tmp:
        tmp_path = Path(tmp)
        overrides = {
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "upload_dir": str(tmp_path / "data" / "uploads"),
                "dataset_dir": str(ROOT_DIR / "data" / "datasets"),
                "reports_dir": str(tmp_path / "data" / "reports"),
                "checkpoints_dir": str(ROOT_DIR / "checkpoints"),
                "runs_dir": str(tmp_path / "runs"),
                "logs_dir": str(tmp_path / "logs"),
                "database": str(tmp_path / "data" / "e2e.db"),
            },
            "auth": {"secret_key": "e2e-smoke-secret", "pbkdf2_iterations": 10000},
        }
        settings = load_settings(overrides=overrides)
        settings.ensure_directories()
        db = Database(settings.database_path).initialize()
        configure_database(db)
        audit = AuditLogger(db, enabled=True)
        reset_predictor_pool()
        application = create_app()
        application.dependency_overrides[get_db] = lambda: db
        application.dependency_overrides[get_app_settings] = lambda: settings
        application.dependency_overrides[get_audit_logger] = lambda: audit
        client = TestClient(application)

        print("== 1. 健康检查 ==")
        health = client.get("/api/health").json()
        print(json.dumps(health, ensure_ascii=False)[:200])
        assert health["status"] == "ok"

        print("== 2. 注册与登录 ==")
        for username, password, role in (
            ("admin_e2e", "Admin@12345", "admin"),
            ("auditor_e2e", "Auditor@123", "auditor"),
            ("investigator_e2e", "Invest@123", "investigator"),
        ):
            register = client.post(
                "/api/auth/register",
                json={"username": username, "password": password, "role": role},
            )
            if role == "admin":
                # 管理员不允许公开注册，直接写入数据库
                from app.auth.service import AuthService

                AuthService(db, settings=settings, audit=audit).register(
                    username, password, role="admin", operator="system"
                )
            else:
                assert register.status_code == 201, register.text
        tokens: dict[str, str] = {}
        for username, password in (
            ("admin_e2e", "Admin@12345"),
            ("auditor_e2e", "Auditor@123"),
            ("investigator_e2e", "Invest@123"),
        ):
            login = client.post("/api/auth/login", json={"username": username, "password": password})
            assert login.status_code == 200, login.text
            tokens[username] = login.json()["token"]
        auditor_headers = {"Authorization": f"Bearer {tokens['auditor_e2e']}"}
        admin_headers = {"Authorization": f"Bearer {tokens['admin_e2e']}"}
        print("登录成功:", ", ".join(sorted(tokens)))

        print("== 3. 创建案件并导入真实测试图片 ==")
        case = client.post(
            "/api/cases",
            headers=auditor_headers,
            json={"case_no": "CASE-E2E-001", "title": "端到端联调案件"},
        )
        assert case.status_code == 201, case.text
        case_id = case.json()["case_id"]
        test_dir = ROOT_DIR / "data" / "datasets" / "synthetic" / "test"
        sample_files = sorted((test_dir / "real").glob("*.jpg"))[:4] + sorted((test_dir / "forged").glob("*.jpg"))[:4]
        files = [("files", (path.name, path.read_bytes(), "image/jpeg")) for path in sample_files]
        imported = client.post(
            "/api/images/import",
            headers=auditor_headers,
            files=files,
            data={"source": "audit", "case_id": str(case_id)},
        )
        assert imported.status_code == 200, imported.text
        imported_payload = imported.json()
        print(
            f"导入 {len(sample_files)} 张：imported={imported_payload['imported']} "
            f"duplicated={imported_payload['duplicated']} failed={imported_payload['failed']}"
        )
        assert imported_payload["imported"] == len(sample_files)
        hashes = [item["image_hash"] for item in imported_payload["items"]]

        print("== 4. 提交批量检测并轮询 ==")
        batch = client.post("/api/detect/batch", headers=auditor_headers, json={"image_hashes": hashes})
        assert batch.status_code == 202, batch.text
        tasks = [poll(client, auditor_headers, item["task_id"]) for item in batch.json()["tasks"]]
        assert all(task["status"] == "succeeded" for task in tasks)
        from app.data_utils.hashing import sha256_file

        labels_true = {}
        for path in sample_files:
            labels_true[sha256_file(path)] = "forged" if path.name.startswith("forged") else "real"
        correct = 0
        for task in tasks:
            true_label = labels_true[task["image_hash"]]
            matched = task["verdict"] == true_label
            correct += int(matched)
            print(
                f"  {task['image_hash'][:12]}… 真实={true_label:<6} 预测={task['verdict']:<6} "
                f"置信度={task['confidence']:.4f} 模型={task['model_version']}"
            )
        detection_ids = [int(task["detection_id"]) for task in tasks]
        print(f"8 张测试图片真实权重端到端准确率: {correct}/{len(tasks)}")

        print("== 5. 检测记录条件查询 ==")
        records = client.get("/api/records", headers=auditor_headers, params={"limit": 20}).json()
        print(f"记录总数: {records['total']}，其中 forged: ", end="")
        forged_records = client.get("/api/records", headers=auditor_headers, params={"verdict": "forged"}).json()
        print(forged_records["total"])
        assert records["total"] == len(tasks)

        print("== 6. 低置信度复核 ==")
        low = client.get("/api/reviews/low-confidence", headers=auditor_headers).json()
        print(f"低置信度阈值 {low['threshold']}，低置信度记录 {low['total']} 条")
        if low["total"] > 0:
            target_id = int(low["items"][0]["detection_id"])
            review = client.post(
                f"/api/reviews/{target_id}",
                headers=auditor_headers,
                json={"final_verdict": "real", "note": "端到端联调人工复核"},
            )
            assert review.status_code == 200, review.text
            print(f"已复核 detection_id={target_id} -> real")

        print("== 7. 报告生成、导出与完整性校验 ==")
        report = client.post(
            "/api/reports",
            headers=auditor_headers,
            json={"detection_id": detection_ids[0], "title": "端到端联调检测报告"},
        )
        assert report.status_code == 201, report.text
        report_payload = report.json()
        report_id = int(report_payload["report_id"])
        print(f"报告编号: {report_payload['report_no']}  content_hash: {report_payload['content_hash'][:16]}...")

        json_response = client.get(f"/api/reports/{report_id}", headers=auditor_headers, params={"format": "json"})
        assert json_response.status_code == 200
        pdf_response = client.get(f"/api/reports/{report_id}", headers=auditor_headers, params={"format": "pdf"})
        assert pdf_response.status_code == 200 and pdf_response.content.startswith(b"%PDF")
        assert json_response.headers["x-report-hash"] == pdf_response.headers["x-report-hash"] == report_payload["content_hash"]
        verify = client.get(f"/api/reports/{report_id}/verify", headers=auditor_headers).json()
        assert verify["valid"] is True
        parsed = json.loads(json_response.content.decode("utf-8"))
        assert parsed["integrity"]["content_hash"] == report_payload["content_hash"]
        out_dir = ROOT_DIR / "runs" / "e2e_sample"
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / f"{report_payload['report_no']}.pdf"
        json_path = out_dir / f"{report_payload['report_no']}.json"
        pdf_path.write_bytes(pdf_response.content)
        json_path.write_bytes(json_response.content)
        print(f"PDF {len(pdf_response.content)} 字节 -> {pdf_path}")
        print(f"JSON {len(json_response.content)} 字节 -> {json_path}")
        print("哈希校验:", verify["valid"], "computed:", verify["computed_hash"][:16] + "...")

        print("== 8. 配置更新与审计概览 ==")
        updated = client.put(
            "/api/admin/config",
            headers=admin_headers,
            json={"confidence_threshold": 0.88, "active_model_version": "v2", "max_batch_size": 120},
        )
        assert updated.status_code == 200, updated.text
        effective = updated.json()["effective"]
        print(
            f"配置已更新：threshold={effective['confidence_threshold']} "
            f"version={effective['active_model_version']} max_batch={effective['max_batch_size']}"
        )
        audit_page = client.get("/api/admin/audit", headers=admin_headers, params={"page_size": 100}).json()
        print(f"审计日志总数: {audit_page['total']}，动作: {audit_page['available_actions']}")
        overview = client.get("/api/admin/overview", headers=admin_headers).json()
        overview_core = overview["overview"]
        print(
            f"概览：图片 {overview_core['images']}，检测 {overview_core['detections']}，"
            f"伪造 {overview_core['forged']}，报告 {overview_core['reports']}，"
            f"审计 {overview_core['audit_logs']}"
        )
        assert overview_core["images"] == len(sample_files)
        assert overview_core["detections"] == len(tasks)

        print("== 9. 未授权访问拦截（T5 真实链路） ==")
        assert client.get("/api/records").status_code == 401
        assert client.get("/api/admin/audit", headers=auditor_headers).status_code == 403
        print("未登录 401、越权 403 拦截正常")

        summary = {
            "samples": len(sample_files),
            "end_to_end_correct": correct,
            "end_to_end_accuracy": round(correct / len(tasks), 4),
            "report_no": report_payload["report_no"],
            "report_content_hash": report_payload["content_hash"],
            "pdf_bytes": len(pdf_response.content),
            "json_bytes": len(json_response.content),
            "audit_total": audit_page["total"],
        }
        (ROOT_DIR / "runs" / "e2e_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n端到端联调全部通过：", json.dumps(summary, ensure_ascii=False))
        client.close()
        reset_task_queue()
        reset_predictor_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
