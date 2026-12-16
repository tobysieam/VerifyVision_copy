"""F9 审计日志与统计模块测试。"""

from __future__ import annotations

from datetime import timedelta

from app.audit.logger import AuditAction, AuditLogger
from app.audit.statistics import StatisticsService
from app.db.connection import now_db_time, to_db_time, utc_now


def test_audit_record_and_query(audit, db):
    first = audit.log_login("alice", True)
    second = audit.log_login("alice", False, "invalid_password")
    audit.log_config_update("admin", "threshold: 0.80 -> 0.85")

    assert first > 0
    assert second > first

    page = audit.query_logs(operator="alice")
    assert page["total"] == 2
    assert len(page["items"]) == 2
    assert page["items"][0]["action"] == AuditAction.LOGIN_FAILED

    failures = audit.query_logs(result="failure")
    assert failures["total"] == 1
    assert failures["items"][0]["result"] == "failure"

    keyword_hits = audit.query_logs(keyword="threshold")
    assert keyword_hits["total"] == 1
    assert "0.85" in keyword_hits["items"][0]["target"]

    paged = audit.query_logs(page=2, page_size=2)
    assert paged["page"] == 2
    assert paged["page_size"] == 2
    assert paged["pages"] == 2
    assert len(paged["items"]) == 1

    assert AuditAction.LOGIN in audit.available_actions()
    assert "alice" in audit.available_operators() or "admin" in audit.available_operators()


def test_audit_disabled_skips_writing(db):
    logger = AuditLogger(db, enabled=False)
    assert logger.record("alice", AuditAction.LOGIN, "user:alice") == 0
    assert db.scalar("SELECT COUNT(*) FROM audit", (), 0) == 0


def test_audit_convenience_methods(audit):
    audit.log_register("newbie", "auditor")
    audit.log_image_import("auditor", imported=3, duplicated=1, failed=0, source="audit")
    audit.log_detect_submit("auditor", "task-1", "a" * 64)
    audit.log_detect_complete("auditor", "task-1", 1, "forged", 0.97)
    audit.log_detect_failed("auditor", "task-2", "decode error")
    audit.log_review("auditor", 1, "real")
    audit.log_report_create("auditor", 5, "RPT-20260101-0001")
    audit.log_report_export("investigator", 5, "pdf")
    audit.log_report_export("investigator", 5, "json")
    audit.log_user_manage("admin", "newbie", "role->investigator")

    actions = set(audit.available_actions())
    assert {
        AuditAction.REGISTER,
        AuditAction.IMAGE_IMPORT,
        AuditAction.DETECT_SUBMIT,
        AuditAction.DETECT_COMPLETE,
        AuditAction.DETECT_FAILED,
        AuditAction.REVIEW_SUBMIT,
        AuditAction.REPORT_CREATE,
        AuditAction.REPORT_EXPORT_PDF,
        AuditAction.REPORT_EXPORT_JSON,
        AuditAction.USER_UPDATE,
    }.issubset(actions)

    failed = audit.query_logs(result="failure", action=AuditAction.DETECT_FAILED)
    assert failed["total"] == 1
    assert "decode error" in failed["items"][0]["target"]


def _seed_detection_data(db):
    today = now_db_time()
    yesterday = to_db_time(utc_now() - timedelta(days=1))
    for index, (verdict, confidence, created_at) in enumerate(
        [
            ("forged", 0.96, today),
            ("real", 0.92, today),
            ("real", 0.60, today),
            ("forged", 0.41, yesterday),
        ],
        start=1,
    ):
        image_hash = f"{index:064d}"
        db.execute(
            "INSERT INTO image (image_hash, file_path, width, height, source, created_at) VALUES (?, ?, 256, 256, 'audit', ?)",
            (image_hash, f"data/uploads/{image_hash}.jpg", created_at),
        )
        db.execute(
            "INSERT INTO detection (image_hash, verdict, confidence, model_version, created_at) VALUES (?, ?, ?, 'v1', ?)",
            (image_hash, verdict, confidence, created_at),
        )
    db.execute(
        "INSERT INTO review (detection_id, reviewer, final_verdict, note, created_at, updated_at) VALUES (3, 'auditor', 'forged', '复核确认', ?, ?)",
        (today, today),
    )
    db.execute(
        "INSERT INTO report (detection_id, report_no, title, content_hash, created_by, created_at) VALUES (1, 'RPT-001', '检测报告', 'abc', 'investigator', ?)",
        (today,),
    )


def test_statistics_overview(db):
    _seed_detection_data(db)
    stats = StatisticsService(db, low_confidence_threshold=0.85)
    overview = stats.overview()
    assert overview["images"] == 4
    assert overview["detections"] == 4
    assert overview["real"] == 2
    assert overview["forged"] == 2
    assert overview["forged_ratio"] == 0.5
    assert overview["low_confidence"] == 2
    assert overview["reviewed"] == 1
    assert overview["pending_review"] == 1
    assert overview["today_detections"] == 3
    assert overview["reports"] == 1
    assert overview["low_confidence_threshold"] == 0.85

    assert stats.verdict_distribution() == {"real": 2, "forged": 2}

    models = stats.model_distribution()
    assert models[0]["model_version"] == "v1"
    assert models[0]["total"] == 4
    assert models[0]["forged"] == 2

    daily = stats.daily_detection_counts(days=3)
    assert len(daily) == 3
    assert daily[-1]["total"] == 3
    assert daily[-2]["total"] == 1
    assert sum(item["forged"] for item in daily) == 2

    histogram = stats.confidence_histogram(bins=10)
    assert sum(histogram["counts"]) == 4
    assert histogram["total"] == 4
    assert len(histogram["edges"]) == 11


def test_audit_summary(db):
    _seed_detection_data(db)
    audit = AuditLogger(db, enabled=True)
    audit.log_login("alice", True)
    audit.log_login("alice", False, "invalid_password")
    audit.log_login("bob", False, "invalid_password")
    summary = StatisticsService(db).audit_summary(days=7)
    by_action = {item["action"]: item for item in summary}
    assert by_action[AuditAction.LOGIN]["total"] == 1
    assert by_action[AuditAction.LOGIN_FAILED]["total"] == 2
    assert by_action[AuditAction.LOGIN_FAILED]["failures"] == 2
