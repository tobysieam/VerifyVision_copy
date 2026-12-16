"""pytest 公共夹具：临时配置、临时数据库与认证服务。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.audit.logger import AuditLogger  # noqa: E402
from app.auth.service import AuthService  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.db.connection import Database, configure_database, reset_database_cache  # noqa: E402


@pytest.fixture()
def settings(tmp_path):
    overrides = {
        "app": {"environment": "testing"},
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "upload_dir": str(tmp_path / "data" / "uploads"),
            "dataset_dir": str(tmp_path / "data" / "datasets"),
            "reports_dir": str(tmp_path / "data" / "reports"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "runs_dir": str(tmp_path / "runs"),
            "logs_dir": str(tmp_path / "logs"),
            "database": str(tmp_path / "data" / "test.db"),
        },
        "auth": {
            "secret_key": "unit-test-secret-key",
            "pbkdf2_iterations": 10000,
            "token_ttl_minutes": 60,
            "max_login_failures": 3,
            "lock_minutes": 5,
        },
        "detection": {"confidence_threshold": 0.85},
    }
    loaded = load_settings(overrides=overrides)
    loaded.ensure_directories()
    return loaded


@pytest.fixture()
def db(tmp_path, settings):
    database = Database(settings.database_path)
    database.initialize()
    configure_database(database)
    yield database
    reset_database_cache()


@pytest.fixture()
def audit(db, settings):
    return AuditLogger(db, enabled=True)


@pytest.fixture()
def auth(db, settings, audit):
    return AuthService(db, settings=settings, audit=audit)


@pytest.fixture()
def admin_token(auth):
    auth.register("admin_u", "Admin@12345", role="admin", display_name="管理员")
    return auth.login("admin_u", "Admin@12345")["token"]


@pytest.fixture()
def auditor_token(auth):
    auth.register("auditor_u", "Auditor@123", role="auditor", display_name="审核员")
    return auth.login("auditor_u", "Auditor@123")["token"]


@pytest.fixture()
def investigator_token(auth):
    auth.register("investigator_u", "Invest@123", role="investigator", display_name="取证人员")
    return auth.login("investigator_u", "Invest@123")["token"]
