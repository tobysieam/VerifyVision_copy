"""F1 用户与权限模块测试。"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.auth.models import (
    PERM_AUDIT_VIEW,
    PERM_CONFIG_MODEL,
    PERM_RECORD_VIEW_ALL,
    PERM_RECORD_VIEW_OWN,
    PERM_REVIEW_SUBMIT,
    role_has_permission,
)
from app.auth.password import (
    generate_temp_password,
    hash_password,
    needs_rehash,
    validate_password_strength,
    validate_username,
    verify_password,
)
from app.auth.tokens import decode_token, hash_token, issue_token
from app.db.connection import now_db_time, to_db_time, utc_now
from app.errors import (
    AuthenticationError,
    ConflictError,
    PermissionDeniedError,
    TooManyRequestsError,
    ValidationError,
)


def test_password_hash_roundtrip():
    stored = hash_password("Secret123", iterations=10000)
    assert stored.startswith("pbkdf2_sha256$10000$")
    assert verify_password("Secret123", stored) is True
    assert verify_password("secret123", stored) is False
    assert verify_password("", stored) is False
    assert verify_password("Secret123", "broken-hash") is False
    assert len(stored.split("$")[2]) == 32
    assert needs_rehash(stored, current_iterations=20000) is True
    assert needs_rehash(stored, current_iterations=10000) is False


def test_password_hash_uses_random_salt():
    first = hash_password("Secret123", iterations=10000)
    second = hash_password("Secret123", iterations=10000)
    assert first != second
    assert verify_password("Secret123", first)
    assert verify_password("Secret123", second)


def test_username_and_password_validation():
    assert validate_username("  alice_01 ") == "alice_01"
    with pytest.raises(ValidationError):
        validate_username("1alice")
    with pytest.raises(ValidationError):
        validate_username("ab")
    with pytest.raises(ValidationError):
        validate_password_strength("short1")
    with pytest.raises(ValidationError):
        validate_password_strength("onlyletters")
    with pytest.raises(ValidationError):
        validate_password_strength("12345678")
    temp = generate_temp_password()
    assert validate_password_strength(temp) == temp


def test_token_issue_decode_and_tamper():
    issued = issue_token(7, "alice", "auditor", secret_key="k1", ttl_minutes=10, now=1_700_000_000)
    assert issued.token_hash == hash_token(issued.token)
    payload = decode_token(issued.token, secret_key="k1", now=1_700_000_100)
    assert payload.user_id == 7
    assert payload.username == "alice"
    assert payload.role == "auditor"
    assert payload.expires_at == 1_700_000_000 + 600

    with pytest.raises(AuthenticationError) as exc_info:
        decode_token(issued.token, secret_key="wrong", now=1_700_000_100)
    assert exc_info.value.error_code == "invalid_token"

    with pytest.raises(AuthenticationError) as expired:
        decode_token(issued.token, secret_key="k1", now=1_700_000_700)
    assert expired.value.error_code == "token_expired"

    with pytest.raises(AuthenticationError):
        decode_token("not-a-token", secret_key="k1")


def test_register_and_login(auth):
    user = auth.register("alice", "Alice@1234", role="auditor", display_name="审核员甲")
    assert user["username"] == "alice"
    assert user["role"] == "auditor"
    assert "password_hash" not in user

    result = auth.login("alice", "Alice@1234", client_info="pytest")
    assert result["token_type"] == "Bearer"
    assert result["user"]["username"] == "alice"

    context = auth.authenticate(result["token"])
    assert context.username == "alice"
    assert context.has_permission(PERM_REVIEW_SUBMIT) is True
    assert context.has_permission(PERM_AUDIT_VIEW) is False

    with pytest.raises(PermissionDeniedError):
        context.require_permission(PERM_AUDIT_VIEW)


def test_register_validation_and_duplicate(auth):
    with pytest.raises(ValidationError):
        auth.register("x", "Alice@1234")
    with pytest.raises(ValidationError):
        auth.register("alice", "weak")
    with pytest.raises(ValidationError):
        auth.register("alice", "Alice@1234", role="superadmin")

    auth.register("alice", "Alice@1234")
    with pytest.raises(ConflictError):
        auth.register("alice", "Another@123")


def test_login_failures_and_lockout(auth, db):
    auth.register("bobby", "Bobby@1234")
    for attempt in range(2):
        with pytest.raises(AuthenticationError):
            auth.login("bobby", "wrong-pass1")
    # 第三次错误触发锁定（测试配置 max_login_failures=3）
    with pytest.raises(TooManyRequestsError):
        auth.login("bobby", "wrong-pass1")
    with pytest.raises(TooManyRequestsError):
        auth.login("bobby", "Bobby@1234")

    # 将锁定时间改到过去，验证可正常登录
    past = to_db_time(utc_now() - timedelta(minutes=1))
    db.execute("UPDATE user SET locked_until = ? WHERE username = 'bobby'", (past,))
    result = auth.login("bobby", "Bobby@1234")
    assert result["token"]
    record = db.query_one("SELECT failed_attempts, locked_until FROM user WHERE username = ?", ("bobby",))
    assert record["failed_attempts"] == 0
    assert record["locked_until"] is None


def test_unknown_user_and_disabled_account(auth, admin_token):
    with pytest.raises(AuthenticationError) as exc_info:
        auth.login("nobody", "Whatever@123")
    assert exc_info.value.status_code == 401

    auth.register("carol", "Carol@1234")
    admin_context = auth.authenticate(admin_token)
    carol_id = auth.users.get_by_username("carol")["user_id"]
    auth.set_active(carol_id, False, operator=admin_context.username)
    with pytest.raises(PermissionDeniedError):
        auth.login("carol", "Carol@1234")


def test_logout_and_session_checks(auth, db):
    auth.register("david", "David@1234")
    token = auth.login("david", "David@1234")["token"]
    assert auth.logout(token) is True
    assert auth.logout(token) is False
    with pytest.raises(AuthenticationError) as exc_info:
        auth.authenticate(token)
    assert exc_info.value.error_code == "session_revoked"

    with pytest.raises(AuthenticationError) as missing:
        auth.authenticate(None)
    assert missing.value.error_code == "token_missing"

    # 构造一个签名有效但会话已过期的令牌
    issued = issue_token(1, "david", "investigator", secret_key=auth._secret_key, ttl_minutes=60)
    db.execute(
        "INSERT INTO session (token_hash, user_id, created_at, expires_at, revoked_at, client_info) VALUES (?, 1, ?, ?, NULL, '')",
        (issued.token_hash, now_db_time(), to_db_time(utc_now() - timedelta(minutes=1))),
    )
    with pytest.raises(AuthenticationError) as expired:
        auth.authenticate(issued.token)
    assert expired.value.error_code == "session_expired"


def test_role_permissions_matrix():
    assert role_has_permission("admin", PERM_CONFIG_MODEL) is True
    assert role_has_permission("auditor", PERM_CONFIG_MODEL) is False
    assert role_has_permission("auditor", PERM_RECORD_VIEW_ALL) is True
    assert role_has_permission("investigator", PERM_RECORD_VIEW_ALL) is False
    assert role_has_permission("investigator", PERM_RECORD_VIEW_OWN) is True
    assert role_has_permission("investigator", PERM_REVIEW_SUBMIT) is False
    assert role_has_permission("unknown", PERM_RECORD_VIEW_OWN) is False


def test_user_management_guards(auth, admin_token):
    context = auth.authenticate(admin_token)
    admin_id = context.user.user_id
    with pytest.raises(ValidationError):
        auth.set_role(admin_id, "auditor", operator=context.username)
    with pytest.raises(ValidationError):
        auth.set_active(admin_id, False, operator=context.username)

    created = auth.register("erin", "Erin@1234", role="investigator")
    updated = auth.set_role(created["user_id"], "auditor", operator=context.username)
    assert updated["role"] == "auditor"
    disabled = auth.set_active(created["user_id"], False, operator=context.username)
    assert disabled["is_active"] is False

    listed = auth.list_users()
    assert listed["total"] >= 2
    assert "roles" in listed
    assert auth.get_user(created["user_id"])["username"] == "erin"


def test_password_change_and_reset(auth, admin_token):
    auth.register("frank", "Frank@1234")
    token = auth.login("frank", "Frank@1234")["token"]
    user_id = auth.authenticate(token).user.user_id

    with pytest.raises(AuthenticationError):
        auth.change_password(user_id, "Wrong@1234", "NewPass@123")
    with pytest.raises(ValidationError):
        auth.change_password(user_id, "Frank@1234", "Frank@1234")

    auth.change_password(user_id, "Frank@1234", "NewPass@123")
    with pytest.raises(AuthenticationError):
        auth.authenticate(token)  # 改密后旧会话失效
    assert auth.login("frank", "NewPass@123")["token"]

    admin = auth.authenticate(admin_token)
    reset = auth.reset_password(user_id, operator=admin.username)
    assert validate_password_strength(reset["password"]) == reset["password"]
    assert auth.login("frank", reset["password"])["token"]
