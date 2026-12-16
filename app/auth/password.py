"""密码哈希与口令策略。

采用标准库 hashlib.pbkdf2_hmac 实现加盐慢哈希，存储格式：
``pbkdf2_sha256$<迭代次数>$<salt_hex>$<hash_hex>``
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import string

from app.errors import ValidationError

ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 120000
SALT_BYTES = 16
HASH_BYTES = 32

USERNAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{2,31}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


def hash_password(password: str, *, iterations: int | None = None, salt: bytes | None = None) -> str:
    """生成加盐密码哈希字符串。"""
    if not isinstance(password, str) or not password:
        raise ValidationError("密码不能为空")
    rounds = int(iterations or DEFAULT_ITERATIONS)
    if rounds < 1000:
        raise ValidationError("密码哈希迭代次数过低")
    salt_bytes = salt if salt is not None else os.urandom(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, rounds, dklen=HASH_BYTES)
    return f"{ALGORITHM}${rounds}${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """校验明文密码与存储哈希是否匹配，格式异常时返回 False。"""
    if not password or not stored_hash:
        return False
    try:
        algorithm, rounds_text, salt_hex, digest_hex = stored_hash.split("$", 3)
        if algorithm != ALGORITHM:
            return False
        rounds = int(rounds_text)
        salt_bytes = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, rounds, dklen=len(expected))
    return hmac.compare_digest(actual, expected)


def needs_rehash(stored_hash: str, *, current_iterations: int | None = None) -> bool:
    """判断已有哈希是否需要用更高迭代次数重新生成。"""
    try:
        _, rounds_text, _, _ = stored_hash.split("$", 3)
        rounds = int(rounds_text)
    except (ValueError, TypeError):
        return True
    target = int(current_iterations or DEFAULT_ITERATIONS)
    return rounds < target


def validate_username(username: str) -> str:
    """校验用户名格式：字母开头，3-32 位字母数字下划线。"""
    value = (username or "").strip()
    if not USERNAME_PATTERN.match(value):
        raise ValidationError(
            "用户名要求 3-32 位，以字母开头，仅包含字母、数字与下划线",
            details={"field": "username"},
        )
    return value


def validate_password_strength(password: str) -> str:
    """校验密码强度：长度 8-128，同时包含字母与数字。"""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValidationError(
            f"密码长度至少 {MIN_PASSWORD_LENGTH} 位",
            details={"field": "password"},
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValidationError(
            f"密码长度不能超过 {MAX_PASSWORD_LENGTH} 位",
            details={"field": "password"},
        )
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        raise ValidationError(
            "密码必须同时包含字母与数字",
            details={"field": "password"},
        )
    return password


def generate_temp_password(length: int = 12) -> str:
    """生成满足强度要求的随机初始密码。"""
    length = max(12, min(int(length), 32))
    alphabet = string.ascii_letters + string.digits
    while True:
        candidate = "".join(secrets.choice(alphabet) for _ in range(length))
        if any(ch.isalpha() for ch in candidate) and any(ch.isdigit() for ch in candidate):
            return candidate
