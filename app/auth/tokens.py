"""无状态签名令牌的签发与校验。

令牌格式：``<base64url(payload_json)>.<base64url(hmac_sha256)>``。
服务端只保存令牌的 SHA-256 摘要，令牌本身不落库。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

from app.errors import AuthenticationError, ValidationError

REQUIRED_CLAIMS = ("sub", "username", "role", "jti", "iat", "exp")


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode(text + padding)
    except Exception as exc:  # pragma: no cover - 输入非法时触发
        raise AuthenticationError("登录令牌格式错误", error_code="invalid_token") from exc


def _sign(payload_segment: str, secret_key: str) -> str:
    signature = hmac.new(secret_key.encode("utf-8"), payload_segment.encode("ascii"), hashlib.sha256).digest()
    return _b64encode(signature)


def hash_token(token: str) -> str:
    """计算令牌摘要，用于会话表主键存储与查询。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenPayload:
    """令牌载荷。"""

    user_id: int
    username: str
    role: str
    jti: str
    issued_at: int
    expires_at: int

    def to_claims(self) -> dict[str, Any]:
        return {
            "sub": self.user_id,
            "username": self.username,
            "role": self.role,
            "jti": self.jti,
            "iat": self.issued_at,
            "exp": self.expires_at,
        }

    @classmethod
    def from_claims(cls, claims: dict[str, Any]) -> "TokenPayload":
        for key in REQUIRED_CLAIMS:
            if key not in claims:
                raise AuthenticationError("登录令牌缺少必要字段", error_code="invalid_token")
        try:
            user_id = int(claims["sub"])
            issued_at = int(claims["iat"])
            expires_at = int(claims["exp"])
        except (TypeError, ValueError) as exc:
            raise AuthenticationError("登录令牌字段类型错误", error_code="invalid_token") from exc
        return cls(
            user_id=user_id,
            username=str(claims["username"]),
            role=str(claims["role"]),
            jti=str(claims["jti"]),
            issued_at=issued_at,
            expires_at=expires_at,
        )

    @property
    def expires_at_db(self) -> str:
        from app.db.connection import TIME_FORMAT
        from datetime import datetime, timezone

        return datetime.fromtimestamp(self.expires_at, tz=timezone.utc).strftime(TIME_FORMAT)


@dataclass(frozen=True)
class IssuedToken:
    """签发结果，包含令牌原文、摘要与过期时间。"""

    token: str
    token_hash: str
    payload: TokenPayload


def issue_token(
    user_id: int,
    username: str,
    role: str,
    *,
    secret_key: str,
    ttl_minutes: int = 720,
    now: int | None = None,
) -> IssuedToken:
    """为指定用户签发签名令牌。"""
    if not secret_key:
        raise ValidationError("令牌签名密钥不能为空")
    if ttl_minutes <= 0:
        raise ValidationError("令牌有效期必须大于 0 分钟")
    issued_at = int(now if now is not None else time.time())
    payload = TokenPayload(
        user_id=int(user_id),
        username=username,
        role=role,
        jti=secrets.token_hex(12),
        issued_at=issued_at,
        expires_at=issued_at + int(ttl_minutes) * 60,
    )
    payload_bytes = json.dumps(payload.to_claims(), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload_segment = _b64encode(payload_bytes)
    signature_segment = _sign(payload_segment, secret_key)
    token = f"{payload_segment}.{signature_segment}"
    return IssuedToken(token=token, token_hash=hash_token(token), payload=payload)


def decode_token(token: str, *, secret_key: str, now: int | None = None) -> TokenPayload:
    """校验签名与有效期并解析令牌载荷。"""
    if not token or not isinstance(token, str):
        raise AuthenticationError("未提供登录令牌", error_code="token_missing")
    parts = token.strip().split(".")
    if len(parts) != 2:
        raise AuthenticationError("登录令牌格式错误", error_code="invalid_token")
    payload_segment, signature_segment = parts
    expected_signature = _sign(payload_segment, secret_key)
    if not hmac.compare_digest(expected_signature, signature_segment):
        raise AuthenticationError("登录令牌签名无效", error_code="invalid_token")
    try:
        claims = json.loads(_b64decode(payload_segment).decode("utf-8"))
    except Exception as exc:
        raise AuthenticationError("登录令牌内容无法解析", error_code="invalid_token") from exc
    if not isinstance(claims, dict):
        raise AuthenticationError("登录令牌内容格式错误", error_code="invalid_token")
    payload = TokenPayload.from_claims(claims)
    current = int(now if now is not None else time.time())
    if payload.expires_at <= current:
        raise AuthenticationError("登录会话已过期，请重新登录", error_code="token_expired")
    return payload
