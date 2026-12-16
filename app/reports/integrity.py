"""报告完整性校验：规范化 JSON 摘要与哈希校验。"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

HASH_ALGORITHM = "SHA-256"
CANONICALIZATION = "json-sorted-compact-utf8"
INTEGRITY_KEY = "integrity"


def strip_integrity(payload: dict[str, Any]) -> dict[str, Any]:
    """返回不包含 integrity 字段的报告核心内容。"""
    return {key: copy.deepcopy(value) for key, value in payload.items() if key != INTEGRITY_KEY}


def canonical_json(payload: dict[str, Any]) -> str:
    """按固定规则序列化报告内容（键排序、紧凑分隔、UTF-8 原文）。"""
    core = strip_integrity(payload)
    return json.dumps(core, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_content_hash(payload: dict[str, Any]) -> str:
    """计算报告核心内容的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def attach_integrity(payload: dict[str, Any]) -> dict[str, Any]:
    """在报告副本上附加 integrity 校验块。"""
    result = strip_integrity(payload)
    result[INTEGRITY_KEY] = {
        "algorithm": HASH_ALGORITHM,
        "canonicalization": CANONICALIZATION,
        "content_hash": compute_content_hash(result),
    }
    return result


def verify_integrity(
    payload: dict[str, Any],
    *,
    expected_hash: str | None = None,
) -> dict[str, Any]:
    """校验报告内容哈希是否与内嵌摘要及期望摘要一致。"""
    computed = compute_content_hash(payload)
    integrity = payload.get(INTEGRITY_KEY) if isinstance(payload.get(INTEGRITY_KEY), dict) else {}
    embedded = integrity.get("content_hash")
    checks = {
        "embedded_matches": bool(embedded) and embedded == computed,
        "expected_matches": expected_hash is None or str(expected_hash).lower() == computed,
    }
    valid = all(checks.values())
    return {
        "valid": bool(valid),
        "algorithm": HASH_ALGORITHM,
        "canonicalization": CANONICALIZATION,
        "computed_hash": computed,
        "embedded_hash": embedded,
        "expected_hash": str(expected_hash).lower() if expected_hash else None,
        "checks": checks,
    }
