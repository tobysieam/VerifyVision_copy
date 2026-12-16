"""检测报告 JSON 导出与读取。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.errors import ValidationError
from app.reports.integrity import attach_integrity, verify_integrity


def to_json_bytes(payload: dict[str, Any], *, indent: int | None = 2) -> bytes:
    """把报告内容序列化为 UTF-8 JSON 字节。"""
    if indent is None:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True)
    return text.encode("utf-8")


def from_json_bytes(data: bytes) -> dict[str, Any]:
    """解析 JSON 字节为字典。"""
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ValidationError(f"报告 JSON 解析失败: {exc}", error_code="report_json_invalid") from exc
    if not isinstance(payload, dict):
        raise ValidationError("报告 JSON 顶层必须是对象", error_code="report_json_invalid")
    return payload


def write_json_file(path: Path | str, payload: dict[str, Any]) -> Path:
    """把报告写入本地 JSON 文件（原子替换）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_bytes(to_json_bytes(payload))
    tmp_path.replace(target)
    return target


def read_json_file(path: Path | str) -> dict[str, Any]:
    """读取本地 JSON 报告文件。"""
    target = Path(path)
    if not target.exists():
        raise ValidationError(f"报告文件不存在: {target}", error_code="report_file_missing")
    return from_json_bytes(target.read_bytes())


def export_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """确保导出的 JSON 带有完整性校验块。"""
    enriched = attach_integrity(payload)
    report = verify_integrity(enriched)
    if not report["valid"]:
        raise ValidationError("报告完整性校验失败", error_code="report_integrity_failed")
    return enriched


def verify_json_payload(payload: dict[str, Any], expected_hash: str | None = None) -> dict[str, Any]:
    """校验 JSON 报告内容。"""
    return verify_integrity(payload, expected_hash=expected_hash)
