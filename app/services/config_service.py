"""F8 阈值与模型版本配置服务。

配置项优先级：数据库 system_config 覆盖值 > config/settings.yaml 默认值。
管理员修改通过接口写入数据库并记入审计日志，不改写 YAML 文件。
"""

from __future__ import annotations

import math
from typing import Any

from app.audit.logger import AuditLogger
from app.db.connection import Database, get_database
from app.db.repositories import ConfigRepository
from app.errors import NotFoundError, ValidationError
from app.models.registry import list_versions, resolve_version

KEY_THRESHOLD = "detection.confidence_threshold"
KEY_MODEL_VERSION = "models.active_version"
KEY_MAX_BATCH = "detection.max_batch_size"

DEFAULTS_KEYS: dict[str, str] = {
    "confidence_threshold": KEY_THRESHOLD,
    "active_model_version": KEY_MODEL_VERSION,
    "max_batch_size": KEY_MAX_BATCH,
}

_ALIASES: dict[str, str] = {
    "threshold": "confidence_threshold",
    "confidence_threshold": "confidence_threshold",
    "model_version": "active_model_version",
    "active_model_version": "active_model_version",
    "model": "active_model_version",
    "max_batch_size": "max_batch_size",
    "batch_size": "max_batch_size",
    "detection_budget": "max_batch_size",
}


class ConfigService:
    """读取与更新运行时配置。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.repository = ConfigRepository(self.db)
        self.audit = audit or AuditLogger(self.db)

    def _defaults(self) -> dict[str, Any]:
        return {
            "confidence_threshold": float(self.settings.get("detection.confidence_threshold")),
            "active_model_version": str(self.settings.get("models.active_version")),
            "max_batch_size": int(self.settings.get("detection.max_batch_size")),
        }

    def _known_versions(self) -> list[str]:
        return [str(item.get("version")) for item in self.settings.get("models.versions", [])]

    def get_effective_config(self) -> dict[str, Any]:
        """读取生效配置（数据库覆盖值优先于配置文件）。"""
        defaults = self._defaults()
        stored = self.repository.get_all()
        threshold_raw = stored.get(KEY_THRESHOLD, {}).get("config_value", defaults["confidence_threshold"])
        version_raw = stored.get(KEY_MODEL_VERSION, {}).get("config_value", defaults["active_model_version"])
        batch_raw = stored.get(KEY_MAX_BATCH, {}).get("config_value", defaults["max_batch_size"])
        try:
            threshold = float(threshold_raw)
        except (TypeError, ValueError):
            threshold = defaults["confidence_threshold"]
        if not 0.0 <= threshold <= 1.0:
            threshold = defaults["confidence_threshold"]
        version = str(version_raw)
        if version not in self._known_versions():
            version = defaults["active_model_version"]
        try:
            max_batch = int(batch_raw)
        except (TypeError, ValueError):
            max_batch = defaults["max_batch_size"]
        if max_batch <= 0:
            max_batch = defaults["max_batch_size"]

        overridden_keys = {
            "confidence_threshold": KEY_THRESHOLD in stored,
            "active_model_version": KEY_MODEL_VERSION in stored,
            "max_batch_size": KEY_MAX_BATCH in stored,
        }
        updated_at = None
        updated_by = None
        for row in stored.values():
            if updated_at is None or str(row.get("updated_at", "")) > updated_at:
                updated_at = row.get("updated_at")
                updated_by = row.get("updated_by")
        return {
            "confidence_threshold": threshold,
            "active_model_version": version,
            "max_batch_size": max_batch,
            "defaults": defaults,
            "overridden": overridden_keys,
            "updated_by": updated_by,
            "updated_at": updated_at,
            "updated_at_utc": updated_at,
        }

    def get_confidence_threshold(self) -> float:
        return float(self.get_effective_config()["confidence_threshold"])

    def get_active_version(self) -> str:
        return str(self.get_effective_config()["active_model_version"])

    def get_active_version_info(self) -> dict[str, Any]:
        return resolve_version(self.get_active_version(), settings=self.settings)

    def get_max_batch_size(self) -> int:
        return int(self.get_effective_config()["max_batch_size"])

    def list_model_versions(self) -> list[dict[str, Any]]:
        active = self.get_active_version()
        versions = list_versions(settings=self.settings)
        for item in versions:
            item["active"] = str(item.get("version")) == active
        return versions

    @staticmethod
    def _normalize_changes(changes: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        if not isinstance(changes, dict) or not changes:
            raise ValidationError("配置更新内容不能为空")
        for raw_key, value in changes.items():
            key = _ALIASES.get(str(raw_key).strip().lower())
            if key is None:
                raise ValidationError(
                    f"不支持的配置项: {raw_key}",
                    details={"allowed": sorted(DEFAULTS_KEYS.keys())},
                )
            normalized[key] = value
        return normalized

    def _validate_value(self, key: str, value: Any) -> Any:
        if key == "confidence_threshold":
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValidationError("置信度阈值必须是数值") from exc
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValidationError("置信度阈值必须在 [0, 1] 区间内")
            return round(number, 4)
        if key == "max_batch_size":
            try:
                number = int(value)
            except (TypeError, ValueError) as exc:
                raise ValidationError("批量检测预算必须是正整数") from exc
            if number < 1 or number > 1000:
                raise ValidationError("批量检测预算必须在 1-1000 之间")
            return number
        if key == "active_model_version":
            version = str(value).strip()
            if version not in self._known_versions():
                raise NotFoundError(
                    f"模型版本不存在: {version}",
                    error_code="model_version_not_found",
                    details={"available": self._known_versions()},
                )
            return version
        raise ValidationError(f"未知配置项: {key}")

    def update_config(self, changes: dict[str, Any], *, operator: str = "system") -> dict[str, Any]:
        """管理员更新阈值、模型版本或批量检测预算。"""
        normalized = self._normalize_changes(changes)
        current = self.get_effective_config()
        validated: dict[str, Any] = {}
        for key, value in normalized.items():
            validated[key] = self._validate_value(key, value)

        changes_summary: list[str] = []
        for key, value in validated.items():
            old_value = current.get(key)
            if old_value == value:
                continue
            self.repository.set(DEFAULTS_KEYS[key], str(value), operator)
            if key == "active_model_version":
                current_version_info = self._version_summary(str(old_value))
                new_version_info = self._version_summary(str(value))
                changes_summary.append(
                    f"model_version:{old_value}({current_version_info})->{value}({new_version_info})"
                )
            else:
                changes_summary.append(f"{key}:{old_value}->{value}")
        if changes_summary:
            self.audit.log_config_update(operator, ", ".join(changes_summary))
        return self.get_effective_config()

    def _version_summary(self, version: str) -> str:
        try:
            info = resolve_version(version, settings=self.settings)
            return str(info.get("backbone", ""))
        except Exception:
            return "unknown"

    def reset_defaults(self, *, operator: str = "system") -> dict[str, Any]:
        """清除数据库覆盖值，恢复 config/settings.yaml 默认配置。"""
        removed = self.repository.delete_all()
        if removed:
            self.audit.log_config_update(operator, "reset_to_defaults")
        return self.get_effective_config()
