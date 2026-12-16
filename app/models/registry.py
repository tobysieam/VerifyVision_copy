"""模型构建、版本解析与检查点读写。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.db.connection import Database, get_database
from app.errors import NotFoundError, ValidationError
from app.models.backbones import BACKBONE_CLASSES, PRETRAINED_AVAILABLE

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet18",
    "xception": "Xception",
}


def available_backbones() -> list[str]:
    return list(BACKBONE_CLASSES.keys())


def backbone_display_name(backbone: str) -> str:
    return MODEL_DISPLAY_NAMES.get(backbone, backbone)


def build_model(
    backbone: str,
    *,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """按骨干名称构建单输出二分类模型。"""
    key = (backbone or "").strip().lower()
    if key not in BACKBONE_CLASSES:
        raise ValidationError(
            f"不支持的骨干网络: {backbone}",
            details={"supported": available_backbones()},
        )
    model_class = BACKBONE_CLASSES[key]
    return model_class(pretrained=pretrained, dropout=dropout)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """统计模型总参数量与可训练参数量。"""
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def describe_backbones(pretrained: bool = True) -> list[dict[str, Any]]:
    """构建全部骨干并返回结构说明。"""
    descriptions: list[dict[str, Any]] = []
    for name in available_backbones():
        model = build_model(name, pretrained=pretrained)
        params = count_parameters(model)
        descriptions.append(
            {
                "backbone": name,
                "display_name": backbone_display_name(name),
                "pretrained_available": PRETRAINED_AVAILABLE.get(name, False),
                "pretrained_loaded": bool(getattr(model, "pretrained_loaded", pretrained)),
                "parameters": params["total"],
                "trainable_parameters": params["trainable"],
            }
        )
    return descriptions


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """保存模型权重与训练元数据（先写临时文件再替换）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "backbone": getattr(model, "backbone_name", ""),
        "metadata": dict(metadata or {}),
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """加载检查点并重建模型（结构由检查点内 backbone 字段决定）。"""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise NotFoundError(f"模型权重不存在: {checkpoint_path}", error_code="checkpoint_not_found")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise ValidationError(f"模型权重加载失败: {exc}", error_code="checkpoint_invalid") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValidationError("模型权重文件格式不正确", error_code="checkpoint_invalid")
    backbone = str(payload.get("backbone") or "")
    if backbone not in BACKBONE_CLASSES:
        raise ValidationError(f"检查点包含未知骨干网络: {backbone}", error_code="checkpoint_invalid")
    model = build_model(backbone, pretrained=False)
    try:
        model.load_state_dict(payload["state_dict"], strict=strict)
    except Exception as exc:
        raise ValidationError(f"模型权重与结构不匹配: {exc}", error_code="checkpoint_invalid") from exc
    model.to(device)
    model.eval()
    return model, payload


def resolve_version(version: str | None = None, *, settings: Any | None = None) -> dict[str, Any]:
    """解析配置中的模型版本条目。"""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    versions = settings.get("models.versions", [])
    target = version or str(settings.get("models.active_version"))
    for item in versions:
        if str(item.get("version")) == str(target):
            return dict(item)
    raise NotFoundError(f"模型版本不存在: {target}", error_code="model_version_not_found")


def list_versions(*, settings: Any | None = None) -> list[dict[str, Any]]:
    """列出配置中的全部模型版本并标记当前激活版本。"""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    active = str(settings.get("models.active_version"))
    versions = []
    for item in settings.get("models.versions", []):
        entry = dict(item)
        entry["backbone_display"] = backbone_display_name(str(entry.get("backbone", "")))
        entry["active"] = str(entry.get("version")) == active
        entry["weights_exists"] = settings.resolve_path(str(entry.get("weights", ""))).exists() if entry.get("weights") else False
        versions.append(entry)
    return versions


def set_active_version(version: str, *, settings: Any | None = None, persist: bool = True) -> dict[str, Any]:
    """切换当前激活模型版本，可选写回配置文件。"""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    target = resolve_version(version, settings=settings)
    settings.set("models.active_version", str(target["version"]))
    if persist:
        settings.save()
    return target


class ModelVersionRepository:
    """预留的数据库模型版本记录辅助类（读取 system_config 中的覆盖配置）。"""

    KEY = "models.active_version"

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()

    def get_override(self) -> str | None:
        row = self.db.query_one("SELECT config_value FROM system_config WHERE config_key = ?", (self.KEY,))
        return str(row["config_value"]) if row else None

    def set_override(self, version: str, operator: str = "system") -> None:
        from app.db.connection import now_db_time

        now = now_db_time()
        self.db.execute(
            """
            INSERT INTO system_config (config_key, config_value, updated_by, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(config_key) DO UPDATE SET
                config_value = excluded.config_value,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (self.KEY, str(version), operator, now),
        )
