"""全局配置加载、校验、路径解析与持久化。

配置文件采用 YAML，默认位于 ``config/settings.yaml``。
支持通过环境变量 ``VERIFYVISION_CONFIG`` 指定配置文件路径，
通过 ``VERIFYVISION_SECRET_KEY`` 覆盖签名密钥，
通过 ``VERIFYVISION_ENV`` 覆盖运行环境标识。
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

from app.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

ENV_CONFIG_PATH = "VERIFYVISION_CONFIG"
ENV_SECRET_KEY = "VERIFYVISION_SECRET_KEY"
ENV_APP_ENV = "VERIFYVISION_ENV"

SUPPORTED_BACKBONES = ("efficientnet_b0", "resnet18", "xception")
SUPPORTED_ROLES = ("auditor", "investigator", "admin")

_MISSING = object()

# 内置兜底配置：YAML 缺项时用此默认值补齐，避免因配置项缺失导致运行期异常。
DEFAULT_CONFIG: dict[str, Any] = {
    "app": {
        "name": "VerifyVision 图像伪造检测系统",
        "environment": "development",
        "host": "127.0.0.1",
        "api_port": 8000,
        "web_port": 8501,
        "api_base_url": "http://127.0.0.1:8000",
    },
    "paths": {
        "data_dir": "data",
        "upload_dir": "data/uploads",
        "dataset_dir": "data/datasets",
        "reports_dir": "data/reports",
        "checkpoints_dir": "checkpoints",
        "runs_dir": "runs",
        "logs_dir": "logs",
        "database": "data/verifyvision.db",
    },
    "auth": {
        "secret_key": "verifyvision-dev-secret-change-in-production",
        "token_ttl_minutes": 720,
        "pbkdf2_iterations": 120000,
        "max_login_failures": 5,
        "lock_minutes": 15,
    },
    "detection": {
        "confidence_threshold": 0.85,
        "decision_boundary": 0.5,
        "max_batch_size": 200,
        "max_file_size_mb": 20,
        "preprocess_size": 256,
        "allowed_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"],
    },
    "models": {
        "default_backbone": "efficientnet_b0",
        "active_version": "v1",
        "versions": [
            {
                "version": "v1",
                "backbone": "efficientnet_b0",
                "input_size": 256,
                "weights": "checkpoints/efficientnet_b0_best.pt",
                "description": "EfficientNet-B0 基线模型",
            }
        ],
    },
    "training": {
        "seed": 42,
        "epochs": 20,
        "batch_size": 32,
        "learning_rate": 0.0001,
        "weight_decay": 0.0001,
        "optimizer": "adam",
        "loss": "bce",
        "input_size": 256,
        "num_workers": 4,
        "val_split": 0.15,
        "test_split": 0.15,
        "early_stop_patience": 5,
        "scheduler_patience": 3,
        "scheduler_factor": 0.5,
    },
    "audit": {
        "enabled": True,
        "default_page_size": 50,
        "max_page_size": 200,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个字典，返回新字典，不修改入参。"""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class Settings:
    """配置访问对象，提供点路径取值、修改、路径解析与落盘能力。"""

    def __init__(self, data: dict[str, Any], source_path: Path | None = None) -> None:
        self._data = copy.deepcopy(data)
        self.source_path = Path(source_path).resolve() if source_path else DEFAULT_CONFIG_PATH
        self.root_dir = PROJECT_ROOT

    # ---------- 读取 ----------
    def get(self, dotted_key: str, default: Any = _MISSING) -> Any:
        """按 ``a.b.c`` 点路径读取配置项。"""
        node: Any = self._data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise ConfigError(f"缺少配置项: {dotted_key}")
                return default
            node = node[part]
        return copy.deepcopy(node)

    def require(self, dotted_key: str) -> Any:
        """读取配置项，缺失即抛出 ConfigError。"""
        return self.get(dotted_key)

    def section(self, name: str) -> dict[str, Any]:
        """返回某个配置段的深拷贝。"""
        value = self.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"配置段 {name} 必须是字典类型")
        return value

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    @property
    def app_name(self) -> str:
        return str(self.get("app.name"))

    @property
    def environment(self) -> str:
        return str(self.get("app.environment", "development"))

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"prod", "production"}

    @property
    def database_path(self) -> Path:
        return self.resolve_path("paths.database")

    @property
    def upload_dir(self) -> Path:
        return self.resolve_path("paths.upload_dir")

    @property
    def reports_dir(self) -> Path:
        return self.resolve_path("paths.reports_dir")

    @property
    def checkpoints_dir(self) -> Path:
        return self.resolve_path("paths.checkpoints_dir")

    @property
    def dataset_dir(self) -> Path:
        return self.resolve_path("paths.dataset_dir")

    @property
    def runs_dir(self) -> Path:
        return self.resolve_path("paths.runs_dir")

    @property
    def logs_dir(self) -> Path:
        return self.resolve_path("paths.logs_dir")

    @property
    def api_base_url(self) -> str:
        return str(self.get("app.api_base_url")).rstrip("/")

    # ---------- 修改 ----------
    def set(self, dotted_key: str, value: Any) -> None:
        """按点路径写入配置项，中间层不存在时自动创建。"""
        parts = dotted_key.split(".")
        node = self._data
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = copy.deepcopy(value)

    def update(self, changes: dict[str, Any]) -> None:
        """批量写入配置项。"""
        for key, value in changes.items():
            self.set(key, value)

    def merge(self, partial: dict[str, Any]) -> None:
        """按字典层级递归合并到当前配置。"""
        self._data = _deep_merge(self._data, partial)

    # ---------- 路径 ----------
    def resolve_path(self, path_or_key: str | Path) -> Path:
        """把配置键或相对路径解析为项目根目录下的绝对路径。"""
        if (
            isinstance(path_or_key, str)
            and "." in path_or_key
            and "/" not in path_or_key
            and "\\" not in path_or_key
            and not path_or_key.startswith(".")
        ):
            candidate = self.get(path_or_key, _MISSING)
            if candidate is not _MISSING and isinstance(candidate, str):
                path_or_key = candidate
        path = Path(path_or_key)
        if not path.is_absolute():
            path = self.root_dir / path
        return path.resolve()

    def path_keys(self) -> Iterable[str]:
        """列出所有路径类配置键（不含 database 文件本身）。"""
        return ("paths.data_dir", "paths.upload_dir", "paths.dataset_dir", "paths.reports_dir",
                "paths.checkpoints_dir", "paths.runs_dir", "paths.logs_dir")

    def ensure_directories(self) -> list[Path]:
        """创建全部运行目录，返回已创建的目录列表。"""
        created: list[Path] = []
        for key in ("paths.data_dir", "paths.upload_dir", "paths.dataset_dir",
                    "paths.reports_dir", "paths.checkpoints_dir", "paths.runs_dir",
                    "paths.logs_dir"):
            directory = self.resolve_path(self.get(key))
            directory.mkdir(parents=True, exist_ok=True)
            created.append(directory)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        return created

    # ---------- 校验 ----------
    def validate(self) -> None:
        """校验配置的完整性与取值范围，非法时抛出 ConfigError。"""
        for name in ("app", "paths", "auth", "detection", "models", "training", "audit"):
            if not isinstance(self._data.get(name), dict):
                raise ConfigError(f"缺少配置段: {name}")

        api_port = self.get("app.api_port")
        if not isinstance(api_port, int) or not 1 <= api_port <= 65535:
            raise ConfigError("app.api_port 必须是 1-65535 的整数")

        secret = str(self.get("auth.secret_key") or "")
        if not secret:
            raise ConfigError("auth.secret_key 不能为空")
        if self.is_production and secret == DEFAULT_CONFIG["auth"]["secret_key"]:
            raise ConfigError("生产环境必须通过环境变量或配置文件更换 auth.secret_key")

        if int(self.get("auth.token_ttl_minutes")) <= 0:
            raise ConfigError("auth.token_ttl_minutes 必须大于 0")
        if int(self.get("auth.pbkdf2_iterations")) < 10000:
            raise ConfigError("auth.pbkdf2_iterations 不应小于 10000")

        threshold = float(self.get("detection.confidence_threshold"))
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError("detection.confidence_threshold 必须在 [0, 1] 区间内")
        boundary = float(self.get("detection.decision_boundary"))
        if not 0.0 < boundary < 1.0:
            raise ConfigError("detection.decision_boundary 必须在 (0, 1) 区间内")
        if int(self.get("detection.preprocess_size")) <= 0:
            raise ConfigError("detection.preprocess_size 必须大于 0")
        extensions = self.get("detection.allowed_extensions")
        if not isinstance(extensions, list) or not extensions:
            raise ConfigError("detection.allowed_extensions 必须是非空列表")

        versions = self.get("models.versions")
        if not isinstance(versions, list) or not versions:
            raise ConfigError("models.versions 至少需要一个模型版本")
        version_names = set()
        for item in versions:
            if not isinstance(item, dict):
                raise ConfigError("models.versions 的元素必须是字典")
            if item.get("backbone") not in SUPPORTED_BACKBONES:
                raise ConfigError(f"不支持的骨干网络: {item.get('backbone')}")
            if not item.get("version"):
                raise ConfigError("模型版本缺少 version 字段")
            if int(item.get("input_size", 0)) <= 0:
                raise ConfigError(f"模型版本 {item.get('version')} 的 input_size 非法")
            version_names.add(str(item["version"]))
        if str(self.get("models.active_version")) not in version_names:
            raise ConfigError("models.active_version 必须存在于 models.versions 中")
        if str(self.get("models.default_backbone")) not in SUPPORTED_BACKBONES:
            raise ConfigError("models.default_backbone 不在支持的骨干列表中")

        if int(self.get("training.epochs")) <= 0:
            raise ConfigError("training.epochs 必须大于 0")
        if int(self.get("training.batch_size")) <= 0:
            raise ConfigError("training.batch_size 必须大于 0")
        lr = float(self.get("training.learning_rate"))
        if not 0.0 < lr < 1.0:
            raise ConfigError("training.learning_rate 必须在 (0, 1) 区间内")
        val_split = float(self.get("training.val_split"))
        test_split = float(self.get("training.test_split"))
        if val_split < 0 or test_split < 0 or val_split + test_split >= 1.0:
            raise ConfigError("training 的验证/测试划分比例之和必须小于 1")

        default_page = int(self.get("audit.default_page_size"))
        max_page = int(self.get("audit.max_page_size"))
        if default_page <= 0 or max_page <= 0 or default_page > max_page:
            raise ConfigError("audit 分页大小配置非法")

    # ---------- 保存 ----------
    def save(self, path: Path | str | None = None) -> Path:
        """把当前配置写回 YAML 文件（先写临时文件再替换）。"""
        self.validate()
        target = Path(path).resolve() if path else self.source_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self._data, handle, allow_unicode=True, sort_keys=False)
        tmp_path.replace(target)
        return target


def load_settings(
    config_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """加载配置文件并与内置默认值合并，支持环境变量覆盖。"""
    env_path = os.environ.get(ENV_CONFIG_PATH)
    resolved = Path(config_path or env_path or DEFAULT_CONFIG_PATH).resolve()
    if not resolved.exists():
        raise ConfigError(f"配置文件不存在: {resolved}")
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件解析失败: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("配置文件顶层必须是映射结构")

    merged = _deep_merge(DEFAULT_CONFIG, raw)
    if overrides:
        merged = _deep_merge(merged, overrides)

    secret_override = os.environ.get(ENV_SECRET_KEY)
    if secret_override:
        merged.setdefault("auth", {})["secret_key"] = secret_override
    env_override = os.environ.get(ENV_APP_ENV)
    if env_override:
        merged.setdefault("app", {})["environment"] = env_override

    settings = Settings(merged, resolved)
    settings.validate()
    return settings


_CACHED_SETTINGS: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    """获取进程内缓存的全局配置对象。"""
    global _CACHED_SETTINGS
    if _CACHED_SETTINGS is None or refresh:
        _CACHED_SETTINGS = load_settings()
    return _CACHED_SETTINGS


def reset_settings() -> None:
    """清除全局配置缓存（主要用于测试）。"""
    global _CACHED_SETTINGS
    _CACHED_SETTINGS = None
