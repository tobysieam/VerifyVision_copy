#!/usr/bin/env python3
"""环境与配置自检脚本。

用法：
    python scripts/check_env.py            # 仅检查
    python scripts/check_env.py --init     # 检查并创建运行目录
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings, SUPPORTED_BACKBONES  # noqa: E402
from app.errors import ConfigError  # noqa: E402

REQUIRED_MODULES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("streamlit", "streamlit"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("reportlab", "reportlab"),
    ("yaml", "PyYAML"),
    ("pytest", "pytest"),
]


def check_dependencies() -> int:
    missing = 0
    print("== 依赖检查 ==")
    for module_name, package_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  [OK] {package_name:<22} {version}")
        except Exception as exc:  # pragma: no cover - 环境相关
            missing += 1
            print(f"  [缺失] {package_name:<22} {exc}")
    return missing


def check_config(init_dirs: bool) -> None:
    print("== 配置检查 ==")
    settings = get_settings(refresh=True)
    settings.validate()
    print(f"  配置文件      : {settings.source_path}")
    print(f"  应用名称      : {settings.app_name}")
    print(f"  运行环境      : {settings.environment}")
    print(f"  数据库路径    : {settings.database_path}")
    print(f"  当前模型版本  : {settings.get('models.active_version')}")
    print(f"  默认骨干网络  : {settings.get('models.default_backbone')}")
    print(f"  支持骨干列表  : {', '.join(SUPPORTED_BACKBONES)}")
    print(f"  置信度阈值    : {settings.get('detection.confidence_threshold')}")
    for key in ("paths.upload_dir", "paths.dataset_dir", "paths.reports_dir",
                "paths.checkpoints_dir", "paths.runs_dir", "paths.logs_dir"):
        path = settings.resolve_path(settings.get(key))
        print(f"  {key:<20}: {path} ({'存在' if path.exists() else '未创建'})")
    if init_dirs:
        created = settings.ensure_directories()
        print(f"  已确保 {len(created)} 个运行目录存在")


def main() -> int:
    parser = argparse.ArgumentParser(description="VerifyVision 环境与配置自检")
    parser.add_argument("--init", action="store_true", help="检查同时创建运行目录")
    args = parser.parse_args()

    print(f"Python {platform.python_version()} @ {platform.platform()}")
    missing = check_dependencies()
    try:
        check_config(args.init)
    except ConfigError as exc:
        print(f"  [配置错误] {exc}")
        return 2
    if missing:
        print(f"\n发现 {missing} 个缺失依赖，请先执行: pip install -r requirements.txt")
        return 1
    print("\n环境与配置检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
