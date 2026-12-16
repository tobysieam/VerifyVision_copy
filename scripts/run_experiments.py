#!/usr/bin/env python3
"""一键运行 E1/E2/E3 对比实验并汇总结果。

用法示例：
    python3 scripts/run_experiments.py
    python3 scripts/run_experiments.py --experiments E1 E2 E3 --num-workers 2
    python3 scripts/run_experiments.py --experiments E2 E3 --best-backbone resnet18 --best-size 256
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import load_settings  # noqa: E402
from app.models.registry import available_backbones  # noqa: E402
from app.training.experiments import run_experiment_suite  # noqa: E402

LOGGER = logging.getLogger("verifyvision.experiments")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 E1/E2/E3 图像伪造检测对比实验")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("E1", "E2", "E3"),
        default=["E1", "E2", "E3"],
        help="要运行的实验编号，默认全部",
    )
    parser.add_argument("--dataset", default=None, help="数据集根目录")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮次，默认读取配置（20）")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小，默认读取配置（32）")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader 工作进程数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", default="cpu", help="运行设备")
    parser.add_argument("--best-backbone", choices=available_backbones(), default=None, help="手动指定最优骨干")
    parser.add_argument("--best-size", type=int, choices=(224, 256, 320), default=None, help="手动指定最优输入尺寸")
    parser.add_argument("--force", action="store_true", help="忽略已有结果重新训练")
    return parser


def _print_table(title: str, rows: list[dict], columns: list[tuple[str, str]]) -> None:
    print(f"\n== {title} ==")
    header = "  ".join(label.ljust(width) for _, label, width in [(c[0], c[1], c[2]) for c in columns])
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for key, _, width in columns:
            value = row
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(value, float):
                text = f"{value:.4f}"
            elif value is None:
                text = "N/A"
            else:
                text = str(value)
            cells.append(text.ljust(width))
        print("  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    settings = load_settings()
    summary = run_experiment_suite(
        settings=settings,
        dataset_dir=args.dataset,
        experiments=tuple(args.experiments),
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        best_backbone=args.best_backbone,
        best_size=args.best_size,
        force=args.force,
    )

    common_columns = [
        ("run_name", "run_name", 28),
        ("backbone", "backbone", 16),
        ("img_size", "size", 6),
        ("test.accuracy", "test_acc", 9),
        ("test.f1", "test_f1", 8),
        ("test.auc", "test_auc", 8),
        ("latency_ms_median", "latency_ms", 11),
        ("duration_sec", "dur_s", 8),
    ]
    if summary.get("E1"):
        _print_table("E1 骨干对比", summary["E1"], common_columns)
    if summary.get("E2"):
        _print_table("E2 输入尺寸对比", summary["E2"], common_columns)
    if summary.get("E3"):
        e3_columns = [
            ("run_name", "run_name", 28),
            ("augmentation", "augmentation", 10),
            ("test.accuracy", "test_acc", 9),
            ("test.f1", "test_f1", 8),
            ("test.auc", "test_auc", 8),
            ("latency_ms_median", "latency_ms", 11),
        ]
        _print_table("E3 数据增强对比", summary["E3"], e3_columns)
    print("\n最优配置:", json.dumps(summary.get("best", {}), ensure_ascii=False))
    print("汇总文件:", summary.get("summary_path"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
