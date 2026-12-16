"""训练与评估命令行入口。

用法：
    python -m app.training.runner train --backbone efficientnet_b0 --dataset data/datasets/synthetic
    python -m app.training.runner evaluate --checkpoint checkpoints/efficientnet_b0_best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import load_settings  # noqa: E402
from app.models.registry import available_backbones  # noqa: E402
from app.training.evaluator import evaluate_checkpoint  # noqa: E402
from app.training.trainer import TrainingConfig, train_model  # noqa: E402

LOGGER = logging.getLogger("verifyvision.training")


def _add_common_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default=None, help="训练/推理设备：auto/cpu/cuda")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader 工作进程数")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VerifyVision 模型训练与评估命令行")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="训练单个模型")
    train_parser.add_argument("--backbone", choices=available_backbones(), default=None)
    train_parser.add_argument("--dataset", default=None, help="数据集根目录")
    train_parser.add_argument("--img-size", type=int, default=None, help="输入尺寸")
    train_parser.add_argument("--epochs", type=int, default=None, help="训练轮次")
    train_parser.add_argument("--lr", type=float, default=None, help="Adam 学习率")
    train_parser.add_argument("--weight-decay", type=float, default=None)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument(
        "--augmentation",
        choices=("full", "baseline", "none"),
        default=None,
        help="增强模式：full 全部增强；baseline 仅水平翻转；none 无增强",
    )
    train_parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    train_parser.add_argument("--run-name", default=None, help="实验名称，默认按配置自动生成")
    train_parser.add_argument("--checkpoint-dir", default=None, help="权重保存目录")
    train_parser.add_argument("--runs-dir", default=None, help="实验记录目录")
    train_parser.add_argument("--early-stop-patience", type=int, default=None)
    train_parser.add_argument("--scheduler-patience", type=int, default=None)
    train_parser.add_argument("--num-threads", type=int, default=None, help="PyTorch CPU 线程数（0 表示沿用默认）")
    train_parser.add_argument("--no-test", action="store_true", help="训练结束后不评估 test 划分")
    _add_common_runtime_args(train_parser)

    eval_parser = subparsers.add_parser("evaluate", help="评估模型检查点")
    eval_parser.add_argument("--checkpoint", required=True, help="检查点路径")
    eval_parser.add_argument("--dataset", default=None, help="数据集根目录")
    eval_parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    eval_parser.add_argument("--threshold", type=float, default=None, help="判定阈值，默认取检查点配置")
    eval_parser.add_argument("--output", default=None, help="评估结果 JSON 输出路径")
    _add_common_runtime_args(eval_parser)
    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    settings = load_settings()
    overrides: dict[str, Any] = {
        "backbone": args.backbone,
        "dataset_dir": args.dataset,
        "img_size": args.img_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "augmentation": args.augmentation,
        "pretrained": False if args.no_pretrained else None,
        "device": args.device,
        "run_name": args.run_name,
        "checkpoint_dir": args.checkpoint_dir,
        "runs_dir": args.runs_dir,
        "early_stop_patience": args.early_stop_patience,
        "scheduler_patience": args.scheduler_patience,
        "num_threads": args.num_threads,
        "evaluate_test": False if args.no_test else None,
    }
    config = TrainingConfig.from_settings(settings, **overrides)
    result = train_model(config, settings=settings)
    summary = {
        "run_name": result["run_name"],
        "checkpoint": result["best_checkpoint"],
        "runs_dir": result["runs_dir"],
        "best_epoch": result["best_epoch"],
        "best_val": result["best_val"],
        "test": result["test"],
        "duration_sec": result["duration_sec"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    settings = load_settings()
    dataset = args.dataset
    if not dataset:
        dataset = str(settings.resolve_path(settings.get("paths.dataset_dir")) / "synthetic")
    output_path = args.output
    if output_path is None:
        checkpoint_stem = Path(args.checkpoint).stem
        output_path = settings.resolve_path("paths.runs_dir") / "eval" / f"{checkpoint_stem}_{args.split}.json"
    result = evaluate_checkpoint(
        args.checkpoint,
        dataset,
        split=args.split,
        batch_size=int(args.batch_size or settings.get("training.batch_size", 32)),
        num_workers=int(args.num_workers if args.num_workers is not None else settings.get("training.num_workers", 4)),
        device=args.device or "auto",
        threshold=args.threshold,
        save_to=output_path,
        settings=settings,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
