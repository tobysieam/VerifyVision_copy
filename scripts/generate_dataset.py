#!/usr/bin/env python3
"""生成自建合成伪造图像数据集（copy/splice/noise/color）。

用法示例：
    python3 scripts/generate_dataset.py --per-class 300 --size 384 --seed 42
    python3 scripts/generate_dataset.py --output data/datasets/synthetic --per-class 100 --methods copy noise
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data_utils.synthetic import FORGERY_METHODS, generate_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成合成图像伪造检测数据集")
    parser.add_argument(
        "--output",
        default="data/datasets/synthetic",
        help="输出目录（默认 data/datasets/synthetic）",
    )
    parser.add_argument("--per-class", type=int, default=300, help="每个划分中每类（真实/伪造）的样本数")
    parser.add_argument("--train-per-class", type=int, default=None, help="训练集每类样本数（覆盖 --per-class 划分）")
    parser.add_argument("--val-per-class", type=int, default=None, help="验证集每类样本数")
    parser.add_argument("--test-per-class", type=int, default=None, help="测试集每类样本数")
    parser.add_argument("--size", type=int, default=384, help="底图边长（像素）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--val-split", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--test-split", type=float, default=0.15, help="测试集比例")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=FORGERY_METHODS,
        default=list(FORGERY_METHODS),
        help="伪造方法列表，默认全部启用",
    )
    parser.add_argument("--quality-min", type=int, default=88, help="JPEG 最低质量")
    parser.add_argument("--quality-max", type=int, default=95, help="JPEG 最高质量")
    parser.add_argument("--clear", action="store_true", help="生成前清空输出目录中的旧图片")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    last_reported = {"step": -1}

    def progress(done: int, total: int, split: str) -> None:
        step = (done * 10) // max(1, total)
        if step != last_reported["step"]:
            last_reported["step"] = step
            print(f"[{split}] {done}/{total} 张已生成 ({step * 10}%)")

    summary = generate_dataset(
        output_dir,
        per_class=args.per_class,
        size=args.size,
        seed=args.seed,
        val_split=args.val_split,
        test_split=args.test_split,
        methods=args.methods,
        jpeg_quality_range=(args.quality_min, args.quality_max),
        clear=args.clear,
        progress=progress,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        test_per_class=args.test_per_class,
    )
    print("\n生成完成：")
    print(f"  输出目录: {output_dir}")
    print(f"  底图尺寸: {summary['size']}x{summary['size']}")
    print(f"  伪造方法: {', '.join(summary['methods'])}")
    for split, counts in summary["splits"].items():
        print(f"  {split:<5}: real={counts['real']} forged={counts['forged']} total={counts['total']}")
    print(f"  图片总数: {summary['total_images']}")
    print(f"  清单文件: {summary['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
