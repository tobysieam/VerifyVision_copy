#!/usr/bin/env python3
"""公开数据集说明与本地整理辅助脚本。

系统支持两类数据来源：
1. 自建合成数据集（scripts/generate_dataset.py 生成 copy/splice/noise/color 四类伪造）；
2. 公开数据集子集（CASIA v1/v2、coverage、IMD2020），需按数据集许可自行下载后，
   使用本脚本的 organize 子命令整理为 ``<split>/<real|forged>`` 目录结构。

用法：
    python3 scripts/download_dataset.py list
    python3 scripts/download_dataset.py info --name coverage
    python3 scripts/download_dataset.py organize --real-dir data/raw/real --fake-dir data/raw/fake \
        --output data/datasets/public_subset --max-per-class 400
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PUBLIC_DATASETS: dict[str, dict[str, Any]] = {
    "casia_v1": {
        "name": "CASIA v1",
        "task": "拼接/复制—移动篡改检测",
        "citation": "Dong J, Wang W, Tan T. CASIA Image Tampering Detection Database, 2013.",
        "source": "中国科学院自动化研究所 CASIA 数据集页面（需按许可申请或从公开镜像获取）",
        "mirror_note": "公开标注镜像：https://github.com/namtpham/casia2groundtruth",
        "layout_hint": "真实图与篡改图分目录存放，篡改图常为 Tp 前缀",
    },
    "casia_v2": {
        "name": "CASIA v2",
        "task": "拼接/复制—移动篡改检测（含后处理）",
        "citation": "Dong J, Wang W, Tan T. CASIA Image Tampering Detection Database, 2013.",
        "source": "中国科学院自动化研究所 CASIA 数据集页面（需按许可申请或从公开镜像获取）",
        "mirror_note": "公开标注镜像：https://github.com/namtpham/casia2groundtruth",
        "layout_hint": "Au 为真实图，Tp 为篡改图，需按文件名前缀拆分",
    },
    "coverage": {
        "name": "Coverage",
        "task": "复制—移动伪造检测",
        "citation": "Wen B, Zhu Y, Subramanian R, et al. COVERAGE: A Novel Database for Copy-Move Forgery Detection. ICIP, 2016.",
        "source": "https://github.com/wenbihan/coverage",
        "mirror_note": "仓库内提供图像与掩膜，按目录拆分 real/forged",
        "layout_hint": "复制—移动样本按对存放，真实图为原图",
    },
    "imd2020": {
        "name": "IMD2020",
        "task": "真实场景图像篡改检测",
        "citation": "Novozamsky A, Sedmidubsky J, et al. IMD2020: A Large-Scale Annotated Dataset Tailored for Detecting Manipulated Images. WACV Workshops, 2020.",
        "source": "IMD2020 数据集作者页面（按论文给出的下载方式获取）",
        "mirror_note": "也可参考 IMDL-BenCo 仓库的数据集准备说明：https://github.com/scu-zjz/IMDLBenCo",
        "layout_hint": "包含原图与多类篡改图，需按文件名或标注文件拆分",
    },
}


def _collect_images(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        raise SystemExit(f"目录不存在: {directory}")
    files = [
        item for item in sorted(directory.rglob("*"))
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise SystemExit(f"目录中没有图片: {directory}")
    return files


def _split_indices(total: int, val_split: float, test_split: float) -> dict[str, range]:
    val_count = int(round(total * val_split))
    test_count = int(round(total * test_split))
    train_count = total - val_count - test_count
    if train_count <= 0:
        raise SystemExit("划分比例过大，训练集为空")
    return {
        "train": range(0, train_count),
        "val": range(train_count, train_count + val_count),
        "test": range(train_count + val_count, total),
    }


def organize_dataset(
    real_dir: Path,
    fake_dir: Path,
    output_dir: Path,
    *,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    max_per_class: int | None = None,
) -> dict[str, Any]:
    """把已下载的真实/伪造图片整理为 train/val/test 三划分结构。"""
    rng = random.Random(int(seed))
    real_files = _collect_images(real_dir)
    fake_files = _collect_images(fake_dir)
    rng.shuffle(real_files)
    rng.shuffle(fake_files)
    if max_per_class is not None:
        real_files = real_files[: int(max_per_class)]
        fake_files = fake_files[: int(max_per_class)]

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"splits": {}, "total": 0, "source": "public-subset"}
    for label, files in (("real", real_files), ("forged", fake_files)):
        ranges = _split_indices(len(files), val_split, test_split)
        for split, index_range in ranges.items():
            target_dir = output_dir / split / label
            target_dir.mkdir(parents=True, exist_ok=True)
            for offset, index in enumerate(index_range):
                source_file = files[index]
                target_file = target_dir / f"{label}_{offset:05d}{source_file.suffix.lower()}"
                shutil.copy2(source_file, target_file)
    for split in ("train", "val", "test"):
        real_count = len(list((output_dir / split / "real").glob("*"))) if (output_dir / split / "real").exists() else 0
        fake_count = len(list((output_dir / split / "forged").glob("*"))) if (output_dir / split / "forged").exists() else 0
        summary["splits"][split] = {"real": real_count, "forged": fake_count, "total": real_count + fake_count}
        summary["total"] += real_count + fake_count
    summary["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    (output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="公开图像伪造数据集说明与本地整理")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="列出支持的公开数据集")

    info_parser = subparsers.add_parser("info", help="查看某个数据集的获取说明")
    info_parser.add_argument("--name", choices=sorted(PUBLIC_DATASETS), required=True)

    organize_parser = subparsers.add_parser("organize", help="整理为 train/val/test 目录结构")
    organize_parser.add_argument("--real-dir", required=True, help="真实图片目录")
    organize_parser.add_argument("--fake-dir", required=True, help="伪造图片目录")
    organize_parser.add_argument("--output", default="data/datasets/public_subset", help="输出目录")
    organize_parser.add_argument("--val-split", type=float, default=0.15)
    organize_parser.add_argument("--test-split", type=float, default=0.15)
    organize_parser.add_argument("--seed", type=int, default=42)
    organize_parser.add_argument("--max-per-class", type=int, default=None, help="每类最多使用图片数")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        print("支持的公开数据集：")
        for key, item in PUBLIC_DATASETS.items():
            print(f"  - {key:<10} {item['name']:<8} {item['task']}")
        return 0
    if args.command == "info":
        item = PUBLIC_DATASETS[args.name]
        print(f"数据集: {item['name']}")
        print(f"任务: {item['task']}")
        print(f"出处: {item['citation']}")
        print(f"来源: {item['source']}")
        print(f"备注: {item['mirror_note']}")
        print(f"目录提示: {item['layout_hint']}")
        print("\n下载后使用 organize 子命令整理：")
        print(
            "  python3 scripts/download_dataset.py organize --real-dir <真实图目录> "
            "--fake-dir <伪造图目录> --output data/datasets/public_subset"
        )
        return 0
    if args.command == "organize":
        real_dir = Path(args.real_dir)
        fake_dir = Path(args.fake_dir)
        output_dir = Path(args.output)
        if not output_dir.is_absolute():
            output_dir = ROOT_DIR / output_dir
        summary = organize_dataset(
            real_dir,
            fake_dir,
            output_dir,
            val_split=args.val_split,
            test_split=args.test_split,
            seed=args.seed,
            max_per_class=args.max_per_class,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
