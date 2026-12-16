#!/usr/bin/env python3
"""CPU 端到端推理性能基准：单图时延与批量吞吐。

用法：
    python3 scripts/benchmark.py --limit 40
    python3 scripts/benchmark.py --weights checkpoints/xxx_best.pt --output runs/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import load_settings  # noqa: E402
from app.data_utils.dataset import scan_split  # noqa: E402
from app.models.predictor import ModelPredictor  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VerifyVision CPU 推理性能基准")
    parser.add_argument("--dataset", default=None, help="数据集根目录，默认 data/datasets/synthetic")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int, default=40, help="单图时延测试样本数")
    parser.add_argument("--version", default=None, help="模型版本，默认读取配置中的激活版本")
    parser.add_argument("--weights", default=None, help="直接指定检查点路径（可选）")
    parser.add_argument("--output", default=None, help="结果输出 JSON 路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    dataset_dir = (
        Path(args.dataset).expanduser().resolve()
        if args.dataset
        else settings.resolve_path(settings.get("paths.dataset_dir")) / "synthetic"
    )
    samples = scan_split(dataset_dir, args.split)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]
    predictor = ModelPredictor(
        settings=settings,
        version=args.version,
        checkpoint_path=args.weights,
        device="cpu",
    )
    predictor.load()
    paths = [sample.path for sample in samples]

    # 单图端到端时延（包含读盘、预处理与模型前向）
    timings_ms: list[float] = []
    verdicts = {"real": 0, "forged": 0}
    for path in paths:
        result = predictor.predict(path)
        timings_ms.append(float(result.latency_ms))
        verdicts[result.verdict] = verdicts.get(result.verdict, 0) + 1

    # 批量吞吐（逐张预处理后一次批量前向）
    batch_started = time.perf_counter()
    batch_results = predictor.predict_batch(paths)
    batch_elapsed = time.perf_counter() - batch_started
    throughput_ips = len(paths) / batch_elapsed if batch_elapsed > 0 else 0.0

    timings_sorted = sorted(timings_ms)
    median_ms = statistics.median(timings_sorted)
    p95_index = min(len(timings_sorted) - 1, int(round(0.95 * (len(timings_sorted) - 1))))
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "version": predictor.version,
        "backbone": predictor.backbone,
        "img_size": predictor.img_size,
        "checkpoint": str(predictor.checkpoint_path),
        "dataset": str(dataset_dir),
        "split": args.split,
        "samples": len(paths),
        "single_image_latency_ms": {
            "mean": round(statistics.mean(timings_sorted), 2),
            "median": round(median_ms, 2),
            "p95": round(timings_sorted[p95_index], 2),
            "min": round(min(timings_sorted), 2),
            "max": round(max(timings_sorted), 2),
        },
        "batch": {
            "samples": len(batch_results),
            "elapsed_sec": round(batch_elapsed, 4),
            "throughput_ips": round(throughput_ips, 2),
        },
        "verdict_distribution": verdicts,
        "acceptance": {
            "single_image_within_300ms": bool(median_ms <= 300.0),
            "batch_throughput_at_least_5": bool(throughput_ips >= 5.0),
        },
        "threads": int(__import__("torch").get_num_threads()),
    }
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else settings.resolve_path("paths.runs_dir") / "benchmark.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== CPU 端到端推理基准 ==")
    print(f"模型版本: {report['version']}  骨干: {report['backbone']}  输入尺寸: {report['img_size']}")
    print(f"样本数: {report['samples']}  线程数: {report['threads']}")
    print(f"单图时延: 中位数 {report['single_image_latency_ms']['median']} ms，"
          f"P95 {report['single_image_latency_ms']['p95']} ms，"
          f"均值 {report['single_image_latency_ms']['mean']} ms")
    print(f"批量吞吐: {report['batch']['throughput_ips']} 张/秒（{report['batch']['samples']} 张耗时 {report['batch']['elapsed_sec']} s）")
    print(f"结论分布: {report['verdict_distribution']}")
    print(f"验收判定: 单图≤300ms={report['acceptance']['single_image_within_300ms']}，"
          f"吞吐≥5张/s={report['acceptance']['batch_throughput_at_least_5']}")
    print(f"结果文件: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
