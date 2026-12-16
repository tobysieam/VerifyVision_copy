"""E1/E2/E3 对比实验编排、时延测量与结果汇总。"""

from __future__ import annotations

import json
import logging
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from app.models.registry import backbone_display_name, build_model, count_parameters, load_checkpoint
from app.training.trainer import (
    TrainingConfig,
    resolve_device,
    train_model,
)

logger = logging.getLogger(__name__)

E1_BACKBONES: tuple[str, ...] = ("efficientnet_b0", "resnet18", "xception")
E2_SIZES: tuple[int, ...] = (224, 256, 320)


def recommended_threads(backbone: str) -> int:
    """按骨干网络特点选择 CPU 训练线程数：深度可分离卷积使用全部逻辑核，ResNet 使用物理核数。"""
    cpu_count = os.cpu_count() or 4
    if backbone in ("efficientnet_b0", "xception"):
        return min(8, max(1, cpu_count))
    return max(1, cpu_count // 2)


def benchmark_threads() -> int:
    return min(4, max(1, os.cpu_count() or 4))


@dataclass(frozen=True)
class ExperimentSpec:
    """单次对比实验描述。"""

    experiment: str
    run_name: str
    backbone: str
    img_size: int
    augmentation: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "run_name": self.run_name,
            "backbone": self.backbone,
            "img_size": self.img_size,
            "augmentation": self.augmentation,
            "note": self.note,
        }


def e1_specs(backbones: tuple[str, ...] = E1_BACKBONES) -> list[ExperimentSpec]:
    return [
        ExperimentSpec(
            experiment="E1",
            run_name=f"e1_{backbone}_256_full",
            backbone=backbone,
            img_size=256,
            augmentation="full",
            note="骨干对比：输入 256、完整增强",
        )
        for backbone in backbones
    ]


def e2_specs(backbone: str, sizes: tuple[int, ...] = (224, 320)) -> list[ExperimentSpec]:
    return [
        ExperimentSpec(
            experiment="E2",
            run_name=f"e2_{backbone}_{size}_full",
            backbone=backbone,
            img_size=int(size),
            augmentation="full",
            note="输入尺寸对比：完整增强",
        )
        for size in sizes
    ]


def e3_specs(backbone: str, img_size: int, augmentation: str = "baseline") -> list[ExperimentSpec]:
    if augmentation == "full":
        tag = "full"
    else:
        tag = augmentation
    return [
        ExperimentSpec(
            experiment="E3",
            run_name=f"e3_{backbone}_{img_size}_{tag}",
            backbone=backbone,
            img_size=int(img_size),
            augmentation=augmentation,
            note="数据增强对比",
        )
    ]


def read_run_metrics(runs_root: Path | str, run_name: str) -> dict[str, Any] | None:
    """读取指定 run 的 metrics.json，不存在时返回 None。"""
    path = Path(runs_root) / run_name / "metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@torch.no_grad()
def measure_inference_latency(
    model: torch.nn.Module,
    img_size: int,
    device: str | torch.device = "cpu",
    *,
    warmup: int = 3,
    runs: int = 15,
    threads: int | None = None,
) -> dict[str, Any]:
    """测量单张图像模型前向推理时延（毫秒）。"""
    previous_threads = torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    effective_threads = int(torch.get_num_threads())
    try:
        target = torch.device(device)
        model.eval()
        try:
            model = model.to(memory_format=torch.channels_last)
            use_channels_last = True
        except Exception:
            use_channels_last = False
        sample = torch.randn(1, 3, int(img_size), int(img_size), device=target)
        if use_channels_last:
            sample = sample.to(memory_format=torch.channels_last)
        for _ in range(max(1, warmup)):
            model(sample)
        timings: list[float] = []
        for _ in range(max(1, runs)):
            start = time.perf_counter()
            model(sample)
            timings.append((time.perf_counter() - start) * 1000.0)
        timings_sorted = sorted(timings)
        median = statistics.median(timings_sorted)
        p95_index = min(len(timings_sorted) - 1, int(round(0.95 * (len(timings_sorted) - 1))))
        return {
            "latency_ms_median": round(median, 2),
            "latency_ms_mean": round(statistics.mean(timings_sorted), 2),
            "latency_ms_p95": round(timings_sorted[p95_index], 2),
            "runs": len(timings),
            "threads": effective_threads,
            "img_size": int(img_size),
        }
    finally:
        if threads:
            torch.set_num_threads(previous_threads)


@torch.no_grad()
def measure_batch_throughput(
    model: torch.nn.Module,
    img_size: int,
    device: str | torch.device = "cpu",
    *,
    batch_size: int = 32,
    runs: int = 3,
    threads: int | None = None,
) -> dict[str, Any]:
    """测量批量推理吞吐（张/秒）。"""
    previous_threads = torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    effective_threads = int(torch.get_num_threads())
    try:
        target = torch.device(device)
        model.eval()
        try:
            model = model.to(memory_format=torch.channels_last)
            use_channels_last = True
        except Exception:
            use_channels_last = False
        batch = torch.randn(int(batch_size), 3, int(img_size), int(img_size), device=target)
        if use_channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        model(batch)
        timings: list[float] = []
        for _ in range(max(1, runs)):
            start = time.perf_counter()
            model(batch)
            timings.append(time.perf_counter() - start)
        mean_seconds = statistics.mean(timings) or 1e-9
        return {
            "batch_size": int(batch_size),
            "throughput_ips": round(batch_size * len(timings) / sum(timings), 2),
            "batch_latency_ms_mean": round(mean_seconds * 1000.0, 2),
            "runs": len(timings),
            "threads": effective_threads,
        }
    finally:
        if threads:
            torch.set_num_threads(previous_threads)


def build_run_summary(result: dict[str, Any], *, experiment: str = "", precision: str = "fp32") -> dict[str, Any]:
    """从 train_model 返回值中抽取汇总字段。"""
    config = result.get("config", {})
    test = result.get("test") or {}
    val = result.get("best_val") or {}
    inference = result.get("inference") or {}
    latency_info = inference.get("latency") if isinstance(inference.get("latency"), dict) else inference
    throughput_info = inference.get("throughput") if isinstance(inference.get("throughput"), dict) else {}
    return {
        "experiment": experiment,
        "run_name": result.get("run_name"),
        "backbone": config.get("backbone"),
        "backbone_display": backbone_display_name(str(config.get("backbone", ""))),
        "img_size": config.get("img_size"),
        "augmentation": config.get("augmentation"),
        "pretrained": config.get("pretrained"),
        "precision": precision,
        "parameters": int((result.get("parameters") or {}).get("total", 0)),
        "best_epoch": result.get("best_epoch"),
        "duration_sec": result.get("duration_sec"),
        "threshold": test.get("threshold"),
        "val": {key: val.get(key) for key in ("accuracy", "precision", "recall", "f1", "auc", "loss")},
        "test": {key: test.get(key) for key in ("accuracy", "precision", "recall", "f1", "auc", "loss")},
        "test_confusion": test.get("confusion"),
        "latency_ms_median": latency_info.get("latency_ms_median"),
        "latency_ms_p95": latency_info.get("latency_ms_p95"),
        "throughput_ips": throughput_info.get("throughput_ips") or latency_info.get("throughput_ips"),
        "checkpoint": result.get("best_checkpoint") or result.get("checkpoint"),
    }


def run_spec_with_inference_metrics(
    spec: ExperimentSpec,
    *,
    settings: Any,
    dataset_dir: str,
    epochs: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: str = "cpu",
    force: bool = False,
) -> dict[str, Any]:
    """执行或复用单次实验，并补充模型端到端时延/吞吐测量。"""
    settings.ensure_directories()
    runs_root = settings.resolve_path(settings.get("paths.runs_dir"))
    existing = None if force else read_run_metrics(runs_root, spec.run_name)
    if existing is not None:
        if existing.get("inference"):
            logger.info("复用已有实验结果: %s", spec.run_name)
            return existing
        checkpoint_path = existing.get("checkpoint") or existing.get("best_checkpoint")
        if checkpoint_path and Path(str(checkpoint_path)).exists():
            logger.info("复用已有权重并补充时延测量: %s", spec.run_name)
            model, _ = load_checkpoint(checkpoint_path, device=device)
            latency = measure_inference_latency(
                model, spec.img_size, device=device, threads=benchmark_threads()
            )
            throughput = measure_batch_throughput(
                model, spec.img_size, device=device, threads=benchmark_threads()
            )
            existing["inference"] = {"latency": latency, "throughput": throughput}
            existing["experiment"] = spec.experiment
            existing.setdefault("run_name", spec.run_name)
            metrics_path = runs_root / spec.run_name / "metrics.json"
            metrics_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
            return existing

    config = TrainingConfig.from_settings(
        settings,
        backbone=spec.backbone,
        dataset_dir=dataset_dir,
        img_size=spec.img_size,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=float(settings.get("training.learning_rate", 1e-4)),
        weight_decay=float(settings.get("training.weight_decay", 1e-4)),
        num_workers=num_workers,
        seed=seed,
        augmentation=spec.augmentation,
        pretrained=True,
        device=device,
        run_name=spec.run_name,
        num_threads=recommended_threads(spec.backbone),
    )
    result = train_model(config, settings=settings)
    checkpoint_path = result["best_checkpoint"]
    model, _ = load_checkpoint(checkpoint_path, device=device)
    latency = measure_inference_latency(
        model, spec.img_size, device=device, threads=benchmark_threads()
    )
    throughput = measure_batch_throughput(
        model, spec.img_size, device=device, threads=benchmark_threads()
    )
    result["inference"] = {"latency": latency, "throughput": throughput}
    result["experiment"] = spec.experiment

    metrics_path = runs_root / spec.run_name / "metrics.json"
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics_payload["inference"] = result["inference"]
    metrics_payload["experiment"] = spec.experiment
    metrics_payload["experiment_spec"] = spec.to_dict()
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics_payload


def select_best_run(
    summaries: list[dict[str, Any]],
    *,
    key_metric: str = "f1",
) -> dict[str, Any]:
    """按测试集 F1、准确率、时延依次排序，选出最优配置。"""
    def sort_key(item: dict[str, Any]) -> tuple[float, float, float]:
        test = item.get("test") or {}
        f1 = float(test.get(key_metric) or 0.0)
        acc = float(test.get("accuracy") or 0.0)
        latency = float(item.get("latency_ms_median") or 1e9)
        return (-f1, -acc, latency)

    return sorted(summaries, key=sort_key)[0]


def collect_dataset_manifest(dataset_dir: Path | str) -> dict[str, Any]:
    path = Path(dataset_dir) / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def environment_info() -> dict[str, Any]:
    return {
        "python": ".".join(str(part) for part in __import__("sys").version_info[:3]),
        "torch": torch.__version__,
        "threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_experiment_suite(
    *,
    settings: Any,
    dataset_dir: str | None = None,
    experiments: tuple[str, ...] = ("E1", "E2", "E3"),
    epochs: int | None = None,
    batch_size: int | None = None,
    num_workers: int = 2,
    seed: int = 42,
    device: str = "cpu",
    best_backbone: str | None = None,
    best_size: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """按 E1 → E2 → E3 顺序运行对比实验并写出汇总 JSON。"""
    settings.ensure_directories()
    runs_root = settings.resolve_path(settings.get("paths.runs_dir"))
    dataset = dataset_dir or str(settings.resolve_path(settings.get("paths.dataset_dir")) / "synthetic")
    epochs = int(epochs or settings.get("training.epochs", 20))
    batch_size = int(batch_size or settings.get("training.batch_size", 32))
    chosen_experiments = {item.upper() for item in experiments}

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset),
        "dataset_manifest": collect_dataset_manifest(dataset),
        "environment": environment_info(),
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": float(settings.get("training.learning_rate", 1e-4)),
            "seed": seed,
            "num_workers": num_workers,
        },
        "E1": [],
        "E2": [],
        "E3": [],
        "best": {},
    }

    def execute(spec: ExperimentSpec) -> dict[str, Any]:
        metrics = run_spec_with_inference_metrics(
            spec,
            settings=settings,
            dataset_dir=dataset,
            epochs=epochs,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            device=device,
            force=force,
        )
        result = dict(metrics)
        result.setdefault("run_name", spec.run_name)
        result["config"] = result.get("config") or {
            "backbone": spec.backbone,
            "img_size": spec.img_size,
            "augmentation": spec.augmentation,
            "pretrained": True,
        }
        result.setdefault("parameters", metrics.get("parameters") or {})
        result["experiment"] = spec.experiment
        entry = build_run_summary(result, experiment=spec.experiment)
        entry["spec"] = spec.to_dict()
        logger.info(
            "实验完成 %s %s test_acc=%s test_f1=%s latency=%sms",
            spec.experiment, spec.run_name,
            (entry.get("test") or {}).get("accuracy"),
            (entry.get("test") or {}).get("f1"),
            entry.get("latency_ms_median"),
        )
        return entry

    # ---------- E1 骨干对比 ----------
    e1_results: list[dict[str, Any]] = []
    if "E1" in chosen_experiments:
        for spec in e1_specs():
            e1_results.append(execute(spec))
        summary["E1"] = e1_results
        if e1_results:
            best = select_best_run(e1_results)
            summary["best"]["backbone"] = best["backbone"]
            summary["best"]["e1_run"] = best["run_name"]
            summary["best"]["img_size"] = 256
            summary["best"]["e1_accuracy"] = best["test"]["accuracy"]
            summary["best"]["e1_f1"] = best["test"]["f1"]
    else:
        # 未重新运行 E1 时，从已有 runs 目录收集结果用于选择最优骨干
        for spec in e1_specs():
            metrics = read_run_metrics(runs_root, spec.run_name)
            if metrics:
                metrics.setdefault("run_name", spec.run_name)
                metrics["experiment"] = "E1"
                e1_results.append(build_run_summary(metrics, experiment="E1"))
        summary["E1"] = e1_results

    if best_backbone is None:
        if summary["best"].get("backbone"):
            best_backbone = summary["best"]["backbone"]
        elif e1_results:
            best_backbone = select_best_run(e1_results)["backbone"]
            summary["best"]["backbone"] = best_backbone
        else:
            best_backbone = str(settings.get("models.default_backbone", "efficientnet_b0"))
    summary["best"]["backbone"] = best_backbone
    summary["best"]["backbone_display"] = backbone_display_name(best_backbone)

    # ---------- E2 输入尺寸对比 ----------
    e2_results: list[dict[str, Any]] = []
    baseline_size_summary: dict[str, Any] | None = None
    if best_backbone:
        baseline_name = f"e1_{best_backbone}_256_full"
        base_metrics = read_run_metrics(runs_root, baseline_name)
        if base_metrics:
            base_metrics.setdefault("run_name", baseline_name)
            base_metrics["experiment"] = "E2"
            baseline_size_summary = build_run_summary(base_metrics, experiment="E2")
            summary["best"].setdefault("e1_f1", baseline_size_summary["test"]["f1"])
    if "E2" in chosen_experiments:
        if baseline_size_summary is None:
            base_spec = ExperimentSpec("E2", f"e1_{best_backbone}_256_full", best_backbone, 256, "full")
            baseline_size_summary = execute(base_spec)
        e2_results.append(baseline_size_summary)
        for spec in e2_specs(best_backbone):
            e2_results.append(execute(spec))
        summary["E2"] = e2_results
        best_e2 = select_best_run(e2_results)
        summary["best"]["img_size"] = int(best_e2["img_size"])
        summary["best"]["e2_run"] = best_e2["run_name"]
        summary["best"]["e2_accuracy"] = best_e2["test"]["accuracy"]
        summary["best"]["e2_f1"] = best_e2["test"]["f1"]
    else:
        if baseline_size_summary is not None:
            e2_results.append(baseline_size_summary)
        for spec in e2_specs(best_backbone):
            metrics = read_run_metrics(runs_root, spec.run_name)
            if metrics:
                metrics.setdefault("run_name", spec.run_name)
                metrics["experiment"] = "E2"
                e2_results.append(build_run_summary(metrics, experiment="E2"))
        summary["E2"] = e2_results
        if e2_results:
            best_e2 = select_best_run(e2_results)
            summary["best"]["img_size"] = int(best_e2["img_size"])
            summary["best"]["e2_run"] = best_e2["run_name"]

    if best_size is None:
        best_size = int(summary["best"].get("img_size") or 256)
    elif summary["best"].get("img_size") not in (None, 224, 256, 320):
        summary["best"]["img_size"] = 256
    summary["best"]["img_size"] = best_size

    # ---------- E3 数据增强对比 ----------
    e3_results: list[dict[str, Any]] = []
    full_run_name = f"e2_{best_backbone}_{best_size}_full" if best_size != 256 else f"e1_{best_backbone}_256_full"
    full_metrics = read_run_metrics(runs_root, full_run_name)
    if full_metrics is None:
        for candidate in (f"e1_{best_backbone}_256_full", f"e1_{best_backbone}_256_baseline"):
            full_metrics = read_run_metrics(runs_root, candidate)
            if full_metrics:
                full_run_name = candidate
                break
    if full_metrics:
        full_metrics.setdefault("run_name", full_run_name)
        full_metrics["experiment"] = "E3"
        full_entry = build_run_summary(full_metrics, experiment="E3")
        full_entry["augmentation_label"] = "full（随机裁剪+水平翻转+JPEG 重压缩）"
        e3_results.append(full_entry)
    if "E3" in chosen_experiments:
        if not e3_results:
            full_spec = ExperimentSpec("E3", full_run_name, best_backbone, best_size, "full")
            e3_results.append(execute(full_spec))
        for spec in e3_specs(best_backbone, best_size, augmentation="baseline"):
            entry = execute(spec)
            entry["augmentation_label"] = "baseline（仅水平翻转）"
            e3_results.append(entry)
        summary["E3"] = e3_results
    else:
        for spec in e3_specs(best_backbone, best_size, augmentation="baseline"):
            metrics = read_run_metrics(runs_root, spec.run_name)
            if metrics:
                metrics.setdefault("run_name", spec.run_name)
                metrics["experiment"] = "E3"
                entry = build_run_summary(metrics, experiment="E3")
                entry["augmentation_label"] = "baseline（仅水平翻转）"
                e3_results.append(entry)
        summary["E3"] = e3_results

    summary["finished_at"] = environment_info()["generated_at"]
    summary_path = runs_root / "experiments_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary
