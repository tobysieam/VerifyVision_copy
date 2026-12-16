"""实验编排辅助函数测试（不触发真实训练）。"""

from __future__ import annotations

import torch
import torch.nn as nn

from app.training.experiments import (
    build_run_summary,
    collect_dataset_manifest,
    e1_specs,
    e2_specs,
    e3_specs,
    measure_batch_throughput,
    measure_inference_latency,
    select_best_run,
)


def test_experiment_specs():
    e1 = e1_specs()
    assert [spec.backbone for spec in e1] == ["efficientnet_b0", "resnet18", "xception"]
    assert all(spec.img_size == 256 and spec.augmentation == "full" for spec in e1)

    e2 = e2_specs("resnet18")
    assert [spec.img_size for spec in e2] == [224, 320]
    assert all(spec.run_name == f"e2_resnet18_{spec.img_size}_full" for spec in e2)

    e3 = e3_specs("resnet18", 256, "baseline")
    assert len(e3) == 1
    assert e3[0].run_name == "e3_resnet18_256_baseline"


def test_build_run_summary_and_selection():
    base = {
        "run_name": "e1_resnet18_256_full",
        "config": {"backbone": "resnet18", "img_size": 256, "augmentation": "full", "pretrained": True},
        "parameters": {"total": 11_000_000},
        "best_epoch": 12,
        "duration_sec": 100.5,
        "best_val": {"accuracy": 0.94, "precision": 0.95, "recall": 0.93, "f1": 0.94, "auc": 0.97, "loss": 0.2},
        "test": {"accuracy": 0.93, "precision": 0.94, "recall": 0.92, "f1": 0.93, "auc": 0.96, "loss": 0.21, "confusion": {}},
        "inference": {"latency_ms_median": 120.0, "latency_ms_p95": 150.0, "throughput": {"throughput_ips": 30.0}},
        "best_checkpoint": "checkpoints/x.pt",
    }
    summary = build_run_summary(base, experiment="E1")
    assert summary["backbone_display"] == "ResNet18"
    assert summary["test"]["f1"] == 0.93
    assert summary["latency_ms_median"] == 120.0
    assert summary["throughput_ips"] == 30.0

    weaker = dict(summary)
    weaker["run_name"] = "weaker"
    weaker["test"] = dict(summary["test"], f1=0.80)
    better = dict(summary)
    better["run_name"] = "better"
    better["test"] = dict(summary["test"], f1=0.97)
    best = select_best_run([weaker, summary, better])
    assert best["run_name"] == "better"


def test_latency_and_throughput_helpers():
    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 1),
    )
    latency = measure_inference_latency(model, 32, "cpu", warmup=1, runs=3)
    assert latency["runs"] == 3
    assert latency["latency_ms_median"] > 0
    assert latency["img_size"] == 32

    throughput = measure_batch_throughput(model, 32, "cpu", batch_size=4, runs=2)
    assert throughput["batch_size"] == 4
    assert throughput["throughput_ips"] > 0


def test_collect_dataset_manifest(tmp_path):
    assert collect_dataset_manifest(tmp_path) == {}
    (tmp_path / "manifest.json").write_text('{"seed": 42}', encoding="utf-8")
    assert collect_dataset_manifest(tmp_path)["seed"] == 42
