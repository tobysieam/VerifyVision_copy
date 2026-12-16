"""检查点评估：在指定数据划分上计算分类指标并落盘。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.data_utils.dataset import build_dataloader, scan_split, split_summary
from app.models.registry import load_checkpoint
from app.training.metrics import DEFAULT_THRESHOLD
from app.training.trainer import evaluate_loader, resolve_device


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    dataset_dir: Path | str,
    *,
    split: str = "test",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
    threshold: float | None = None,
    save_to: Path | str | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    """加载检查点并在指定 split 上评估。"""
    target_device = resolve_device(device)
    model, payload = load_checkpoint(checkpoint_path, device=target_device)
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    config = metadata.get("config", {}) if isinstance(metadata.get("config"), dict) else {}
    backbone = str(payload.get("backbone") or metadata.get("backbone") or "")
    img_size = int(config.get("img_size", metadata.get("img_size", 256)))
    eval_threshold = float(
        threshold
        if threshold is not None
        else config.get("threshold", metadata.get("threshold", DEFAULT_THRESHOLD))
    )
    if settings is not None:
        dataset_path = settings.resolve_path(dataset_dir)
    else:
        dataset_path = Path(dataset_dir)

    samples = scan_split(dataset_path, split)
    loader = build_dataloader(
        samples,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        augmentation=False,
    )
    criterion = nn.BCEWithLogitsLoss()
    model = model.to(memory_format=torch.channels_last)
    metrics = evaluate_loader(
        model,
        loader,
        criterion,
        target_device,
        threshold=eval_threshold,
        channels_last=True,
    )
    result = {
        "checkpoint": str(Path(checkpoint_path)),
        "backbone": backbone,
        "img_size": img_size,
        "dataset_dir": str(dataset_path),
        "split": split,
        "threshold": eval_threshold,
        "dataset_summary": split_summary(samples),
        "metrics": metrics,
        "best_epoch": metadata.get("epoch"),
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    if save_to is not None:
        output_path = Path(save_to)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def collect_split_predictions(
    checkpoint_path: Path | str,
    dataset_dir: Path | str,
    *,
    split: str = "test",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
    threshold: float | None = None,
) -> dict[str, Any]:
    """收集检查点在指定划分上的逐样本标签与概率，用于绘制 ROC/PR 曲线。"""
    from app.training.trainer import collect_predictions

    target_device = resolve_device(device)
    model, payload = load_checkpoint(checkpoint_path, device=target_device)
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    config = metadata.get("config", {}) if isinstance(metadata.get("config"), dict) else {}
    img_size = int(config.get("img_size", metadata.get("img_size", 256)))
    eval_threshold = float(
        threshold if threshold is not None else config.get("threshold", DEFAULT_THRESHOLD)
    )
    samples = scan_split(dataset_dir, split)
    loader = build_dataloader(
        samples,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        augmentation=False,
    )
    model = model.to(memory_format=torch.channels_last)
    y_true, y_prob = collect_predictions(model, loader, target_device, channels_last=True)
    paths = [str(sample.path) for sample in samples]
    predictions = [
        {
            "path": paths[index],
            "label": int(y_true[index]),
            "probability": float(round(float(y_prob[index]), 6)),
            "predicted": int(1 if y_prob[index] >= eval_threshold else 0),
        }
        for index in range(len(paths))
    ]
    return {
        "split": split,
        "threshold": eval_threshold,
        "count": len(predictions),
        "predictions": predictions,
    }
