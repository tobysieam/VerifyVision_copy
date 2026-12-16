"""模型训练主流程：Adam 优化器、BCE 损失、验证集最优权重保存与早停。"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.data_utils.dataset import AugmentationConfig, build_dataloaders
from app.db.connection import Database
from app.models.registry import build_model, count_parameters, load_checkpoint, save_checkpoint
from app.training.metrics import binary_classification_metrics, DEFAULT_THRESHOLD

logger = logging.getLogger(__name__)

AUGMENTATION_MODES: tuple[str, ...] = ("full", "baseline", "none")


def resolve_augmentation_mode(mode: str | bool | None) -> AugmentationConfig:
    """把增强模式名称解析为增强配置对象。"""
    if isinstance(mode, bool):
        return AugmentationConfig.full() if mode else AugmentationConfig.baseline()
    key = str(mode or "full").lower()
    if key == "full":
        return AugmentationConfig.full()
    if key == "baseline":
        return AugmentationConfig.baseline()
    if key == "none":
        return AugmentationConfig.none()
    raise ValueError(f"不支持的增强模式: {mode}")


@dataclass
class TrainingConfig:
    """训练配置。"""

    backbone: str = "efficientnet_b0"
    dataset_dir: str = "data/datasets/synthetic"
    img_size: int = 256
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    augmentation: str = "full"
    pretrained: bool = True
    device: str = "auto"
    threshold: float = DEFAULT_THRESHOLD
    early_stop_patience: int = 5
    scheduler_patience: int = 3
    scheduler_factor: float = 0.5
    grad_clip: float = 5.0
    checkpoint_dir: str = "checkpoints"
    runs_dir: str = "runs"
    run_name: str = ""
    evaluate_test: bool = True
    channels_last: bool = True
    num_threads: int = 0

    @classmethod
    def from_settings(cls, settings: Any, **overrides: Any) -> "TrainingConfig":
        """从全局配置的 training 段构造默认训练配置。"""
        raw = {
            "backbone": str(settings.get("models.default_backbone", "efficientnet_b0")),
            "dataset_dir": str(settings.resolve_path(settings.get("paths.dataset_dir")) / "synthetic"),
            "img_size": int(settings.get("training.input_size", 256)),
            "epochs": int(settings.get("training.epochs", 20)),
            "batch_size": int(settings.get("training.batch_size", 32)),
            "learning_rate": float(settings.get("training.learning_rate", 1e-4)),
            "weight_decay": float(settings.get("training.weight_decay", 1e-4)),
            "num_workers": int(settings.get("training.num_workers", 4)),
            "seed": int(settings.get("training.seed", 42)),
            "augmentation": "full",
            "pretrained": True,
            "device": "auto",
            "threshold": float(settings.get("detection.decision_boundary", 0.5)),
            "early_stop_patience": int(settings.get("training.early_stop_patience", 5)),
            "scheduler_patience": int(settings.get("training.scheduler_patience", 3)),
            "scheduler_factor": float(settings.get("training.scheduler_factor", 0.5)),
            "checkpoint_dir": str(settings.get("paths.checkpoints_dir")),
            "runs_dir": str(settings.get("paths.runs_dir")),
        }
        for key, value in overrides.items():
            if value is not None:
                raw[key] = value
        return cls(**raw)

    def default_run_name(self) -> str:
        if self.run_name:
            return self.run_name
        pretrain_tag = "pretrained" if self.pretrained else "scratch"
        return f"{self.backbone}_sz{self.img_size}_{self.augmentation}_{pretrain_tag}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def set_seed(seed: int) -> None:
    """固定随机种子，保证训练可复现。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(prefer: str = "auto") -> torch.device:
    """解析训练/推理设备。"""
    value = (prefer or "auto").lower()
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA 设备但当前环境不可用")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    grad_clip: float = 5.0,
    channels_last: bool = False,
) -> dict[str, Any]:
    """训练一个 epoch，返回平均损失与准确率。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        labels = labels.to(device).float()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        with torch.no_grad():
            predictions = (torch.sigmoid(logits) >= float(threshold)).float()
            correct += int((predictions == labels).sum().item())
        total += batch_size
    return {
        "loss": round(total_loss / max(1, total), 4),
        "accuracy": round(correct / max(1, total), 4),
        "samples": int(total),
    }


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    channels_last: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """在给定数据集上收集真实标签与伪造概率。"""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        logits = model(images)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())
    if not all_labels:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    y_true = np.concatenate(all_labels).reshape(-1).astype(np.int64)
    y_prob = np.concatenate(all_probs).reshape(-1).astype(np.float64)
    return y_true, y_prob


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    channels_last: bool = False,
) -> dict[str, Any]:
    """在验证集或测试集上计算损失与完整分类指标。"""
    model.eval()
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            if channels_last:
                images = images.to(memory_format=torch.channels_last)
            labels = labels.to(device).float()
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            total += images.size(0)
    y_true, y_prob = collect_predictions(model, loader, device, channels_last=channels_last)
    metrics = binary_classification_metrics(y_true, y_prob, threshold=threshold)
    metrics["loss"] = round(total_loss / max(1, total), 4)
    return metrics


def train_model(
    config: TrainingConfig,
    *,
    settings: Any | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """执行完整训练流程并返回汇总结果。"""
    if settings is None:
        from app.config import get_settings

        settings = get_settings()
    settings.ensure_directories()
    if int(config.num_threads or 0) > 0:
        torch.set_num_threads(int(config.num_threads))
    set_seed(config.seed)
    device = resolve_device(config.device)
    run_name = config.default_run_name()
    dataset_dir = settings.resolve_path(config.dataset_dir)
    checkpoint_dir = settings.resolve_path(config.checkpoint_dir)
    runs_dir = settings.resolve_path(config.runs_dir) / run_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{run_name}_best.pt"

    augmentation_config = resolve_augmentation_mode(config.augmentation)
    bundle = build_dataloaders(
        dataset_dir,
        img_size=config.img_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        augmentation=augmentation_config,
        include_test=config.evaluate_test,
    )
    loaders = bundle["loaders"]
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("数据集必须包含 train 与 val 划分")
    summary = bundle["summary"]

    model = build_model(config.backbone, pretrained=config.pretrained)
    model.to(device)
    if config.channels_last:
        model = model.to(memory_format=torch.channels_last)
    parameters = count_parameters(model)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config.scheduler_factor),
        patience=int(config.scheduler_patience),
    )

    started_at = time.perf_counter()
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"val_loss": float("inf"), "epoch": 0, "metrics": None}
    stale_epochs = 0
    logger.info(
        "开始训练 run=%s backbone=%s size=%s device=%s train=%s val=%s",
        run_name, config.backbone, config.img_size, device,
        summary["train"]["total"], summary["val"]["total"],
    )
    for epoch in range(1, int(config.epochs) + 1):
        epoch_start = time.perf_counter()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
            threshold=config.threshold,
            grad_clip=config.grad_clip,
            channels_last=config.channels_last,
        )
        val_metrics = evaluate_loader(
            model,
            loaders["val"],
            criterion,
            device,
            threshold=config.threshold,
            channels_last=config.channels_last,
        )
        scheduler.step(val_metrics["loss"])
        duration = round(time.perf_counter() - epoch_start, 3)
        entry = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train": train_metrics,
            "val": val_metrics,
            "duration_sec": duration,
        }
        history.append(entry)
        logger.info(
            "epoch %02d/%02d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f lr=%.2e time=%.1fs",
            epoch, config.epochs, train_metrics["loss"], train_metrics["accuracy"],
            val_metrics["loss"], val_metrics["accuracy"], val_metrics["f1"],
            learning_rate, duration,
        )
        if progress is not None:
            progress(entry)

        if val_metrics["loss"] < best["val_loss"] - 1e-6:
            best = {"val_loss": float(val_metrics["loss"]), "epoch": epoch, "metrics": val_metrics}
            metadata = {
                "run_name": run_name,
                "config": config.to_dict(),
                "img_size": config.img_size,
                "backbone": config.backbone,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "threshold": config.threshold,
                "class_mapping": {"real": 0, "forged": 1},
            }
            save_checkpoint(checkpoint_path, model, metadata=metadata)
            _write_json(runs_dir / "best_val_metrics.json", val_metrics)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(config.early_stop_patience):
                logger.info("验证集损失连续 %s 个 epoch 未改善，提前停止", stale_epochs)
                break

    total_duration = round(time.perf_counter() - started_at, 3)
    _write_json(runs_dir / "history.json", history)

    test_metrics: dict[str, Any] | None = None
    best_val_metrics = best["metrics"]
    if config.evaluate_test and "test" in loaders and checkpoint_path.exists():
        best_model, _ = load_checkpoint(checkpoint_path, device=device)
        if config.channels_last:
            best_model = best_model.to(memory_format=torch.channels_last)
        test_metrics = evaluate_loader(
            best_model,
            loaders["test"],
            criterion,
            device,
            threshold=config.threshold,
            channels_last=config.channels_last,
        )
        _write_json(runs_dir / "test_metrics.json", test_metrics)

    metrics_payload = {
        "run_name": run_name,
        "config": config.to_dict(),
        "dataset_dir": str(dataset_dir),
        "dataset_summary": summary,
        "device": str(device),
        "parameters": parameters,
        "augmentation": augmentation_config.describe(),
        "best_epoch": int(best["epoch"]),
        "best_val": best_val_metrics,
        "test": test_metrics,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "duration_sec": total_duration,
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_json(runs_dir / "metrics.json", metrics_payload)

    result = dict(metrics_payload)
    result["runs_dir"] = str(runs_dir)
    result["best_checkpoint"] = str(checkpoint_path)
    return result


def record_training_audit(
    db: Database,
    operator: str,
    run_name: str,
    best_val: dict[str, Any] | None,
    test_metrics: dict[str, Any] | None,
) -> int:
    """将训练完成事件写入审计表，供命令行脚本调用。"""
    from app.audit.logger import AuditLogger

    target = f"run:{run_name}"
    if best_val:
        target += f",val_acc:{best_val.get('accuracy')},val_f1:{best_val.get('f1')}"
    if test_metrics:
        target += f",test_acc:{test_metrics.get('accuracy')},test_f1:{test_metrics.get('f1')}"
    return AuditLogger(db).record(operator, "model.train", target)
