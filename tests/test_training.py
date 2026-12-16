"""训练与评估端到端测试（使用极小合成数据集与随机初始化模型）。"""

from __future__ import annotations

import json

import pytest

from app.data_utils.synthetic import generate_dataset
from app.training.evaluator import collect_split_predictions, evaluate_checkpoint
from app.training.trainer import TrainingConfig, resolve_augmentation_mode, train_model


@pytest.fixture()
def tiny_dataset(tmp_path):
    output = tmp_path / "tiny_train_ds"
    generate_dataset(output, per_class=4, size=40, seed=7, val_split=0.25, test_split=0.25)
    return output


def test_resolve_augmentation_mode():
    full = resolve_augmentation_mode("full")
    assert full.use_random_crop and full.use_jpeg_recompress
    baseline = resolve_augmentation_mode("baseline")
    assert not baseline.use_random_crop and not baseline.use_jpeg_recompress and baseline.use_hflip
    none = resolve_augmentation_mode("none")
    assert not none.use_hflip
    with pytest.raises(ValueError):
        resolve_augmentation_mode("bad-mode")


def test_training_config_from_settings(settings):
    config = TrainingConfig.from_settings(settings, epochs=1, backbone="resnet18", run_name="unit")
    assert config.epochs == 1
    assert config.backbone == "resnet18"
    assert config.run_name == "unit"
    assert config.learning_rate == pytest.approx(1e-4)
    assert config.batch_size == 32
    assert config.default_run_name() == "unit"
    payload = config.to_dict()
    assert payload["backbone"] == "resnet18"
    assert payload["learning_rate"] == pytest.approx(1e-4)


def test_train_and_evaluate_tiny_model(tiny_dataset, settings, tmp_path):
    checkpoint_dir = tmp_path / "ckpt"
    runs_dir = tmp_path / "runs"
    config = TrainingConfig(
        backbone="resnet18",
        dataset_dir=str(tiny_dataset),
        img_size=32,
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        num_workers=0,
        seed=13,
        augmentation="full",
        pretrained=False,
        device="cpu",
        checkpoint_dir=str(checkpoint_dir),
        runs_dir=str(runs_dir),
        run_name="unit_resnet18",
        early_stop_patience=2,
        scheduler_patience=1,
    )
    result = train_model(config, settings=settings)

    assert result["best_epoch"] == 1
    assert len(result["history"]) == 1
    checkpoint_path = checkpoint_dir / "unit_resnet18_best.pt"
    assert checkpoint_path.exists()
    assert result["best_checkpoint"] == str(checkpoint_path)

    run_dir = runs_dir / "unit_resnet18"
    for filename in ("metrics.json", "history.json", "best_val_metrics.json", "test_metrics.json"):
        assert (run_dir / filename).exists(), filename
    stored = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert stored["config"]["backbone"] == "resnet18"
    assert stored["test"]["samples"] == 2

    for key in ("accuracy", "precision", "recall", "f1", "auc", "loss", "confusion"):
        assert key in result["best_val"]
        assert key in result["test"]
    assert result["test"]["confusion"]["tn"] + result["test"]["confusion"]["fp"] == 1

    evaluated = evaluate_checkpoint(
        checkpoint_path,
        tiny_dataset,
        split="test",
        batch_size=2,
        num_workers=0,
        device="cpu",
    )
    assert evaluated["backbone"] == "resnet18"
    assert evaluated["img_size"] == 32
    assert evaluated["metrics"]["accuracy"] == result["test"]["accuracy"]
    assert evaluated["metrics"]["confusion"] == result["test"]["confusion"]

    predictions = collect_split_predictions(
        checkpoint_path,
        tiny_dataset,
        split="test",
        batch_size=2,
        num_workers=0,
        device="cpu",
    )
    assert predictions["count"] == 2
    assert len(predictions["predictions"]) == 2
    assert all(0 <= item["probability"] <= 1 for item in predictions["predictions"])
