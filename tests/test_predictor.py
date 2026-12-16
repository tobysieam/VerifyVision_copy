"""真实小模型预测器测试：预处理 + 推理 + 检测服务端到端链路。"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.models.predictor import ModelPredictor, PredictorPool
from app.models.registry import build_model, save_checkpoint
from app.services.detection import DetectionService


def make_image_bytes(size=(64, 48), color=(120, 80, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def build_tiny_checkpoint(tmp_path, settings, backbone="resnet18", img_size=32):
    model = build_model(backbone, pretrained=False)
    checkpoint_path = tmp_path / f"{backbone}_tiny.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        metadata={
            "img_size": img_size,
            "threshold": 0.5,
            "config": {"backbone": backbone, "img_size": img_size, "threshold": 0.5},
            "epoch": 1,
        },
    )
    settings.merge(
        {
            "models": {
                "active_version": "v1",
                "versions": [
                    {
                        "version": "v1",
                        "backbone": backbone,
                        "input_size": img_size,
                        "weights": str(checkpoint_path),
                        "description": "单元测试小模型",
                    }
                ],
            }
        }
    )
    return checkpoint_path


def test_model_predictor_single_and_batch(tmp_path, settings):
    checkpoint_path = build_tiny_checkpoint(tmp_path, settings)
    predictor = ModelPredictor(settings=settings, version="v1", checkpoint_path=checkpoint_path, device="cpu")
    assert predictor.is_loaded is False
    result = predictor.predict(make_image_bytes())
    assert predictor.is_loaded is True
    assert result.verdict in ("real", "forged")
    assert 0.0 <= result.forged_probability <= 1.0
    assert 0.5 <= result.confidence <= 1.0
    assert result.width == 64 and result.height == 48
    assert result.model_version == "v1"
    assert result.backbone == "resnet18"
    assert result.img_size == 32
    assert result.latency_ms >= 0
    payload = result.to_dict()
    assert payload["verdict"] == result.verdict

    batch = predictor.predict_batch(
        [make_image_bytes(color=(1, 2, 3)), make_image_bytes(size=(30, 50), color=(9, 8, 7)), make_image_bytes(color=(200, 100, 50))]
    )
    assert len(batch) == 3
    assert all(item.verdict in ("real", "forged") for item in batch)
    assert predictor.predict_batch([]) == []

    info = predictor.describe()
    assert info["version"] == "v1"
    assert info["loaded"] is True


def test_detection_service_with_real_checkpoint(tmp_path, settings, db, audit):
    build_tiny_checkpoint(tmp_path, settings)
    pool = PredictorPool(settings=settings, device="cpu")
    service = DetectionService(db, settings=settings, audit=audit, predictor_pool=pool, run_sync=True)
    task = service.submit_detection(image_bytes=make_image_bytes(), filename="real_pipeline.png", operator="auditor")
    assert task["status"] == "succeeded"
    assert task["verdict"] in ("real", "forged")
    assert 0.5 <= task["confidence"] <= 1.0
    assert task["model_version"] == "v1"
    assert pool.loaded_versions() == ["v1"]

    record = service.get_detection(int(task["detection_id"]), operator="auditor")
    assert record["image_hash"] == task["image_hash"]
