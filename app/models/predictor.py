"""推理预测器：预处理 + 模型前向 + 真伪结论与置信度输出（F4）。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from app.data_utils.preprocess import preprocess_image
from app.errors import ServiceUnavailableError
from app.models.registry import load_checkpoint, resolve_version


@dataclass(frozen=True)
class PredictionResult:
    """单张图片的检测结果。"""

    verdict: str
    confidence: float
    forged_probability: float
    model_version: str
    backbone: str
    img_size: int
    latency_ms: float
    width: int
    height: int
    orientation_corrected: bool

    @property
    def is_forged(self) -> bool:
        return self.verdict == "forged"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": round(float(self.confidence), 6),
            "forged_probability": round(float(self.forged_probability), 6),
            "model_version": self.model_version,
            "backbone": self.backbone,
            "img_size": self.img_size,
            "latency_ms": round(float(self.latency_ms), 2),
            "width": self.width,
            "height": self.height,
            "orientation_corrected": self.orientation_corrected,
        }


class ModelPredictor:
    """加载指定版本的检查点并执行单图/批量推理。"""

    def __init__(
        self,
        *,
        settings: Any | None = None,
        version: str | None = None,
        checkpoint_path: Path | str | None = None,
        device: str = "cpu",
        threshold: float | None = None,
    ) -> None:
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.version_info = resolve_version(version, settings=settings)
        self.version = str(self.version_info["version"])
        self.backbone = str(self.version_info["backbone"])
        self.img_size = int(self.version_info.get("input_size", 256))
        if checkpoint_path is None:
            checkpoint_path = settings.resolve_path(str(self.version_info.get("weights", "")))
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        if threshold is None:
            threshold = float(settings.get("detection.decision_boundary", 0.5))
        self.threshold = float(threshold)
        self._model: torch.nn.Module | None = None
        self._channels_last = False
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "ModelPredictor":
        """加载模型权重到目标设备并切换为评估模式。"""
        if self._model is not None:
            return self
        if not self.checkpoint_path.exists():
            raise ServiceUnavailableError(
                f"模型权重文件不存在: {self.checkpoint_path}",
                error_code="model_weights_missing",
                details={"version": self.version, "weights": str(self.checkpoint_path)},
            )
        model, payload = load_checkpoint(self.checkpoint_path, device=self.device)
        metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
        config = metadata.get("config", {}) if isinstance(metadata.get("config"), dict) else {}
        if config.get("img_size"):
            self.img_size = int(config["img_size"])
        try:
            model = model.to(memory_format=torch.channels_last)
            self._channels_last = True
        except Exception:
            self._channels_last = False
        self._model = model
        self._metadata = metadata
        return self

    def _prepare_tensor(self, tensor: np.ndarray) -> torch.Tensor:
        batch = torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0).to(self.device)
        if self._channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        return batch

    @torch.no_grad()
    def predict(self, source: Any) -> PredictionResult:
        """对单张图片（路径/字节/PIL/数组）执行预处理与推理。"""
        self.load()
        assert self._model is not None
        start = time.perf_counter()
        preprocessed = preprocess_image(source, size=self.img_size)
        batch = self._prepare_tensor(preprocessed.tensor)
        logits = self._model(batch)
        probability = float(torch.sigmoid(logits).reshape(-1)[0].item())
        verdict = "forged" if probability >= self.threshold else "real"
        confidence = probability if verdict == "forged" else 1.0 - probability
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PredictionResult(
            verdict=verdict,
            confidence=float(max(0.0, min(1.0, confidence))),
            forged_probability=float(max(0.0, min(1.0, probability))),
            model_version=self.version,
            backbone=self.backbone,
            img_size=self.img_size,
            latency_ms=elapsed_ms,
            width=preprocessed.meta.width,
            height=preprocessed.meta.height,
            orientation_corrected=preprocessed.meta.orientation_corrected,
        )

    @torch.no_grad()
    def predict_batch(self, sources: Iterable[Any]) -> list[PredictionResult]:
        """批量推理：逐张预处理后拼接为一个批次送入模型。"""
        self.load()
        assert self._model is not None
        items = list(sources)
        if not items:
            return []
        start = time.perf_counter()
        preprocessed_items = [preprocess_image(item, size=self.img_size) for item in items]
        stacked = np.stack([item.tensor for item in preprocessed_items], axis=0)
        batch = torch.from_numpy(np.ascontiguousarray(stacked)).to(self.device)
        if self._channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        logits = self._model(batch).reshape(-1)
        probabilities = torch.sigmoid(logits).cpu().tolist()
        total_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = total_ms / len(items)
        results: list[PredictionResult] = []
        for probability, preprocessed in zip(probabilities, preprocessed_items):
            probability = float(probability)
            verdict = "forged" if probability >= self.threshold else "real"
            confidence = probability if verdict == "forged" else 1.0 - probability
            results.append(
                PredictionResult(
                    verdict=verdict,
                    confidence=float(max(0.0, min(1.0, confidence))),
                    forged_probability=float(max(0.0, min(1.0, probability))),
                    model_version=self.version,
                    backbone=self.backbone,
                    img_size=self.img_size,
                    latency_ms=per_item_ms,
                    width=preprocessed.meta.width,
                    height=preprocessed.meta.height,
                    orientation_corrected=preprocessed.meta.orientation_corrected,
                )
            )
        return results

    def describe(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "backbone": self.backbone,
            "img_size": self.img_size,
            "checkpoint": str(self.checkpoint_path),
            "loaded": self.is_loaded,
            "threshold": self.threshold,
            "device": str(self.device),
        }


class PredictorPool:
    """按模型版本缓存预测器，避免重复加载权重。"""

    def __init__(self, *, settings: Any | None = None, device: str = "cpu") -> None:
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.device = device
        self._cache: dict[str, ModelPredictor] = {}

    def get(self, version: str) -> ModelPredictor:
        key = str(version)
        if key not in self._cache:
            self._cache[key] = ModelPredictor(settings=self.settings, version=key, device=self.device)
        return self._cache[key]

    def clear(self, version: str | None = None) -> None:
        if version is None:
            self._cache.clear()
        else:
            self._cache.pop(str(version), None)

    def loaded_versions(self) -> list[str]:
        return sorted(self._cache.keys())
