"""分类评测指标：Accuracy、Precision、Recall、F1、AUC 与混淆矩阵。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def _to_float_list(values: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def predict_labels(probabilities: Sequence[float] | np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """按阈值把伪造概率转为 0/1 预测标签。"""
    probs = _to_float_list(probabilities)
    return (probs >= float(threshold)).astype(int)


def binary_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """计算二分类指标，标签约定 1=forged、0=real。"""
    truths = _to_float_list(y_true).astype(int)
    probs = _to_float_list(y_prob)
    if truths.shape[0] != probs.shape[0]:
        raise ValueError("y_true 与 y_prob 长度不一致")
    if truths.size == 0:
        raise ValueError("评测样本为空")
    predictions = predict_labels(probs, threshold)

    if len(np.unique(truths)) == 2:
        auc_value = float(roc_auc_score(truths, probs))
    else:
        auc_value = float("nan")

    matrix = confusion_matrix(truths, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1]))
    metrics = {
        "accuracy": round(float(accuracy_score(truths, predictions)), 4),
        "precision": round(float(precision_score(truths, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(truths, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(truths, predictions, zero_division=0)), 4),
        "auc": round(auc_value, 4) if np.isfinite(auc_value) else None,
        "threshold": float(threshold),
        "samples": int(truths.size),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    return metrics


def format_metrics(metrics: dict[str, Any]) -> str:
    """把指标格式化为单行文本，便于日志输出。"""
    auc_text = f"{metrics['auc']:.4f}" if metrics.get("auc") is not None else "N/A"
    return (
        f"acc={metrics['accuracy']:.4f} "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"auc={auc_text}"
    )
