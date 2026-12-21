"""Shared evaluation output contract and binary classification metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


@dataclass(frozen=True)
class FoldEvaluationOutput:
    """Complete result produced by evaluating one model on one outer fold (and init_seed)."""

    config_id: str
    roc_auc_test: float
    roc_auc_train: float
    balanced_acc_test: float
    f1_macro_test: float
    best_inner_params: dict[str, Any]
    fit_time_sec: float
    eval_time_sec: float
    diagnostics: dict[str, Any]
    test_indices: list[int]
    y_true_test: list[int]
    y_score_test: list[float]
    y_pred_test: list[int]


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.0,
) -> tuple[float, float, float, np.ndarray]:
    """Compute (roc_auc, balanced_accuracy, f1_macro, y_pred) from continuous scores."""
    y_t = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    y_pred = (scores >= threshold).astype(np.int64)
    auc = float(roc_auc_score(y_t, scores))
    bacc = float(balanced_accuracy_score(y_t, y_pred))
    f1_mac = float(f1_score(y_t, y_pred, average="macro", zero_division=0))
    return auc, bacc, f1_mac, y_pred
