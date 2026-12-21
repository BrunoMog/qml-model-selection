"""Calibrated classical baseline models with strictly nested 3-fold inner CV."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from qml_model_selection.benchmark.splits import OuterFoldSplit
from qml_model_selection.config import ClassicalModelConfig
from qml_model_selection.models.base import FoldEvaluationOutput, compute_binary_metrics
from qml_model_selection.preprocessing.transforms import ModelTransformPipeline
from qml_model_selection.seeding import derive_int_seed

LOGREG_GRID: list[dict[str, Any]] = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)]
RBF_SVM_GRID: list[dict[str, Any]] = [
    {"C": c, "gamma": g}
    for c in (0.1, 1.0, 10.0, 100.0)
    for g in ("scale", 0.01, 0.1, 1.0)
]
RF_GRID: list[dict[str, Any]] = [
    {"max_depth": md, "min_samples_leaf": msl}
    for md in (3, 6, None)
    for msl in (1, 5)
]


def _param_grid(model_type: str) -> list[dict[str, Any]]:
    if model_type == "logreg":
        return LOGREG_GRID
    if model_type == "rbf_svm":
        return RBF_SVM_GRID
    if model_type == "rf":
        return RF_GRID
    raise ValueError(f"Unknown classical model_type: '{model_type}'.")


def _build_estimator(model_type: str, params: dict[str, Any], seed: int) -> Any:
    if model_type == "logreg":
        return LogisticRegression(
            alpha=1.0 / float(params["C"]),
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    if model_type == "rbf_svm":
        gamma = params["gamma"]
        return SVC(
            kernel="rbf",
            C=float(params["C"]),
            gamma=gamma if gamma == "scale" else float(gamma),
            class_weight="balanced",
            random_state=seed,
        )
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    raise ValueError(f"Unknown classical model_type: '{model_type}'.")


def _predict_continuous_score(model: Any, model_type: str, X: np.ndarray) -> np.ndarray:
    if model_type in {"logreg", "rbf_svm"}:
        return np.asarray(model.decision_function(X), dtype=np.float64)
    proba = model.predict_proba(X)[:, 1]
    return np.asarray(proba - 0.5, dtype=np.float64)


def evaluate_classical_fold(
    cfg: ClassicalModelConfig,
    X: np.ndarray,
    y: np.ndarray,
    outer_fold: OuterFoldSplit,
    *,
    d_target: int,
    master_seed: int,
    dataset_id: str,
    subsample_variant_id: str,
) -> FoldEvaluationOutput:
    """Evaluate a classical baseline on one outer fold with strictly nested inner CV."""
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    grid = _param_grid(cfg.model_type)

    t0 = time.perf_counter()

    # Precompute inner-fold transformed matrices ONCE per inner fold (zero leakage).
    inner_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for inner in outer_fold.inner_folds:
        pipe = ModelTransformPipeline(d_target=d_target)
        x_in_tr = pipe.fit_transform(x_arr[inner.train_idx])
        x_in_va = pipe.transform(x_arr[inner.val_idx])
        inner_data.append((x_in_tr, y_arr[inner.train_idx], x_in_va, y_arr[inner.val_idx]))

    best_params = grid[0]
    best_score = -np.inf
    for cand_idx, params in enumerate(grid):
        fold_scores: list[float] = []
        for inner_idx, (x_in_tr, y_in_tr, x_in_va, y_in_va) in enumerate(inner_data):
            seed = derive_int_seed(
                master_seed,
                "classical_inner",
                dataset_id,
                subsample_variant_id,
                cfg.config_id,
                outer_fold.fold_id,
                inner_idx,
                cand_idx,
            )
            est = _build_estimator(cfg.model_type, params, seed)
            est.fit(x_in_tr, y_in_tr)
            val_score = _predict_continuous_score(est, cfg.model_type, x_in_va)
            fold_scores.append(float(roc_auc_score(y_in_va, val_score)))
        mean_auc = float(np.mean(fold_scores))
        if mean_auc > best_score:
            best_score = mean_auc
            best_params = dict(params)

    # Refit pipeline and estimator on 100% of outer_fold.train_idx.
    outer_pipe = ModelTransformPipeline(d_target=d_target)
    x_tr = outer_pipe.fit_transform(x_arr[outer_fold.train_idx])
    y_tr = y_arr[outer_fold.train_idx]
    final_seed = derive_int_seed(
        master_seed,
        "classical_outer",
        dataset_id,
        subsample_variant_id,
        cfg.config_id,
        outer_fold.fold_id,
    )
    final_est = _build_estimator(cfg.model_type, best_params, final_seed)
    final_est.fit(x_tr, y_tr)
    fit_time = time.perf_counter() - t0

    t_eval = time.perf_counter()
    x_te = outer_pipe.transform(x_arr[outer_fold.test_idx])
    y_te = y_arr[outer_fold.test_idx]
    score_te = _predict_continuous_score(final_est, cfg.model_type, x_te)
    score_tr = _predict_continuous_score(final_est, cfg.model_type, x_tr)
    auc_te, bacc_te, f1_te, y_pred_te = compute_binary_metrics(y_te, score_te, threshold=0.0)
    auc_tr, _, _, _ = compute_binary_metrics(y_tr, score_tr, threshold=0.0)
    eval_time = time.perf_counter() - t_eval

    return FoldEvaluationOutput(
        config_id=cfg.config_id,
        roc_auc_test=auc_te,
        roc_auc_train=auc_tr,
        balanced_acc_test=bacc_te,
        f1_macro_test=f1_te,
        best_inner_params=best_params,
        fit_time_sec=float(fit_time),
        eval_time_sec=float(eval_time),
        diagnostics={
            "inner_cv_best_roc_auc": best_score,
            "pca_applied": bool(outer_pipe.pca_applied_),
            "pca_var_explained": float(outer_pipe.pca_var_explained_),
        },
        test_indices=[int(i) for i in outer_fold.test_idx],
        y_true_test=[int(v) for v in y_te],
        y_score_test=[float(v) for v in score_te],
        y_pred_test=[int(v) for v in y_pred_te],
    )
