"""Fidelity (FQK) and Projected (PQK, 1-RDM) quantum kernels with shared statevectors."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from qml_model_selection.benchmark.splits import OuterFoldSplit
from qml_model_selection.models.base import FoldEvaluationOutput, compute_binary_metrics
from qml_model_selection.models.quantum.circuits import (
    evaluate_feature_map_states,
    extract_1rdm_pauli_vectors,
    prepare_quantum_input,
)
from qml_model_selection.preprocessing.transforms import ModelTransformPipeline

KERNEL_C_GRID = (0.1, 1.0, 10.0, 100.0)
PQK_GAMMA_MULTS = (0.25, 0.5, 1.0, 2.0)


def _signed_labels(y: np.ndarray) -> np.ndarray:
    """Map binary labels {0, 1} to {-1, +1} for KTA/CKTA."""
    return np.where(np.asarray(y) == 1, 1.0, -1.0)


def compute_kta(K: np.ndarray, y: np.ndarray) -> float:
    """Uncentered Kernel-Target Alignment <K, Y>_F / (||K||_F ||Y||_F) with Y = y y^T."""
    k_mat = np.asarray(K, dtype=np.float64)
    ys = _signed_labels(y)
    y_mat = np.outer(ys, ys)
    denom = float(np.linalg.norm(k_mat, ord="fro") * np.linalg.norm(y_mat, ord="fro"))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(k_mat * y_mat) / denom)


def compute_centered_kta(K: np.ndarray, y: np.ndarray) -> float:
    """Centered Kernel-Target Alignment (Cortes et al., 2012)."""
    k_mat = np.asarray(K, dtype=np.float64)
    ys = _signed_labels(y)
    y_mat = np.outer(ys, ys)

    # Efficient centering H M H without materializing dense H.
    def _center(mat: np.ndarray) -> np.ndarray:
        row_mean = np.mean(mat, axis=1, keepdims=True)
        col_mean = np.mean(mat, axis=0, keepdims=True)
        grand_mean = float(np.mean(mat))
        return mat - row_mean - col_mean + grand_mean

    kc = _center(k_mat)
    yc = _center(y_mat)
    denom = float(np.linalg.norm(kc, ord="fro") * np.linalg.norm(yc, ord="fro"))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(kc * yc) / denom)


def compute_offdiag_stats(K: np.ndarray) -> tuple[float, float]:
    """Return (mean, var ddof=1) over the strict upper triangle (a < b) of K."""
    k_mat = np.asarray(K, dtype=np.float64)
    n = int(k_mat.shape[0])
    if n < 2:
        return float("nan"), float("nan")
    iu = np.triu_indices(n, k=1)
    vals = k_mat[iu]
    return float(np.mean(vals)), float(np.var(vals, ddof=1))


def compute_gram_effective_rank(K: np.ndarray) -> tuple[float, float]:
    """Effective rank (Roy & Vetterli, 2007) of uncentered Gram matrix K (eigs > 1e-12)."""
    k_mat = np.asarray(K, dtype=np.float64)
    n = int(k_mat.shape[0])
    if n == 0:
        return 0.0, 0.0
    sym = 0.5 * (k_mat + k_mat.T)
    eigs = np.linalg.eigvalsh(sym)
    pos = eigs[eigs > 1e-12]
    if pos.size == 0:
        return 0.0, 0.0
    probs = pos / np.sum(pos)
    erank = float(np.exp(-np.sum(probs * np.log(probs))))
    return erank, erank / float(n)


def _median_heuristic_gamma(sq_dists_train: np.ndarray) -> float:
    """Compute gamma_med = 1 / median_{a < b} ||v_a - v_b||_2^2 strictly on training pairs."""
    n = int(sq_dists_train.shape[0])
    if n < 2:
        return 1.0
    iu = np.triu_indices(n, k=1)
    med = float(np.median(sq_dists_train[iu]))
    return 1.0 / med if med > 1e-12 else 1.0


def _fidelity_kernel_matrix(states_a: np.ndarray, states_b: np.ndarray) -> np.ndarray:
    gram = np.abs(states_a @ states_b.conj().T) ** 2
    return np.clip(np.asarray(gram, dtype=np.float64), 0.0, 1.0)


def _build_diagnostics(
    K_train: np.ndarray,
    y_train: np.ndarray,
    *,
    pca_applied: bool,
    pca_var_explained: float,
    inner_cv_best_auc: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    off_mean, off_var = compute_offdiag_stats(K_train)
    erank, erank_ratio = compute_gram_effective_rank(K_train)
    diag: dict[str, Any] = {
        "kta": compute_kta(K_train, y_train),
        "ckta": compute_centered_kta(K_train, y_train),
        "kernel_offdiag_mean": off_mean,
        "kernel_offdiag_var": off_var,
        "kernel_erank": erank,
        "kernel_erank_ratio": erank_ratio,
        "inner_cv_best_roc_auc": float(inner_cv_best_auc),
        "pca_applied": bool(pca_applied),
        "pca_var_explained": float(pca_var_explained),
    }
    if extra:
        diag.update(extra)
    return diag


def evaluate_kernel_pair_fold(
    encoding_family: str,
    X: np.ndarray,
    y: np.ndarray,
    outer_fold: OuterFoldSplit,
    *,
    d_target: int,
    fqk_config_id: str,
    pqk_config_id: str,
    run_fqk: bool = True,
    run_pqk: bool = True,
) -> dict[str, FoldEvaluationOutput]:
    """Evaluate FQK and PQK for one (encoding_family, outer_fold) sharing statevectors."""
    if not run_fqk and not run_pqk:
        return {}

    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)

    t_shared_start = time.perf_counter()

    # Inner 3-fold nested preprocessing + shared statevector evaluation.
    inner_fqk_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    inner_pqk_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    for inner in outer_fold.inner_folds:
        pipe = ModelTransformPipeline(d_target=d_target)
        z_in_tr = pipe.fit_transform(x_arr[inner.train_idx])
        z_in_va = pipe.transform(x_arr[inner.val_idx])
        x_q_tr, n_q = prepare_quantum_input(encoding_family, z_in_tr)
        x_q_va, _ = prepare_quantum_input(encoding_family, z_in_va)

        psi_tr = evaluate_feature_map_states(encoding_family, x_q_tr, n_q)
        psi_va = evaluate_feature_map_states(encoding_family, x_q_va, n_q)
        y_in_tr = y_arr[inner.train_idx]
        y_in_va = y_arr[inner.val_idx]

        if run_fqk:
            k_tr = _fidelity_kernel_matrix(psi_tr, psi_tr)
            k_va = _fidelity_kernel_matrix(psi_va, psi_tr)
            inner_fqk_data.append((k_tr, y_in_tr, k_va, y_in_va))

        if run_pqk:
            v_tr = extract_1rdm_pauli_vectors(psi_tr, n_q)
            v_va = extract_1rdm_pauli_vectors(psi_va, n_q)
            d2_tr = cdist(v_tr, v_tr, metric="sqeuclidean")
            d2_va = cdist(v_va, v_tr, metric="sqeuclidean")
            gamma_med = _median_heuristic_gamma(d2_tr)
            inner_pqk_data.append((d2_tr, y_in_tr, d2_va, y_in_va, gamma_med))

    # Outer preprocessing + shared statevector evaluation (100% of outer train_idx).
    outer_pipe = ModelTransformPipeline(d_target=d_target)
    z_tr = outer_pipe.fit_transform(x_arr[outer_fold.train_idx])
    z_te = outer_pipe.transform(x_arr[outer_fold.test_idx])
    x_q_tr_out, n_q = prepare_quantum_input(encoding_family, z_tr)
    x_q_te_out, _ = prepare_quantum_input(encoding_family, z_te)

    psi_tr_out = evaluate_feature_map_states(encoding_family, x_q_tr_out, n_q)
    psi_te_out = evaluate_feature_map_states(encoding_family, x_q_te_out, n_q)
    y_tr = y_arr[outer_fold.train_idx]
    y_te = y_arr[outer_fold.test_idx]
    shared_time = time.perf_counter() - t_shared_start

    results: dict[str, FoldEvaluationOutput] = {}

    if run_fqk:
        t_fit = time.perf_counter()
        best_c = KERNEL_C_GRID[0]
        best_inner_auc = -np.inf
        for c_val in KERNEL_C_GRID:
            aucs = []
            for k_tr, y_in_tr, k_va, y_in_va in inner_fqk_data:
                svc = SVC(kernel="precomputed", C=float(c_val), class_weight="balanced")
                svc.fit(k_tr, y_in_tr)
                aucs.append(float(roc_auc_score(y_in_va, svc.decision_function(k_va))))
            mean_auc = float(np.mean(aucs))
            if mean_auc > best_inner_auc:
                best_inner_auc = mean_auc
                best_c = float(c_val)

        k_tr_out = _fidelity_kernel_matrix(psi_tr_out, psi_tr_out)
        svc_fqk = SVC(kernel="precomputed", C=best_c, class_weight="balanced")
        svc_fqk.fit(k_tr_out, y_tr)
        fit_time_fqk = shared_time + (time.perf_counter() - t_fit)

        t_eval = time.perf_counter()
        k_te_out = _fidelity_kernel_matrix(psi_te_out, psi_tr_out)
        score_te = np.asarray(svc_fqk.decision_function(k_te_out), dtype=np.float64)
        score_tr = np.asarray(svc_fqk.decision_function(k_tr_out), dtype=np.float64)
        auc_te, bacc_te, f1_te, y_pred_te = compute_binary_metrics(y_te, score_te, threshold=0.0)
        auc_tr, _, _, _ = compute_binary_metrics(y_tr, score_tr, threshold=0.0)
        eval_time_fqk = time.perf_counter() - t_eval

        results[fqk_config_id] = FoldEvaluationOutput(
            config_id=fqk_config_id,
            roc_auc_test=auc_te,
            roc_auc_train=auc_tr,
            balanced_acc_test=bacc_te,
            f1_macro_test=f1_te,
            best_inner_params={"C": best_c},
            fit_time_sec=float(fit_time_fqk),
            eval_time_sec=float(eval_time_fqk),
            diagnostics=_build_diagnostics(
                k_tr_out,
                y_tr,
                pca_applied=outer_pipe.pca_applied_,
                pca_var_explained=outer_pipe.pca_var_explained_,
                inner_cv_best_auc=best_inner_auc,
                extra={"shared_statevector_time_sec": float(shared_time)},
            ),
            test_indices=[int(i) for i in outer_fold.test_idx],
            y_true_test=[int(v) for v in y_te],
            y_score_test=[float(v) for v in score_te],
            y_pred_test=[int(v) for v in y_pred_te],
        )

    if run_pqk:
        t_fit = time.perf_counter()
        best_c = KERNEL_C_GRID[0]
        best_mult = PQK_GAMMA_MULTS[0]
        best_inner_auc = -np.inf
        for mult in PQK_GAMMA_MULTS:
            inner_kernels = [
                (
                    np.exp(-(mult * g_med) * d2_tr),
                    y_in_tr,
                    np.exp(-(mult * g_med) * d2_va),
                    y_in_va,
                )
                for d2_tr, y_in_tr, d2_va, y_in_va, g_med in inner_pqk_data
            ]
            for c_val in KERNEL_C_GRID:
                aucs = []
                for k_tr, y_in_tr, k_va, y_in_va in inner_kernels:
                    svc = SVC(kernel="precomputed", C=float(c_val), class_weight="balanced")
                    svc.fit(k_tr, y_in_tr)
                    aucs.append(float(roc_auc_score(y_in_va, svc.decision_function(k_va))))
                mean_auc = float(np.mean(aucs))
                if mean_auc > best_inner_auc:
                    best_inner_auc = mean_auc
                    best_c = float(c_val)
                    best_mult = float(mult)

        v_tr_out = extract_1rdm_pauli_vectors(psi_tr_out, n_q)
        v_te_out = extract_1rdm_pauli_vectors(psi_te_out, n_q)
        d2_tr_out = cdist(v_tr_out, v_tr_out, metric="sqeuclidean")
        gamma_med_out = _median_heuristic_gamma(d2_tr_out)
        gamma_out = best_mult * gamma_med_out
        k_tr_out = np.exp(-gamma_out * d2_tr_out)

        svc_pqk = SVC(kernel="precomputed", C=best_c, class_weight="balanced")
        svc_pqk.fit(k_tr_out, y_tr)
        fit_time_pqk = shared_time + (time.perf_counter() - t_fit)

        t_eval = time.perf_counter()
        d2_te_out = cdist(v_te_out, v_tr_out, metric="sqeuclidean")
        k_te_out = np.exp(-gamma_out * d2_te_out)
        score_te = np.asarray(svc_pqk.decision_function(k_te_out), dtype=np.float64)
        score_tr = np.asarray(svc_pqk.decision_function(k_tr_out), dtype=np.float64)
        auc_te, bacc_te, f1_te, y_pred_te = compute_binary_metrics(y_te, score_te, threshold=0.0)
        auc_tr, _, _, _ = compute_binary_metrics(y_tr, score_tr, threshold=0.0)
        eval_time_pqk = time.perf_counter() - t_eval

        results[pqk_config_id] = FoldEvaluationOutput(
            config_id=pqk_config_id,
            roc_auc_test=auc_te,
            roc_auc_train=auc_tr,
            balanced_acc_test=bacc_te,
            f1_macro_test=f1_te,
            best_inner_params={"C": best_c, "gamma_mult": best_mult, "gamma_eff": gamma_out},
            fit_time_sec=float(fit_time_pqk),
            eval_time_sec=float(eval_time_pqk),
            diagnostics=_build_diagnostics(
                k_tr_out,
                y_tr,
                pca_applied=outer_pipe.pca_applied_,
                pca_var_explained=outer_pipe.pca_var_explained_,
                inner_cv_best_auc=best_inner_auc,
                extra={
                    "gamma_med": gamma_med_out,
                    "gamma_eff": gamma_out,
                    "shared_statevector_time_sec": float(shared_time),
                },
            ),
            test_indices=[int(i) for i in outer_fold.test_idx],
            y_true_test=[int(v) for v in y_te],
            y_score_test=[float(v) for v in score_te],
            y_pred_test=[int(v) for v in y_pred_te],
        )

    return results
