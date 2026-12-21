"""Variational Quantum Classifiers (standard and Data Re-uploading) with 2-step parity protocol.

Uses default.qubit + torch float64 (backprop) which matches central finite differences to ~1e-10
across all encodings including Mottonen/StatePrep amplitude encoding, and supports full batching.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pennylane as qml
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from qml_model_selection.benchmark.splits import OuterFoldSplit
from qml_model_selection.config import QuantumModelConfig
from qml_model_selection.models.base import FoldEvaluationOutput, compute_binary_metrics
from qml_model_selection.models.quantum.circuits import (
    apply_ansatz_layer,
    apply_feature_map,
    n_params_per_qubit,
    n_qubits_for_encoding,
    prepare_quantum_input,
)
from qml_model_selection.preprocessing.transforms import ModelTransformPipeline
from qml_model_selection.seeding import derive_int_seed, derive_rng


def build_vqc_qnode(
    cfg: QuantumModelConfig,
    n_qubits: int,
    *,
    use_mottonen: bool = False,
) -> Any:
    """Construct the batched torch float64 QNode with local observable O_local = mean(Z_k)."""
    dev = qml.device("default.qubit", wires=n_qubits)
    wires = list(range(n_qubits))
    obs = qml.dot([1.0 / float(n_qubits)] * n_qubits, [qml.PauliZ(q) for q in wires])

    if cfg.paradigm == "vqc_std":

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _std_circuit(x_batch: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            apply_feature_map(cfg.encoding_family, x_batch, wires, use_mottonen=use_mottonen)
            for layer_idx in range(cfg.n_layers):
                apply_ansatz_layer(cfg.ansatz, theta[layer_idx], wires, layer_idx)
            return qml.expval(obs)

        return _std_circuit

    if cfg.paradigm == "vqc_reup":

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _reup_circuit(
            x_batch: torch.Tensor,
            w: torch.Tensor,
            theta: torch.Tensor,
        ) -> torch.Tensor:
            for layer_idx in range(cfg.n_layers):
                x_scaled = x_batch * w[layer_idx].unsqueeze(0)
                apply_feature_map(cfg.encoding_family, x_scaled, wires, use_mottonen=use_mottonen)
                apply_ansatz_layer(cfg.ansatz, theta[layer_idx], wires, layer_idx)
            return qml.expval(obs)

        return _reup_circuit

    raise ValueError(f"Expected VQC paradigm, got '{cfg.paradigm}'.")


def _init_parameters(
    cfg: QuantumModelConfig,
    n_qubits: int,
    init_rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Deterministically initialize (theta, w, a, b) per v1.0.0 specification."""
    p_per_q = n_params_per_qubit(cfg.ansatz)
    theta_np = init_rng.uniform(
        -np.pi / 4.0,
        np.pi / 4.0,
        size=(cfg.n_layers, n_qubits, p_per_q),
    )
    theta = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)
    w = (
        torch.ones((cfg.n_layers, n_qubits), dtype=torch.float64, requires_grad=True)
        if cfg.paradigm == "vqc_reup"
        else None
    )
    a = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    return theta, w, a, b


def _forward_logits(
    qnode: Any,
    x_t: torch.Tensor,
    theta: torch.Tensor,
    w: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    expval = qnode(x_t, theta) if w is None else qnode(x_t, w, theta)
    return a * expval + b


def _weighted_bce_loss(logits: torch.Tensor, y_t: torch.Tensor, pos_weight: torch.Tensor) -> Any:
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, y_t, pos_weight=pos_weight
    )


def _compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    ratio = n_neg / max(n_pos, 1.0)
    return torch.tensor(ratio, dtype=torch.float64)


def _measure_initial_quantum_grad_stats(
    qnode: Any,
    x_t: torch.Tensor,
    y_t: torch.Tensor,
    pos_weight: torch.Tensor,
    theta: torch.Tensor,
    w: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
) -> tuple[float, float]:
    """Compute initial gradient L2 norm and variance over quantum parameters before step 1."""
    params = [theta] if w is None else [theta, w]
    logits = _forward_logits(qnode, x_t, theta, w, a, b)
    loss = _weighted_bce_loss(logits, y_t, pos_weight)
    loss.backward()

    grads = [p.grad.detach().reshape(-1).numpy() for p in params if p.grad is not None]
    flat = np.concatenate(grads) if grads else np.array([0.0], dtype=np.float64)
    grad_norm = float(np.linalg.norm(flat))
    grad_var = float(np.var(flat, ddof=0))

    for p in (*params, a, b):
        p.grad = None
    return grad_norm, grad_var


def _train_loop(
    qnode: Any,
    cfg: QuantumModelConfig,
    x_train_np: np.ndarray,
    y_train_np: np.ndarray,
    *,
    theta_init: torch.Tensor,
    w_init: torch.Tensor | None,
    a_init: torch.Tensor,
    b_init: torch.Tensor,
    max_epochs: int,
    shuffle_rng: np.random.Generator,
    x_val_np: np.ndarray | None = None,
    y_val_np: np.ndarray | None = None,
    early_stopping: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Train VQC with Adam + CosineAnnealingLR(T_max=max_epochs, eta_min=cfg.vqc_lr_min)."""
    theta = theta_init.detach().clone().requires_grad_(True)
    w = w_init.detach().clone().requires_grad_(True) if w_init is not None else None
    a = a_init.detach().clone().requires_grad_(True)
    b = b_init.detach().clone().requires_grad_(True)

    opt_params = [theta, a, b] if w is None else [theta, w, a, b]
    optimizer = torch.optim.Adam(opt_params, lr=cfg.vqc_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, max_epochs), eta_min=cfg.vqc_lr_min
    )

    x_tr_t = torch.tensor(x_train_np, dtype=torch.float64)
    y_tr_t = torch.tensor(y_train_np, dtype=torch.float64)
    pos_weight = _compute_pos_weight(y_train_np)

    init_grad_norm = float("nan")
    init_grad_var = float("nan")
    if early_stopping:
        init_grad_norm, init_grad_var = _measure_initial_quantum_grad_stats(
            qnode, x_tr_t, y_tr_t, pos_weight, theta, w, a, b
        )

    n_samples = int(x_train_np.shape[0])
    batch_size = min(cfg.vqc_batch_size, n_samples)

    best_val_auc = -np.inf
    best_epoch = max_epochs
    epochs_no_improve = 0
    best_state: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None
    last_train_loss = float("nan")
    epochs_run = 0

    x_va_t = torch.tensor(x_val_np, dtype=torch.float64) if x_val_np is not None else None

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        perm = shuffle_rng.permutation(n_samples)
        epoch_losses: list[float] = []
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr_t[idx]
            yb = y_tr_t[idx]
            optimizer.zero_grad()
            logits = _forward_logits(qnode, xb, theta, w, a, b)
            loss = _weighted_bce_loss(logits, yb, pos_weight)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))
        scheduler.step()
        last_train_loss = float(np.mean(epoch_losses))

        if early_stopping and x_va_t is not None and y_val_np is not None:
            with torch.no_grad():
                val_logits = _forward_logits(qnode, x_va_t, theta, w, a, b).numpy()
            val_auc = float(roc_auc_score(y_val_np, val_logits))
            if val_auc > best_val_auc + 1e-8:
                best_val_auc = val_auc
                best_epoch = epoch
                epochs_no_improve = 0
                best_state = (
                    theta.detach().clone(),
                    w.detach().clone() if w is not None else None,
                    a.detach().clone(),
                    b.detach().clone(),
                )
            else:
                epochs_no_improve += 1
                if epoch >= cfg.vqc_min_epochs and epochs_no_improve >= cfg.vqc_patience:
                    break

    if early_stopping and best_state is not None:
        theta_out, w_out, a_out, b_out = best_state
    else:
        theta_out = theta.detach().clone()
        w_out = w.detach().clone() if w is not None else None
        a_out = a.detach().clone()
        b_out = b.detach().clone()

    info = {
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "best_val_roc_auc": float(best_val_auc) if early_stopping else float("nan"),
        "final_train_loss": last_train_loss,
        "init_grad_norm": init_grad_norm,
        "init_grad_var": init_grad_var,
    }
    return theta_out, w_out, a_out, b_out, info


def evaluate_vqc_fold(
    cfg: QuantumModelConfig,
    X: np.ndarray,
    y: np.ndarray,
    outer_fold: OuterFoldSplit,
    *,
    d_target: int,
    master_seed: int,
    dataset_id: str,
    subsample_variant_id: str,
    init_seed: int,
) -> FoldEvaluationOutput:
    """Evaluate a VQC on one outer fold using the symmetric 2-step parity protocol."""
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    n_qubits = n_qubits_for_encoding(cfg.encoding_family, d_target)
    qnode = build_vqc_qnode(cfg, n_qubits, use_mottonen=False)

    # Identical initial parameters for both Step 1 and Step 2.
    init_rng = derive_rng(
        master_seed,
        "vqc_init",
        dataset_id,
        subsample_variant_id,
        cfg.config_id,
        outer_fold.fold_id,
        init_seed,
    )
    theta_0, w_0, a_0, b_0 = _init_parameters(cfg, n_qubits, init_rng)

    t0 = time.perf_counter()

    # Step 1: 85/15 stratified split inside outer train to select T* via early stopping.
    outer_tr_idx = np.asarray(outer_fold.train_idx, dtype=np.int64)
    y_outer_tr = y_arr[outer_tr_idx]
    es_split_seed = derive_int_seed(
        master_seed,
        "vqc_es_split",
        dataset_id,
        subsample_variant_id,
        cfg.config_id,
        outer_fold.fold_id,
        init_seed,
    )
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=es_split_seed)
    fit_rel, es_rel = next(sss.split(np.zeros(len(outer_tr_idx)), y_outer_tr))
    fit_abs = outer_tr_idx[fit_rel]
    es_abs = outer_tr_idx[es_rel]

    es_pipe = ModelTransformPipeline(d_target=d_target)
    z_fit = es_pipe.fit_transform(x_arr[fit_abs])
    z_es = es_pipe.transform(x_arr[es_abs])
    xq_fit, _ = prepare_quantum_input(cfg.encoding_family, z_fit)
    xq_es, _ = prepare_quantum_input(cfg.encoding_family, z_es)

    shuf_rng_1 = derive_rng(
        master_seed,
        "vqc_shuffle_step1",
        dataset_id,
        subsample_variant_id,
        cfg.config_id,
        outer_fold.fold_id,
        init_seed,
    )
    _, _, _, _, step1_info = _train_loop(
        qnode,
        cfg,
        xq_fit,
        y_arr[fit_abs],
        theta_init=theta_0,
        w_init=w_0,
        a_init=a_0,
        b_init=b_0,
        max_epochs=cfg.vqc_epochs,
        shuffle_rng=shuf_rng_1,
        x_val_np=xq_es,
        y_val_np=y_arr[es_abs],
        early_stopping=True,
    )
    t_star = max(cfg.vqc_min_epochs, int(step1_info["best_epoch"]))

    # Step 2: refit transform + retrain from EXACT same theta_0 on 100% of outer train for T*.
    outer_pipe = ModelTransformPipeline(d_target=d_target)
    z_tr = outer_pipe.fit_transform(x_arr[outer_tr_idx])
    xq_tr, _ = prepare_quantum_input(cfg.encoding_family, z_tr)

    shuf_rng_2 = derive_rng(
        master_seed,
        "vqc_shuffle_step2",
        dataset_id,
        subsample_variant_id,
        cfg.config_id,
        outer_fold.fold_id,
        init_seed,
    )
    theta_f, w_f, a_f, b_f, step2_info = _train_loop(
        qnode,
        cfg,
        xq_tr,
        y_outer_tr,
        theta_init=theta_0,
        w_init=w_0,
        a_init=a_0,
        b_init=b_0,
        max_epochs=t_star,
        shuffle_rng=shuf_rng_2,
        early_stopping=False,
    )
    fit_time = time.perf_counter() - t0

    t_eval = time.perf_counter()
    z_te = outer_pipe.transform(x_arr[outer_fold.test_idx])
    xq_te, _ = prepare_quantum_input(cfg.encoding_family, z_te)
    y_te = y_arr[outer_fold.test_idx]
    with torch.no_grad():
        score_te = _forward_logits(
            qnode,
            torch.tensor(xq_te, dtype=torch.float64),
            theta_f,
            w_f,
            a_f,
            b_f,
        ).numpy()
        score_tr = _forward_logits(
            qnode,
            torch.tensor(xq_tr, dtype=torch.float64),
            theta_f,
            w_f,
            a_f,
            b_f,
        ).numpy()

    auc_te, bacc_te, f1_te, y_pred_te = compute_binary_metrics(y_te, score_te, threshold=0.0)
    auc_tr, _, _, _ = compute_binary_metrics(y_outer_tr, score_tr, threshold=0.0)
    eval_time = time.perf_counter() - t_eval

    return FoldEvaluationOutput(
        config_id=cfg.config_id,
        roc_auc_test=auc_te,
        roc_auc_train=auc_tr,
        balanced_acc_test=bacc_te,
        f1_macro_test=f1_te,
        best_inner_params={"best_epoch": t_star, "init_seed": int(init_seed)},
        fit_time_sec=float(fit_time),
        eval_time_sec=float(eval_time),
        diagnostics={
            "vqc_best_epoch": t_star,
            "vqc_step1_epochs_run": int(step1_info["epochs_run"]),
            "vqc_step1_best_val_roc_auc": float(step1_info["best_val_roc_auc"]),
            "vqc_step2_final_train_loss": float(step2_info["final_train_loss"]),
            "vqc_init_grad_norm": float(step1_info["init_grad_norm"]),
            "vqc_init_grad_var": float(step1_info["init_grad_var"]),
            "pca_applied": bool(outer_pipe.pca_applied_),
            "pca_var_explained": float(outer_pipe.pca_var_explained_),
        },
        test_indices=[int(i) for i in outer_fold.test_idx],
        y_true_test=[int(v) for v in y_te],
        y_score_test=[float(v) for v in score_te],
        y_pred_test=[int(v) for v in y_pred_te],
    )
