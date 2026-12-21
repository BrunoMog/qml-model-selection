"""Smoke tests for VQC 2-step parity, quantum kernels, classical baselines, and zero leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from qml_model_selection.benchmark.splits import build_nested_splits
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import (
    load_classical_catalog,
    load_quantum_catalog,
    load_synthetic_config,
)
from qml_model_selection.models.classical import evaluate_classical_fold
from qml_model_selection.models.quantum.kernels import evaluate_kernel_pair_fold
from qml_model_selection.models.quantum.vqc import evaluate_vqc_fold

ROOT = Path(__file__).resolve().parents[1]
SYN_CFG_PATH = ROOT / "configs" / "datasets" / "synthetic_v1.yaml"
QCAT_PATH = ROOT / "configs" / "models" / "quantum_catalog_v1.yaml"
CCAT_PATH = ROOT / "configs" / "models" / "classical_v1.yaml"


def _load_f01_p1():
    cfg = load_synthetic_config(SYN_CFG_PATH)
    qcat = load_quantum_catalog(QCAT_PATH)
    ccat = load_classical_catalog(CCAT_PATH)
    ds = generate_synthetic_dataset(
        cfg.families[0],  # F01_linear_gaussian
        cfg.profiles[0],  # P1_base_d4
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    return cfg, qcat, ccat, ds, splits


def test_vertical_slice_converges_and_vqc_is_bit_reproducible() -> None:
    cfg, qcat, ccat, ds, splits = _load_f01_p1()
    outer0 = splits.outer_folds[0]
    qmap = {m.config_id: m for m in qcat.models}

    # Classical baselines.
    for c_cfg in ccat.models:
        out = evaluate_classical_fold(
            c_cfg,
            ds.X,
            ds.y,
            outer0,
            d_target=4,
            master_seed=cfg.master_seed,
            dataset_id=ds.dataset_id,
            subsample_variant_id="full",
        )
        assert out.roc_auc_test > 0.90, c_cfg.config_id

    # Shared FQK + PQK pair.
    k_outs = evaluate_kernel_pair_fold(
        "angle_ry",
        ds.X,
        ds.y,
        outer0,
        d_target=4,
        fqk_config_id="fqk_angle_ry",
        pqk_config_id="pqk_angle_ry",
    )
    for kid in ("fqk_angle_ry", "pqk_angle_ry"):
        assert k_outs[kid].roc_auc_test > 0.90, kid
        assert np.isfinite(k_outs[kid].diagnostics["ckta"])
        assert k_outs[kid].diagnostics["kernel_erank"] >= 1.0

    # VQC 2-step symmetric parity protocol + bit-for-bit determinism.
    vqc_cfg = qmap["vqc_std_angle_he"]
    v1 = evaluate_vqc_fold(
        vqc_cfg,
        ds.X,
        ds.y,
        outer0,
        d_target=4,
        master_seed=cfg.master_seed,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        init_seed=0,
    )
    v2 = evaluate_vqc_fold(
        vqc_cfg,
        ds.X,
        ds.y,
        outer0,
        d_target=4,
        master_seed=cfg.master_seed,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        init_seed=0,
    )
    assert v1.roc_auc_test > 0.90
    assert v1.diagnostics["vqc_best_epoch"] >= vqc_cfg.vqc_min_epochs
    assert v1.diagnostics["vqc_init_grad_norm"] > 0.0
    assert np.isfinite(v1.diagnostics["vqc_init_grad_var"])
    np.testing.assert_array_equal(v1.y_score_test, v2.y_score_test)


def test_kernels_and_classical_have_zero_test_leakage() -> None:
    cfg, _, ccat, ds, splits = _load_f01_p1()
    outer0 = splits.outer_folds[0]

    # Flip test labels and verify fit diagnostics & best_inner_params remain identical.
    y_flip = ds.y.copy()
    y_flip[outer0.test_idx] = 1 - y_flip[outer0.test_idx]

    k_clean = evaluate_kernel_pair_fold(
        "zz_iqp",
        ds.X,
        ds.y,
        outer0,
        d_target=4,
        fqk_config_id="fqk_zz_iqp",
        pqk_config_id="pqk_zz_iqp",
    )
    k_flip = evaluate_kernel_pair_fold(
        "zz_iqp",
        ds.X,
        y_flip,
        outer0,
        d_target=4,
        fqk_config_id="fqk_zz_iqp",
        pqk_config_id="pqk_zz_iqp",
    )
    for kid in ("fqk_zz_iqp", "pqk_zz_iqp"):
        assert k_clean[kid].best_inner_params == k_flip[kid].best_inner_params
        diag_clean = {
            k: v for k, v in k_clean[kid].diagnostics.items() if k != "shared_statevector_time_sec"
        }
        diag_flip = {
            k: v for k, v in k_flip[kid].diagnostics.items() if k != "shared_statevector_time_sec"
        }
        assert diag_clean == diag_flip
        np.testing.assert_array_equal(k_clean[kid].y_score_test, k_flip[kid].y_score_test)

    c_cfg = ccat.models[0]  # classical_logreg
    c_clean = evaluate_classical_fold(
        c_cfg,
        ds.X,
        ds.y,
        outer0,
        d_target=4,
        master_seed=cfg.master_seed,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
    )
    c_flip = evaluate_classical_fold(
        c_cfg,
        ds.X,
        y_flip,
        outer0,
        d_target=4,
        master_seed=cfg.master_seed,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
    )
    assert c_clean.best_inner_params == c_flip.best_inner_params
    np.testing.assert_array_equal(c_clean.y_score_test, c_flip.y_score_test)
