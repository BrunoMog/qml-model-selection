"""Tests for ExperimentConfig, pilot_v1.yaml, and audit_benchmark_run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qml_model_selection.config import load_experiment_config
from qml_model_selection.runner.audit import audit_benchmark_run
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet

ROOT = Path(__file__).resolve().parents[1]


def test_pilot_v1_config_matches_spec() -> None:
    cfg = load_experiment_config(ROOT / "configs" / "experiments" / "pilot_v1.yaml")
    assert cfg.experiment_id == "pilot_v1"
    assert cfg.family_ids == ["F01", "F04", "F07", "F08"]
    assert cfg.profile_ids == ["P1_base_d4", "P2_base_d8", "P3_feat_noise_d4", "P7_hard_d8"]
    assert len(cfg.quantum_config_ids or []) == 6
    assert len(cfg.classical_config_ids or []) == 3
    assert cfg.vqc_init_seeds == [0, 1, 2]


def test_audit_benchmark_run_verifies_auc_and_projects_phase1(tmp_path: Path) -> None:
    run_dir = tmp_path / "mini_run"
    run_dir.mkdir(parents=True)

    # Create a tiny valid fold_results / predictions / summary bundle.
    preds = pd.DataFrame(
        [
            {
                "experiment_id": "mini",
                "dataset_id": "ds1",
                "subsample_variant_id": "full",
                "config_id": "fqk_zz_iqp",
                "fold_id": 0,
                "init_seed": 0,
                "sample_idx": i,
                "y_true": yt,
                "y_score": ys,
                "y_pred_default": int(ys >= 0.0),
            }
            for i, (yt, ys) in enumerate([(0, -1.0), (0, -0.5), (1, 0.8), (1, 1.2)])
        ]
        + [
            {
                "experiment_id": "mini",
                "dataset_id": "ds1",
                "subsample_variant_id": "full",
                "config_id": "vqc_std_amp_he",
                "fold_id": 0,
                "init_seed": 0,
                "sample_idx": i,
                "y_true": yt,
                "y_score": ys,
                "y_pred_default": int(ys >= 0.0),
            }
            for i, (yt, ys) in enumerate([(0, -0.4), (0, 0.1), (1, 0.2), (1, 0.9)])
        ]
    )
    folds = pd.DataFrame(
        [
            {
                "experiment_id": "mini",
                "dataset_id": "ds1",
                "subsample_variant_id": "full",
                "config_id": "fqk_zz_iqp",
                "n_features_target": 4,
                "fold_id": 0,
                "init_seed": 0,
                "status": "ok",
                "roc_auc_test": 1.0,
                "fit_time_sec": 0.2,
                "eval_time_sec": 0.05,
                "peak_rss_mb": 250.0,
                "diagnostics_json": json.dumps({"kernel_offdiag_var": 0.04}),
            },
            {
                "experiment_id": "mini",
                "dataset_id": "ds1",
                "subsample_variant_id": "full",
                "config_id": "vqc_std_amp_he",
                "n_features_target": 4,
                "fold_id": 0,
                "init_seed": 0,
                "status": "ok",
                "roc_auc_test": 1.0,
                "fit_time_sec": 1.0,
                "eval_time_sec": 0.02,
                "peak_rss_mb": 320.0,
                "diagnostics_json": json.dumps({"vqc_best_epoch": 20, "vqc_init_grad_norm": 0.3}),
            },
        ]
    )
    summary = pd.DataFrame([{"config_id": "fqk_zz_iqp"}, {"config_id": "vqc_std_amp_he"}])

    atomic_write_parquet(folds, run_dir / "fold_results.parquet")
    atomic_write_parquet(preds, run_dir / "predictions.parquet")
    atomic_write_parquet(summary, run_dir / "summary_results.parquet")
    atomic_write_json({"experiment_id": "mini"}, run_dir / "manifest.json")

    rep = audit_benchmark_run(run_dir, expected_runs=2)
    assert rep["integrity"]["all_checks_pass"] is True
    assert rep["integrity"]["max_roc_auc_recompute_err"] == 0.0
    assert rep["phase1_projection"]["peak_rss_max_mb"] == 320.0
    assert rep["phase1_projection"]["total_cpu_hours"] > 0.0
