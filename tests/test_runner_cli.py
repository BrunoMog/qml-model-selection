"""Tests for ExperimentConfig, pilot_v1.yaml, and audit_benchmark_run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from typer.testing import CliRunner

from qml_model_selection.cli import app
from qml_model_selection.config import load_experiment_config
from qml_model_selection.runner.audit import audit_benchmark_run
from qml_model_selection.runner.jobs import canonical_job_key
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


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
    summary = pd.DataFrame(
        [
            {"config_id": "fqk_zz_iqp", "is_complete": True},
            {"config_id": "vqc_std_amp_he", "is_complete": True},
        ]
    )
    expected_keys = [
        canonical_job_key("mini", "ds1", "full", "fqk_zz_iqp", 0, 0),
        canonical_job_key("mini", "ds1", "full", "vqc_std_amp_he", 0, 0),
    ]

    atomic_write_parquet(folds, run_dir / "fold_results.parquet")
    atomic_write_parquet(preds, run_dir / "predictions.parquet")
    atomic_write_parquet(summary, run_dir / "summary_results.parquet")
    atomic_write_json(
        {
            "experiment_id": "mini",
            "expected_runs": 2,
            "expected_job_keys": expected_keys,
        },
        run_dir / "manifest.json",
    )

    rep = audit_benchmark_run(run_dir, expected_runs=2)
    assert rep["integrity"]["all_checks_pass"] is True
    assert rep["integrity"]["non_empty_ok"] is True
    assert rep["integrity"]["coverage_ok"] is True
    assert rep["integrity"]["summary_complete_ok"] is True
    assert rep["integrity"]["max_roc_auc_recompute_err"] == 0.0
    assert rep["phase1_projection"]["peak_rss_max_mb"] == 320.0
    assert rep["phase1_projection"]["total_cpu_hours"] > 0.0
    assert (
        rep["phase1_projection"]["conservative_max_cpu_hours"]
        >= rep["phase1_projection"]["total_cpu_hours"]
    )


def test_audit_rejects_empty_run_even_without_expected_runs(tmp_path: Path) -> None:
    """Negative test (P1-3a): an empty benchmark run MUST never pass audit."""
    run_dir = tmp_path / "empty_run"
    run_dir.mkdir(parents=True)
    atomic_write_parquet(pd.DataFrame(), run_dir / "fold_results.parquet")
    atomic_write_parquet(pd.DataFrame(), run_dir / "predictions.parquet")
    atomic_write_parquet(pd.DataFrame(), run_dir / "summary_results.parquet")
    atomic_write_json({"experiment_id": "empty"}, run_dir / "manifest.json")

    rep = audit_benchmark_run(run_dir)
    assert rep["integrity"]["all_checks_pass"] is False
    assert rep["integrity"]["non_empty_ok"] is False
    assert rep["integrity"]["count_matches_expected"] is False
    assert rep["integrity"]["coverage_ok"] is False
    assert rep["integrity"]["summary_complete_ok"] is False
    assert rep["integrity"]["roc_auc_recompute_ok"] is False


def test_audit_rejects_missing_extra_duplicate_keys_and_incomplete_summary(tmp_path: Path) -> None:
    """Negative test (P1-3b): key mismatches, duplicates, or incomplete summary fail audit."""
    def _write_case(
        case_dir: Path,
        rows: list[dict],
        preds_rows: list[dict],
        summary_rows: list[dict],
        expected_keys: list[str],
    ) -> dict:
        case_dir.mkdir(parents=True)
        atomic_write_parquet(pd.DataFrame(rows), case_dir / "fold_results.parquet")
        atomic_write_parquet(pd.DataFrame(preds_rows), case_dir / "predictions.parquet")
        atomic_write_parquet(pd.DataFrame(summary_rows), case_dir / "summary_results.parquet")
        atomic_write_json(
            {
                "experiment_id": "mini",
                "expected_runs": len(expected_keys),
                "expected_job_keys": expected_keys,
            },
            case_dir / "manifest.json",
        )
        return audit_benchmark_run(case_dir)

    base_row = {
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
    }
    base_preds = [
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
        for i, (yt, ys) in enumerate([(0, -1.0), (1, 1.0)])
    ]
    k0 = canonical_job_key("mini", "ds1", "full", "fqk_zz_iqp", 0, 0)
    k1 = canonical_job_key("mini", "ds1", "full", "fqk_zz_iqp", 1, 0)

    # 1. Missing key.
    r_miss = _write_case(
        tmp_path / "missing",
        [base_row],
        base_preds,
        [{"config_id": "fqk_zz_iqp", "is_complete": True}],
        [k0, k1],
    )
    assert r_miss["integrity"]["all_checks_pass"] is False
    assert r_miss["integrity"]["n_missing_keys"] == 1

    # 2. Extra unexpected key.
    r_extra = _write_case(
        tmp_path / "extra",
        [base_row],
        base_preds,
        [{"config_id": "fqk_zz_iqp", "is_complete": True}],
        [k1],
    )
    assert r_extra["integrity"]["all_checks_pass"] is False
    assert r_extra["integrity"]["n_unexpected_keys"] == 1

    # 3. Duplicate key.
    r_dup = _write_case(
        tmp_path / "dup",
        [base_row, base_row],
        base_preds,
        [{"config_id": "fqk_zz_iqp", "is_complete": True}],
        [k0],
    )
    assert r_dup["integrity"]["all_checks_pass"] is False
    assert r_dup["integrity"]["n_duplicate_keys"] == 1

    # 4. Incomplete summary flag.
    r_inc = _write_case(
        tmp_path / "incomplete",
        [base_row],
        base_preds,
        [{"config_id": "fqk_zz_iqp", "is_complete": False}],
        [k0],
    )
    assert r_inc["integrity"]["all_checks_pass"] is False
    assert r_inc["integrity"]["summary_complete_ok"] is False


def test_cli_run_benchmark_rejects_unknown_ids_and_invalid_real_configs(tmp_path: Path) -> None:
    """Negative test (P1-3c + P2-4): CLI rejects unknown IDs and invalid real configs."""
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    atomic_write_json(
        {
            "master_seed": 20261220,
            "datasets": {
                "F01_linear_gaussian__P1_base_d4": {
                    "subsample_variant_id": "full",
                    "dataset_source": "synthetic",
                    "family_id": "F01",
                    "profile_id": "P1_base_d4",
                    "d_total": 4,
                    "dataset_sha256": "a" * 64,
                    "path": "datasets/d.npz",
                }
            },
        },
        ds_dir / "synthetic_manifest.json",
    )
    atomic_write_json({}, ds_dir / "splits_manifest.json")

    real_dir = tmp_path / "real_ds"
    real_dir.mkdir()
    atomic_write_json(
        {
            "master_seed": 20261220,
            "datasets": {
                "wine_class1_vs_rest__full": {
                    "dataset_id": "wine_class1_vs_rest",
                    "subsample_variant_id": "full",
                    "dataset_source": "real",
                    "family_id": "wine_class1_vs_rest",
                    "profile_id": "real",
                    "external_origin_type": "observational",
                    "n_features_raw": 13,
                    "n_features_target": 8,
                    "dataset_sha256": "b" * 64,
                    "path": "datasets/wine_class1_vs_rest__full.npz",
                }
            },
        },
        real_dir / "real_prepared_manifest.json",
    )
    atomic_write_json({}, real_dir / "splits_manifest.json")

    def _run_cfg(overrides: dict, *, idx: int):
        cfg_dict = {
            "experiment_id": "neg_cli",
            "spec_version": "v1.0.0",
            "dataset_source": "synthetic",
            "datasets_dir": str(ds_dir),
            "synthetic_config_path": str(ROOT / "configs" / "datasets" / "synthetic_v1.yaml"),
            "quantum_catalog_path": str(ROOT / "configs" / "models" / "quantum_catalog_v1.yaml"),
            "classical_catalog_path": str(ROOT / "configs" / "models" / "classical_v1.yaml"),
            "family_ids": ["F01"],
            "profile_ids": ["P1_base_d4"],
            "quantum_config_ids": ["fqk_zz_iqp"],
            "classical_config_ids": ["classical_logreg"],
            "vqc_init_seeds": [0],
            "output_dir": str(tmp_path / f"out_{idx}"),
        }
        cfg_dict.update(overrides)
        cfg_path = tmp_path / f"cfg_{idx}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
        return runner.invoke(
            app, ["run-benchmark", "--config", str(cfg_path), "--allow-dirty"]
        )

    def _flat(text: str) -> str:
        return " ".join(text.replace("│", " ").split())

    # Real source without real_prepared_manifest.json fails clearly.
    res_real_missing = _run_cfg({"dataset_source": "real"}, idx=0)
    assert res_real_missing.exit_code != 0
    assert "prepare-real" in _flat(res_real_missing.output)

    # Disallowed synthetic filters on real source.
    res_real_fam = _run_cfg(
        {"dataset_source": "real", "datasets_dir": str(real_dir)},
        idx=1,
    )
    assert res_real_fam.exit_code != 0
    assert "not allowed for dataset_source='real'" in _flat(res_real_fam.output)

    # Unknown dataset_ids and subsample_variant_ids on real source.
    res_real_bad_ds = _run_cfg(
        {
            "dataset_source": "real",
            "datasets_dir": str(real_dir),
            "family_ids": None,
            "profile_ids": None,
            "dataset_ids": ["unknown_ds"],
        },
        idx=2,
    )
    assert res_real_bad_ds.exit_code != 0
    assert "Unknown dataset_ids" in _flat(res_real_bad_ds.output)

    res_real_bad_var = _run_cfg(
        {
            "dataset_source": "real",
            "datasets_dir": str(real_dir),
            "family_ids": None,
            "profile_ids": None,
            "subsample_variant_ids": ["sens_99"],
        },
        idx=3,
    )
    assert res_real_bad_var.exit_code != 0
    assert "Unknown subsample_variant_ids" in _flat(res_real_bad_var.output)

    res_bad_q = _run_cfg({"quantum_config_ids": ["fqk_nonexistent"]}, idx=4)
    assert res_bad_q.exit_code != 0
    assert "Unknown quantum_config_ids" in _flat(res_bad_q.output)

    res_bad_f = _run_cfg({"family_ids": ["F99"]}, idx=5)
    assert res_bad_f.exit_code != 0
    assert "Unknown family_ids" in _flat(res_bad_f.output)
