"""Offline unit, negative, no-leakage, and end-to-end tests for real benchmarks (Phase 2)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from qml_model_selection.benchmark.real import (
    apply_zero_to_nan_cleaning,
    load_raw_real_dataset,
    prepare_real_datasets,
    stratified_subsample,
)
from qml_model_selection.benchmark.splits import build_nested_splits
from qml_model_selection.benchmark.synthetic.base import compute_dataset_sha256
from qml_model_selection.cli import app
from qml_model_selection.config import (
    RealBenchmarkConfig,
    RealDatasetSpec,
    load_experiment_config,
    load_real_config,
)
from qml_model_selection.preprocessing.transforms import (
    MetaFeatureTransformPipeline,
    ModelTransformPipeline,
)
from qml_model_selection.runner.audit import audit_benchmark_run

ROOT = Path(__file__).resolve().parents[1]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
runner = CliRunner()


def test_real_manifest_yaml_matches_v1_spec() -> None:
    cfg = load_real_config(ROOT / "configs" / "datasets" / "real_manifest.yaml")
    assert cfg.spec_version == "v1.0.0"
    assert cfg.master_seed == 20261220
    assert cfg.subsample_n == 300
    assert len(cfg.datasets) == 12

    obs = [d for d in cfg.datasets if d.external_origin_type == "observational"]
    mc = [d for d in cfg.datasets if d.external_origin_type == "monte_carlo_sim"]
    assert len(obs) == 11
    assert [d.dataset_id for d in mc] == ["magic_gamma_telescope"]

    d4 = [d for d in cfg.datasets if d.n_features_target == 4]
    d8 = [d for d in cfg.datasets if d.n_features_target == 8]
    assert len(d4) == 4
    assert len(d8) == 8

    by_id = {d.dataset_id: d for d in cfg.datasets}
    for d in cfg.datasets:
        assert d.raw_sha256 is not None and HEX64.match(d.raw_sha256), (
            f"Dataset '{d.dataset_id}' must have a pinned 64-hex raw_sha256."
        )

    assert by_id["wine_class1_vs_rest"].subsample_variants == ["full"]
    for ds_id in ("htru2_pulsar", "magic_gamma_telescope", "spambase"):
        assert by_id[ds_id].subsample_variants == ["primary", "sens_1", "sens_2"]
    assert by_id["pima_indians_diabetes"].zero_to_nan_cols == [
        "plas",
        "pres",
        "skin",
        "insu",
        "mass",
    ]

    exp_cfg = load_experiment_config(ROOT / "configs" / "experiments" / "external_real_v1.yaml")
    assert exp_cfg.experiment_id == "external_real_v1"
    assert exp_cfg.dataset_source == "real"
    assert exp_cfg.real_config_path == "configs/datasets/real_manifest.yaml"


def test_pima_zero_to_nan_cleaning_preserves_non_target_columns() -> None:
    df = pd.DataFrame(
        {
            "preg": [0, 2, 0, 5],
            "plas": [0, 120, 99, 0],
            "pres": [70, 0, 80, 72],
            "skin": [0, 20, 0, 35],
            "insu": [0, 0, 130, 90],
            "mass": [30.1, 0.0, 28.5, 33.0],
            "pedi": [0.5, 0.2, 0.8, 0.1],
            "age": [25, 33, 45, 50],
        }
    )
    cleaned = apply_zero_to_nan_cleaning(df, ["plas", "pres", "skin", "insu", "mass"])
    # Original dataframe must not be mutated.
    assert df["plas"].iloc[0] == 0
    # Non-target column `preg` keeps exact zeros.
    assert (cleaned["preg"] == [0, 2, 0, 5]).all()
    assert cleaned["plas"].isna().tolist() == [True, False, False, True]
    assert cleaned["pres"].isna().tolist() == [False, True, False, False]
    assert cleaned["skin"].isna().tolist() == [True, False, True, False]
    assert cleaned["insu"].isna().tolist() == [True, True, False, False]
    assert cleaned["mass"].isna().tolist() == [False, True, False, False]


def test_stratified_subsample_determinism_and_disjoint_variants() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1000, 6))
    y = np.array([0] * 800 + [1] * 200, dtype=np.int64)

    x1a, y1a, i1a = stratified_subsample(
        X, y, dataset_id="d", variant_id="primary", subsample_n=300, master_seed=20261220
    )
    x1b, y1b, i1b = stratified_subsample(
        X, y, dataset_id="d", variant_id="primary", subsample_n=300, master_seed=20261220
    )
    assert np.array_equal(i1a, i1b)
    assert np.array_equal(x1a, x1b)
    assert np.array_equal(y1a, y1b)
    assert np.array_equal(i1a, np.sort(i1a))
    assert abs(float(y1a.mean()) - 0.20) < 0.01

    _, _, i2 = stratified_subsample(
        X, y, dataset_id="d", variant_id="sens_1", subsample_n=300, master_seed=20261220
    )
    _, _, i3 = stratified_subsample(
        X, y, dataset_id="d", variant_id="sens_2", subsample_n=300, master_seed=20261220
    )
    assert not np.array_equal(i1a, i2)
    assert not np.array_equal(i1a, i3)
    assert not np.array_equal(i2, i3)


def test_raw_sha256_mismatch_raises() -> None:
    bad_spec = RealDatasetSpec(
        dataset_id="wine_class1_vs_rest",
        source="sklearn",
        source_id="load_wine",
        version="sklearn-1.10.0",
        license="BSD-3-Clause",
        external_origin_type="observational",
        domain="chemistry",
        n_samples_raw=178,
        n_features_raw=13,
        n_features_target=8,
        positive_label="1",
        subsample_variants=["full"],
        raw_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_raw_real_dataset(bad_spec, verify_sha=True)


def test_no_leakage_on_real_nan_constant_and_pca_pipeline() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 10))
    # Inject NaNs and one constant column.
    X[5, 1] = np.nan
    X[35, 3] = np.nan
    X[:, 2] = 3.14
    y = np.array([0] * 60 + [1] * 60, dtype=np.int64)

    sha = compute_dataset_sha256(np.where(np.isnan(X), np.nan, X), y)
    splits = build_nested_splits(
        y,
        dataset_id="syn_real_like",
        subsample_variant_id="full",
        dataset_sha256=sha,
        master_seed=20261220,
    )
    fold = splits.outer_folds[0]

    X_mut = X.copy()
    # Mutate all but the first two test rows with extreme outliers and NaNs.
    mutate_idx = fold.test_idx[2:]
    X_mut[mutate_idx, 0] = 1e6
    X_mut[mutate_idx, 1] = np.nan
    X_mut[mutate_idx, 4] = -1e6
    probe_idx = fold.test_idx[:2]

    meta_a = MetaFeatureTransformPipeline().fit_transform(X[fold.train_idx])
    meta_b = MetaFeatureTransformPipeline().fit_transform(X_mut[fold.train_idx])
    assert np.array_equal(meta_a, meta_b)

    pipe_a = ModelTransformPipeline(d_target=4)
    z_tr_a = pipe_a.fit_transform(X[fold.train_idx])
    z_probe_a = pipe_a.transform(X[probe_idx])

    pipe_b = ModelTransformPipeline(d_target=4)
    z_tr_b = pipe_b.fit_transform(X_mut[fold.train_idx])
    z_probe_b = pipe_b.transform(X_mut[probe_idx])

    assert np.array_equal(z_tr_a, z_tr_b)
    assert np.array_equal(z_probe_a, z_probe_b)
    assert 2 in pipe_a.dropped_constant_indices_
    assert pipe_a.pca_applied_ is True

    clf_a = LogisticRegression(random_state=0).fit(z_tr_a, y[fold.train_idx])
    clf_b = LogisticRegression(random_state=0).fit(z_tr_b, y[fold.train_idx])
    assert np.array_equal(clf_a.decision_function(z_probe_a), clf_b.decision_function(z_probe_b))


def test_offline_end_to_end_real_pipeline_on_sklearn_datasets(tmp_path: Path) -> None:
    real_cfg = load_real_config(ROOT / "configs" / "datasets" / "real_manifest.yaml")
    subset = [
        d
        for d in real_cfg.datasets
        if d.dataset_id in {"wine_class1_vs_rest", "breast_cancer_wisconsin"}
    ]
    sub_cfg = RealBenchmarkConfig(
        spec_version=real_cfg.spec_version,
        master_seed=real_cfg.master_seed,
        subsample_n=real_cfg.subsample_n,
        n_outer_folds=5,
        n_inner_folds=3,
        datasets=subset,
    )
    ds_dir = tmp_path / "real_cache"
    manifest, _, _ = prepare_real_datasets(sub_cfg, ds_dir, offline_only=True)
    assert manifest["n_datasets"] == 2
    assert manifest["n_unique_datasets"] == 2

    run_dir = tmp_path / "real_run"
    res_feat = runner.invoke(
        app,
        [
            "extract-features",
            "--datasets-dir",
            str(ds_dir),
            "--output-dir",
            str(run_dir),
            "--feature-sets",
            "set_a,set_b",
        ],
    )
    assert res_feat.exit_code == 0, res_feat.output
    pf_df = pd.read_parquet(run_dir / "meta_features_per_fold.parquet")
    assert len(pf_df) == 2 * 5 * 2

    exp_yaml = tmp_path / "real_smoke.yaml"
    exp_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "real_smoke",
                "spec_version": "v1.0.0",
                "dataset_source": "real",
                "datasets_dir": str(ds_dir),
                "synthetic_config_path": None,
                "real_config_path": str(ROOT / "configs" / "datasets" / "real_manifest.yaml"),
                "quantum_catalog_path": str(
                    ROOT / "configs" / "models" / "quantum_catalog_v1.yaml"
                ),
                "classical_catalog_path": str(
                    ROOT / "configs" / "models" / "classical_v1.yaml"
                ),
                "quantum_config_ids": ["fqk_angle_ry"],
                "classical_config_ids": ["classical_logreg"],
                "vqc_init_seeds": [0],
                "output_dir": str(run_dir),
            }
        ),
        encoding="utf-8",
    )
    res_run = runner.invoke(
        app,
        [
            "run-benchmark",
            "--config",
            str(exp_yaml),
            "--kernel-workers",
            "1",
            "--vqc-workers",
            "1",
            "--classical-workers",
            "1",
            "--allow-dirty",
        ],
    )
    assert res_run.exit_code == 0, res_run.output

    rep = audit_benchmark_run(run_dir, expected_runs=2 * 2 * 5)
    assert rep["integrity"]["all_checks_pass"] is True

    summary_df = pd.read_parquet(run_dir / "summary_results.parquet")
    assert len(summary_df) == 4
    assert (summary_df["profile_id"] == "real").all()
    assert (summary_df["family_id"] == summary_df["dataset_id"]).all()
    assert (summary_df["pca_var_explained_mean"] < 1.0).all()
