"""Tests for meta-feature extractors (Sets A/B/C/D), pre-PCA preservation, and encodings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from qml_model_selection.benchmark.splits import build_nested_splits
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import load_synthetic_config
from qml_model_selection.features import (
    StatsInfoExtractor,
    build_extractors,
    compute_stats_info_descriptors,
    extract_meta_features_on_folds,
    extract_meta_features_on_support,
)
from qml_model_selection.features.base import ID_COLUMNS
from qml_model_selection.preprocessing import (
    MetaFeatureTransformPipeline,
    ModelTransformPipeline,
    amplitude_norm_preserving_transform,
    angle_tanh_transform,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "synthetic_v1.yaml"


def test_all_feature_sets_determinism_and_expected_counts() -> None:
    cfg = load_synthetic_config(CONFIG_PATH)
    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[0],  # P1_base_d4
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    x_std = MetaFeatureTransformPipeline().fit_transform(ds.X)
    extractors = build_extractors(["set_a", "set_b", "set_c", "set_d"])

    expected_exact = {"set_a": 22, "set_b": 32, "set_d": 40}
    for ext in extractors:
        f1 = ext.extract(x_std, ds.y, d_model=4, seed=777)
        f2 = ext.extract(x_std, ds.y, d_model=4, seed=777)
        assert list(f1.keys()) == list(f2.keys())
        for k in f1:
            v1, v2 = f1[k], f2[k]
            if np.isnan(v1):
                assert np.isnan(v2)
            elif ext.feature_set_name == "set_c" and k in {"hubs.mean", "hubs.sd"}:
                # igraph's C ARPACK hub_score() can vary by ~1e-15 (ULP-level solver jitter).
                assert np.isclose(v1, v2, rtol=1e-11, atol=1e-11)
            else:
                assert v1 == v2

        if ext.feature_set_name in expected_exact:
            assert len(f1) == expected_exact[ext.feature_set_name]
        else:
            # set_c (PyMFE intrinsic groups) produces > 80 features
            assert len(f1) > 80


def test_pre_pca_pipeline_preserves_correlations_and_effective_rank() -> None:
    """Regression test for 3rd audit: PCA + 2nd scaler destroys correlation/erank descriptors."""
    rng = np.random.default_rng(2026)
    n = 240
    # 12 strongly correlated features derived from 2 latent factors.
    z = rng.normal(size=(n, 2))
    loadings = rng.normal(size=(2, 12))
    X_corr_12 = z @ loadings + rng.normal(scale=0.15, size=(n, 12))
    y = (z[:, 0] + z[:, 1] > 0).astype(np.int64)

    # Model pipeline reduces 12 -> 4 via PCA + post-PCA StandardScaler.
    x_model_pca = ModelTransformPipeline(d_target=4).fit_transform(X_corr_12)
    pca_desc = compute_stats_info_descriptors(x_model_pca, y, d_model=4, seed=42)
    assert pca_desc["mean_abs_feature_corr"] < 0.05
    assert pca_desc["pca_effective_rank_ratio"] > 0.99

    # Meta-feature pipeline keeps all 12 standardized features WITHOUT PCA.
    x_meta_pre = MetaFeatureTransformPipeline().fit_transform(X_corr_12)
    pre_desc = compute_stats_info_descriptors(x_meta_pre, y, d_model=4, seed=42)
    assert pre_desc["mean_abs_feature_corr"] > 0.40
    assert pre_desc["pca_effective_rank_ratio"] < 0.75
    assert pre_desc["n_features_model"] == 4.0


def test_quantum_encoding_transforms_properties() -> None:
    # Angle tanh transform bounds & monotonicity under extreme outliers.
    z_ext = np.array([[-1e6, -1.0, 0.0, 1.0, 1e6]], dtype=np.float64)
    phi = angle_tanh_transform(z_ext)
    assert np.all(phi > -np.pi / 2.0 - 1e-12)
    assert np.all(phi < np.pi / 2.0 + 1e-12)
    assert np.all(np.diff(phi[0]) >= 0.0)
    assert phi[0, 0] < phi[0, 1] < phi[0, 2] < phi[0, 3] < phi[0, 4]

    # Amplitude norm-preserving transform dimensions, unit L2 norm, zero-row safety.
    z4 = np.vstack([np.zeros((1, 4)), np.ones((2, 4)) * 3.0])
    amp4, nq4 = amplitude_norm_preserving_transform(z4)
    assert nq4 == 3
    assert amp4.shape == (3, 8)
    assert np.allclose(np.linalg.norm(amp4, axis=1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(amp4))

    z8 = np.ones((3, 8)) * 0.5
    amp8, nq8 = amplitude_norm_preserving_transform(z8)
    assert nq8 == 4
    assert amp8.shape == (3, 16)
    assert np.allclose(np.linalg.norm(amp8, axis=1), 1.0, atol=1e-12)

    # Radial norm preservation on F04_concentric_shells via constant coordinate amplitude.
    cfg = load_synthetic_config(CONFIG_PATH)
    f04 = next(f for f in cfg.families if f.family_id == "F04")
    p1 = next(p for p in cfg.profiles if p.profile_id == "P1_base_d4")
    ds_f04 = generate_synthetic_dataset(f04, p1, n_samples=cfg.n_samples, seed_root=cfg.master_seed)
    # Note: on centered concentric shells, raw norms separate classes cleanly via slot d (=4).
    amp_f04, nq_f04 = amplitude_norm_preserving_transform(ds_f04.X)
    assert nq_f04 == 3
    # Higher radius -> smaller constant-term amplitude (1 / sqrt(||x||^2 + 1)).
    assert roc_auc_score(ds_f04.y, -amp_f04[:, 4]) > 0.95


def test_inference_support_extraction_matches_schema_and_determinism() -> None:
    cfg = load_synthetic_config(CONFIG_PATH)
    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[0],
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    ext = [StatsInfoExtractor()]
    splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    _, train_agg_df = extract_meta_features_on_folds(
        ds.X, ds.y, splits, ext, d_model=4, master_seed=cfg.master_seed
    )
    train_feat_cols = sorted(c for c in train_agg_df.columns if c not in ID_COLUMNS)

    res1 = extract_meta_features_on_support(
        ds.X, ds.y, ext, d_model=4, master_seed=cfg.master_seed, n_splits=5, dataset_key="k1"
    )
    res2 = extract_meta_features_on_support(
        ds.X, ds.y, ext, d_model=4, master_seed=cfg.master_seed, n_splits=5, dataset_key="k1"
    )
    # Exact schema parity between training aggregation and inference support (mean + __fold_std).
    assert sorted(res1["set_b"].keys()) == train_feat_cols
    assert list(res1["set_b"].keys()) == list(res2["set_b"].keys())
    assert len(res1["set_b"]) == 64
    assert sum(1 for k in res1["set_b"] if k.endswith("__fold_std")) == 32
    for k in res1["set_b"]:
        assert np.isfinite(res1["set_b"][k])
        assert res1["set_b"][k] == res2["set_b"][k]
