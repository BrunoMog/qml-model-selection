"""Two-level no-data-leakage audits for transforms, meta-features, and sanitizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qml_model_selection.benchmark.splits import build_nested_splits
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import load_synthetic_config
from qml_model_selection.features import (
    MetaFeatureSanitizer,
    build_extractors,
    extract_meta_features_on_folds,
)
from qml_model_selection.preprocessing import (
    MetaFeatureTransformPipeline,
    ModelTransformPipeline,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "synthetic_v1.yaml"


def _make_sample_and_splits():
    cfg = load_synthetic_config(CONFIG_PATH)
    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[1],  # P2_base_d8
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
    return cfg, ds, splits


def test_transform_pipelines_two_level_zero_leakage() -> None:
    _, ds, splits = _make_sample_and_splits()
    outer = splits.outer_folds[0]
    inner = outer.inner_folds[0]

    # Add an extra correlated block (d=12) so ModelTransformPipeline(4) triggers PCA.
    rng = np.random.default_rng(123)
    X_full = np.hstack([ds.X, ds.X[:, :4] * 1.5 + rng.normal(0.0, 0.1, size=(len(ds.X), 4))])
    X_corrupt = X_full.copy()
    X_corrupt[outer.test_idx] = 1e9
    X_corrupt[outer.test_idx[0], 0] = np.nan

    # Outer level: MetaFeatureTransformPipeline.
    mp_clean = MetaFeatureTransformPipeline().fit(X_full[outer.train_idx])
    mp_corr = MetaFeatureTransformPipeline().fit(X_corrupt[outer.train_idx])
    np.testing.assert_array_equal(
        mp_clean.transform(X_full[outer.train_idx]),
        mp_corr.transform(X_corrupt[outer.train_idx]),
    )

    # Outer level: ModelTransformPipeline WITH PCA.
    mod_clean = ModelTransformPipeline(d_target=4).fit(X_full[outer.train_idx])
    mod_corr = ModelTransformPipeline(d_target=4).fit(X_corrupt[outer.train_idx])
    assert mod_clean.pca_applied_ is True
    np.testing.assert_array_equal(
        mod_clean.transform(X_full[outer.train_idx]),
        mod_corr.transform(X_corrupt[outer.train_idx]),
    )

    # Outer level: ModelTransformPipeline WITHOUT PCA (exact d_target).
    mod_no_pca_clean = ModelTransformPipeline(d_target=8).fit(ds.X[outer.train_idx])
    X_ds_corrupt = ds.X.copy()
    X_ds_corrupt[outer.test_idx] = -1e9
    mod_no_pca_corr = ModelTransformPipeline(d_target=8).fit(X_ds_corrupt[outer.train_idx])
    assert mod_no_pca_clean.pca_applied_ is False
    np.testing.assert_array_equal(
        mod_no_pca_clean.transform(ds.X[outer.train_idx]),
        mod_no_pca_corr.transform(X_ds_corrupt[outer.train_idx]),
    )

    # Inner level: corrupt inner validation fold and outer test fold.
    X_inner_corrupt = X_full.copy()
    X_inner_corrupt[inner.val_idx] = -1e9
    X_inner_corrupt[outer.test_idx] = np.nan
    im_clean = ModelTransformPipeline(d_target=4).fit(X_full[inner.train_idx])
    im_corr = ModelTransformPipeline(d_target=4).fit(X_inner_corrupt[inner.train_idx])
    np.testing.assert_array_equal(
        im_clean.transform(X_full[inner.train_idx]),
        im_corr.transform(X_inner_corrupt[inner.train_idx]),
    )
    assert im_clean.pca_var_explained_ == im_corr.pca_var_explained_


def test_meta_feature_extraction_ignores_test_fold_completely() -> None:
    cfg, ds, splits = _make_sample_and_splits()
    extractors = build_extractors(["set_a", "set_b", "set_c", "set_d"])

    # Corrupt ONLY fold 0's test set (both features and labels).
    outer0 = splits.outer_folds[0]
    X_mod = ds.X.copy()
    y_mod = ds.y.copy()
    X_mod[outer0.test_idx] = 1e9
    y_mod[outer0.test_idx] = 1 - y_mod[outer0.test_idx]

    pf_clean, _ = extract_meta_features_on_folds(
        ds.X, ds.y, splits, extractors, d_model=8, master_seed=cfg.master_seed
    )
    pf_mod, _ = extract_meta_features_on_folds(
        X_mod, y_mod, splits, extractors, d_model=8, master_seed=cfg.master_seed
    )

    # Fold 0 must be bit-identical across all deterministic columns; only igraph's
    # ARPACK hub_score() (hubs.mean / hubs.sd in set_c) may vary at ~1e-15 ULP scale.
    f0_clean = pf_clean[pf_clean["fold_id"] == 0].reset_index(drop=True)
    f0_mod = pf_mod[pf_mod["fold_id"] == 0].reset_index(drop=True)
    jitter_cols = [c for c in ("hubs.mean", "hubs.sd") if c in f0_clean.columns]
    pd.testing.assert_frame_equal(
        f0_clean.drop(columns=jitter_cols),
        f0_mod.drop(columns=jitter_cols),
        check_exact=True,
    )
    for col in jitter_cols:
        np.testing.assert_allclose(
            f0_clean[col].to_numpy(dtype=np.float64),
            f0_mod[col].to_numpy(dtype=np.float64),
            rtol=1e-11,
            atol=1e-11,
            equal_nan=True,
        )


def test_meta_feature_sanitizer_fits_only_on_train() -> None:
    df_train = pd.DataFrame(
        {
            "ok_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
            "const_feat": [2.0, 2.0, 2.0, 2.0, 2.0],
            "high_nan_feat": [np.nan, np.nan, 1.0, 2.0, 3.0],  # 40% NaN > 20%
            "one_nan_feat": [1.0, np.nan, 3.0, 5.0, 7.0],  # 20% NaN <= 20%, median=4.0
        }
    )
    df_test_clean = pd.DataFrame(
        {
            "ok_feat": [10.0, np.nan],
            "const_feat": [999.0, 1000.0],
            "high_nan_feat": [1.0, 2.0],
            "one_nan_feat": [np.inf, 9.0],
        }
    )
    san = MetaFeatureSanitizer(max_nan_frac=0.20, var_threshold=1e-12).fit(
        df_train, list(df_train.columns)
    )
    assert san.kept_columns_ == ["ok_feat", "one_nan_feat"]
    assert san.dropped_constant_columns_ == ["const_feat"]
    assert san.dropped_nan_columns_ == ["high_nan_feat"]
    assert san.medians_["ok_feat"] == 3.0
    assert san.medians_["one_nan_feat"] == 4.0

    transformed = san.transform(df_test_clean)
    assert list(transformed.columns) == ["ok_feat", "one_nan_feat"]
    assert transformed["ok_feat"].tolist() == [10.0, 3.0]
    assert transformed["one_nan_feat"].tolist() == [4.0, 9.0]
