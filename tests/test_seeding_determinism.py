"""Tests for deterministic seeding, config guards, and nested CV split invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from qml_model_selection.benchmark.splits import (
    build_nested_splits,
    load_splits_manifest,
    save_splits_manifest,
)
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import SyntheticBenchmarkConfig, load_synthetic_config
from qml_model_selection.seeding import derive_int_seed, derive_rng, derive_seed_sequence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "synthetic_v1.yaml"


def test_seed_derivation_is_deterministic_and_key_sensitive() -> None:
    s1 = derive_seed_sequence(20261220, "F01", "P1_base_d4")
    s2 = derive_seed_sequence(20261220, "F01", "P1_base_d4")
    s3 = derive_seed_sequence(20261220, "F01", "P2_base_d8")
    s4 = derive_seed_sequence(20260101, "F01", "P1_base_d4")

    assert s1.entropy == s2.entropy
    assert s1.entropy != s3.entropy
    assert s1.entropy != s4.entropy

    r1 = derive_rng(20261220, "demo", 0).standard_normal(10)
    r2 = derive_rng(20261220, "demo", 0).standard_normal(10)
    np.testing.assert_array_equal(r1, r2)

    i1 = derive_int_seed(20261220, "split", "ds")
    i2 = derive_int_seed(20261220, "split", "ds")
    assert i1 == i2
    assert 0 <= i1 <= 0x7FFFFFFF


def test_config_enforces_disjoint_calibration_and_master_seed() -> None:
    cfg = load_synthetic_config(CONFIG_PATH)
    assert cfg.calibration_seed != cfg.master_seed
    assert len(cfg.families) == 12
    assert len(cfg.profiles) == 7

    bad = cfg.model_dump()
    bad["calibration_seed"] = bad["master_seed"]
    with pytest.raises(ValidationError, match="calibration_seed"):
        SyntheticBenchmarkConfig.model_validate(bad)


def test_all_84_synthetic_datasets_are_bit_reproducible() -> None:
    cfg = load_synthetic_config(CONFIG_PATH)
    for fam in cfg.families:
        for prof in cfg.profiles:
            d1 = generate_synthetic_dataset(
                fam, prof, n_samples=cfg.n_samples, seed_root=cfg.master_seed
            )
            d2 = generate_synthetic_dataset(
                fam, prof, n_samples=cfg.n_samples, seed_root=cfg.master_seed
            )
            np.testing.assert_array_equal(d1.X, d2.X)
            np.testing.assert_array_equal(d1.y, d2.y)
            np.testing.assert_array_equal(d1.y_clean, d2.y_clean)
            assert d1.metadata["dataset_sha256"] == d2.metadata["dataset_sha256"]

            # Calibration seed must produce a distinct dataset.
            d_cal = generate_synthetic_dataset(
                fam, prof, n_samples=cfg.n_samples, seed_root=cfg.calibration_seed
            )
            assert d1.metadata["dataset_sha256"] != d_cal.metadata["dataset_sha256"]


def test_nested_splits_invariants_and_atomic_roundtrip(tmp_path: Path) -> None:
    cfg = load_synthetic_config(CONFIG_PATH)
    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[6],  # P7_hard_d8 (174/66 imbalanced)
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    splits_a = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    splits_b = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    assert splits_a.to_dict() == splits_b.to_dict()
    assert splits_a.split_id(0) == splits_b.split_id(0)
    assert splits_a.split_id(0) != splits_a.split_id(1)

    for fold in splits_a.outer_folds:
        assert set(fold.train_idx).isdisjoint(fold.test_idx)
        for inner in fold.inner_folds:
            assert set(inner.train_idx).isdisjoint(inner.val_idx)
            assert set(inner.train_idx).issubset(fold.train_idx)
            assert set(inner.val_idx).issubset(fold.train_idx)

        # Verify stratification keeps minority counts within +/-1 across outer folds.
        pos_ratio_fold = float(np.mean(ds.y[fold.test_idx] == 1))
        pos_ratio_all = float(np.mean(ds.y == 1))
        assert abs(pos_ratio_fold - pos_ratio_all) <= 0.03

    manifest_path = tmp_path / "splits_manifest.json"
    save_splits_manifest({f"{ds.dataset_id}__full": splits_a}, manifest_path)
    loaded = load_splits_manifest(manifest_path)
    assert loaded[f"{ds.dataset_id}__full"].to_dict() == splits_a.to_dict()
