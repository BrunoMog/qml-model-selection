"""Scientific and geometric tests for synthetic families F01..F12 and profiles P1..P7."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import roc_auc_score

from qml_model_selection.benchmark.synthetic import (
    FAMILY_REGISTRY,
    generate_synthetic_dataset,
    isotropic_standardize,
)
from qml_model_selection.config import load_synthetic_config
from qml_model_selection.seeding import derive_rng

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "synthetic_v1.yaml"


def _load_maps():
    cfg = load_synthetic_config(CONFIG_PATH)
    fam_map = {f.family_id: f for f in cfg.families}
    prof_map = {p.profile_id: p for p in cfg.profiles}
    return cfg, fam_map, prof_map


def test_all_84_datasets_shape_finitude_and_labels() -> None:
    cfg, _, _ = _load_maps()
    count = 0
    for fam in cfg.families:
        for prof in cfg.profiles:
            ds = generate_synthetic_dataset(
                fam, prof, n_samples=cfg.n_samples, seed_root=cfg.master_seed
            )
            assert ds.X.shape == (cfg.n_samples, prof.n_features)
            assert ds.y.shape == (cfg.n_samples,)
            assert ds.y_clean.shape == (cfg.n_samples,)
            assert np.all(np.isfinite(ds.X))
            assert set(np.unique(ds.y)) == {0, 1}
            assert set(np.unique(ds.y_clean)) == {0, 1}
            count += 1
    assert count == 84


def test_exact_class_ratios_and_label_noise_flips() -> None:
    cfg, fam_map, prof_map = _load_maps()
    fam = fam_map["F01"]

    # P4: 120/120 clean, 10% stratified flips => 12 flips per class, still 120/120 observed.
    d_p4 = generate_synthetic_dataset(
        fam, prof_map["P4_label_noise_d4"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
    )
    assert d_p4.metadata["clean_class_counts"] == {"0": 120, "1": 120}
    assert d_p4.metadata["observed_class_counts"] == {"0": 120, "1": 120}
    assert d_p4.metadata["n_flipped_by_class"] == {"0": 12, "1": 12}
    assert int(np.sum(d_p4.y != d_p4.y_clean)) == 24

    # P5: 192/48 clean and observed (80/20).
    d_p5 = generate_synthetic_dataset(
        fam, prof_map["P5_imbalanced_d4"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
    )
    assert d_p5.metadata["clean_class_counts"] == {"0": 192, "1": 48}
    assert d_p5.metadata["observed_class_counts"] == {"0": 192, "1": 48}
    assert d_p5.metadata["n_flipped_labels"] == 0

    # P7: 180/60 (75/25) pre-corruption -> 9 flips on 0 + 3 flips on 1 => 174/66 (72.5/27.5).
    for fam_i in cfg.families:
        d_p7 = generate_synthetic_dataset(
            fam_i, prof_map["P7_hard_d8"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
        )
        assert d_p7.metadata["clean_class_counts"] == {"0": 180, "1": 60}
        assert d_p7.metadata["observed_class_counts"] == {"0": 174, "1": 66}
        assert d_p7.metadata["n_flipped_by_class"] == {"0": 9, "1": 3}
        assert int(np.sum(d_p7.y != d_p7.y_clean)) == 12
        assert np.isclose(d_p7.metadata["observed_class_ratio"]["0"], 0.725)
        assert np.isclose(d_p7.metadata["observed_class_ratio"]["1"], 0.275)


def test_isotropic_standardize_preserves_pairwise_distance_ratios() -> None:
    rng = derive_rng(12345, "iso_test")
    u = rng.normal(loc=[10.0, -5.0, 2.0], scale=[3.0, 0.5, 1.5], size=(50, 3))
    u_tilde = isotropic_standardize(u)

    d_orig = pdist(u)
    d_std = pdist(u_tilde)
    ratios = d_std / d_orig
    assert np.allclose(ratios, ratios[0], rtol=1e-12, atol=1e-12)
    assert np.allclose(np.mean(u_tilde, axis=0), 0.0, atol=1e-12)
    assert np.isclose(np.mean(np.var(u_tilde, axis=0, ddof=0)), 1.0, rtol=1e-12)


def test_f05_separability_survives_isotropic_standardization() -> None:
    """Regression test: s_sep=0.65 compresses spiral arms even after isotropic standardization."""
    # Generate 2D intrinsic spirals with identical radii and different s_sep via winding.
    def _intrinsic_spirals_nn_opposite_dist(s_sep: float, seed: int) -> float:
        rng = np.random.default_rng(seed)
        n = 600
        omega = (3.0 * np.pi) / s_sep
        t0 = rng.uniform(0.25, 1.0, size=n)
        t1 = rng.uniform(0.25, 1.0, size=n)
        u0 = np.column_stack([t0 * np.cos(omega * t0), t0 * np.sin(omega * t0)])
        u1 = np.column_stack([-t1 * np.cos(omega * t1), -t1 * np.sin(omega * t1)])
        u_tilde = isotropic_standardize(np.vstack([u0, u1]))
        u0_s, u1_s = u_tilde[:n], u_tilde[n:]
        dmat = cdist(u0_s, u1_s)
        return float(np.mean(np.min(dmat, axis=1)))

    dist_med = _intrinsic_spirals_nn_opposite_dist(1.0, seed=7)
    dist_low = _intrinsic_spirals_nn_opposite_dist(0.65, seed=7)
    # Tighter winding (s_sep=0.65 => ~2.31 turns) brings opposite arms significantly closer.
    assert dist_low < 0.80 * dist_med

    # Also verify metadata records distinct turns for F05 across s_sep values.
    out_med = FAMILY_REGISTRY["F05"](120, 120, 4, 1.0, 0.12, derive_rng(7, "med"))
    out_low = FAMILY_REGISTRY["F05"](120, 120, 4, 0.65, 0.12, derive_rng(7, "low"))
    assert np.isclose(out_med.family_details["turns"], 1.5)
    assert np.isclose(out_low.family_details["turns"], 1.5 / 0.65)


def test_f12_sparse_corners_decomposition_and_unrotated_noise() -> None:
    cfg, fam_map, prof_map = _load_maps()
    fam = fam_map["F12"]

    d_p1 = generate_synthetic_dataset(
        fam, prof_map["P1_base_d4"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
    )
    assert d_p1.metadata["d_block"] == 4
    assert d_p1.metadata["d_signal"] == 3
    assert d_p1.metadata["d_family_noise"] == 1

    d_p2 = generate_synthetic_dataset(
        fam, prof_map["P2_base_d8"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
    )
    assert d_p2.metadata["d_block"] == 8
    assert d_p2.metadata["d_signal"] == 3
    assert d_p2.metadata["d_family_noise"] == 5

    # Check statistical independence of the unrotated family noise columns on a larger draw.
    rng = derive_rng(99, "f12_large")
    out = FAMILY_REGISTRY["F12"](1000, 1000, 8, 1.0, 0.15, rng)
    for col_idx in range(3, 8):
        # Single-feature AUC of pure noise columns should hover near 0.50.
        auc = roc_auc_score(out.y_clean, out.X_block[:, col_idx])
        assert 0.44 <= auc <= 0.56
    # While active quadratic coordinates jointly separate y cleanly.
    h_noisy = out.X_block[:, 0] ** 2 + out.X_block[:, 1] ** 2 - out.X_block[:, 2] ** 2
    assert roc_auc_score(out.y_clean, h_noisy) > 0.96


def test_f04_concentric_shells_radial_separation() -> None:
    cfg, fam_map, prof_map = _load_maps()
    ds = generate_synthetic_dataset(
        fam_map["F04"], prof_map["P1_base_d4"], n_samples=cfg.n_samples, seed_root=cfg.master_seed
    )
    norms = np.linalg.norm(ds.X, axis=1)
    assert float(np.mean(norms[ds.y == 1])) > float(np.mean(norms[ds.y == 0])) + 0.9
    assert roc_auc_score(ds.y, norms) > 0.98


def test_f10_low_rank_manifold_singular_value_concentration() -> None:
    cfg, fam_map, prof_map = _load_maps()
    for profile_id in ("P1_base_d4", "P2_base_d8"):
        ds = generate_synthetic_dataset(
            fam_map["F10"],
            prof_map[profile_id],
            n_samples=cfg.n_samples,
            seed_root=cfg.master_seed,
        )
        xc = ds.X - np.mean(ds.X, axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(xc, full_matrices=False)
        explained = (svals**2) / np.sum(svals**2)
        min_var = 0.85 if profile_id == "P1_base_d4" else 0.75
        assert float(np.sum(explained[:2])) > min_var
