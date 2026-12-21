"""Core primitives and orchestration for synthetic dataset generation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from qml_model_selection.config import SyntheticFamilyConfig, SyntheticProfileConfig
from qml_model_selection.seeding import derive_rng


@dataclass(frozen=True)
class FamilyOutput:
    """Raw block output produced by a synthetic family generator."""

    X_block: np.ndarray
    y_clean: np.ndarray
    d_signal: int
    d_family_noise: int
    adds_global_feature_noise: bool
    family_details: dict[str, Any]


@dataclass(frozen=True)
class SyntheticDataset:
    """Complete synthetic dataset instance with full provenance metadata."""

    dataset_id: str
    family_id: str
    profile_id: str
    X: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    metadata: dict[str, Any]


FamilyGeneratorFn = Callable[
    [int, int, int, float, float, np.random.Generator],
    FamilyOutput,
]


def compute_dataset_sha256(X: np.ndarray, y: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hash over little-endian contiguous X and y."""
    hasher = hashlib.sha256()
    X_bytes = np.ascontiguousarray(X, dtype="<f8").tobytes()
    y_bytes = np.ascontiguousarray(y, dtype="<i8").tobytes()
    hasher.update(np.int64(X.shape[0]).astype("<i8").tobytes())
    hasher.update(np.int64(X.shape[1]).astype("<i8").tobytes())
    hasher.update(X_bytes)
    hasher.update(y_bytes)
    return hasher.hexdigest()


def isotropic_standardize(u: np.ndarray) -> np.ndarray:
    """Center u and divide by the global RMS scale sqrt(trace(Sigma_u) / k).

    This preserves angles, aspect ratios, and pairwise distance ratios identically.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for isotropic_standardize, got {u_arr.shape}.")
    centered = u_arr - np.mean(u_arr, axis=0, keepdims=True)
    mean_var = float(np.mean(np.var(centered, axis=0, ddof=0)))
    scale = np.sqrt(mean_var)
    if scale <= 1e-12:
        raise ValueError("Cannot isotropically standardize a near-constant array.")
    return centered / scale


def random_orthonormal_columns(
    d_block: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate a deterministic (d_block, k) matrix with orthonormal columns via QR."""
    if not (1 <= k <= d_block):
        raise ValueError(f"Require 1 <= k <= d_block, got k={k}, d_block={d_block}.")
    mat = rng.standard_normal(size=(d_block, k))
    q, r = np.linalg.qr(mat, mode="reduced")
    # Fix sign ambiguity deterministically using the sign of R's diagonal.
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    return q * signs[np.newaxis, :]


def embed_subspace(
    u: np.ndarray,
    d_block: int,
    rng: np.random.Generator,
    *,
    sigma_perp: float = 0.15,
    basis: np.ndarray | None = None,
    proj_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed intrinsic coordinates u into R^{d_block} with orthogonal complement noise.

    Returns (X_block, A) where A is the (d_block, k) orthonormal basis defining the complement.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    n_samples, k = u_arr.shape
    a_mat = random_orthonormal_columns(d_block, k, rng) if basis is None else basis
    if a_mat.shape != (d_block, k):
        raise ValueError(f"Expected basis shape {(d_block, k)}, got {a_mat.shape}.")
    m_mat = a_mat if proj_matrix is None else proj_matrix
    if m_mat.shape != (d_block, k):
        raise ValueError(f"Expected proj_matrix shape {(d_block, k)}, got {m_mat.shape}.")

    signal = u_arr @ m_mat.T
    if d_block > k and sigma_perp > 0.0:
        xi = rng.normal(loc=0.0, scale=sigma_perp, size=(n_samples, d_block))
        # Project xi onto orthogonal complement (I - A A^T).
        eps_perp = xi - (xi @ a_mat) @ a_mat.T
        return signal + eps_perp, a_mat
    return signal, a_mat


def stratified_rejection_sample(
    draw_batch_fn: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]],
    n0: int,
    n1: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 2048,
    max_batches: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw batches via rejection sampling until exactly n0 class-0 and n1 class-1 samples exist."""
    collected_0: list[np.ndarray] = []
    collected_1: list[np.ndarray] = []
    count_0 = 0
    count_1 = 0

    for _ in range(max_batches):
        if count_0 >= n0 and count_1 >= n1:
            break
        x_batch, y_batch = draw_batch_fn(batch_size, rng)
        if x_batch.shape[0] == 0:
            continue
        if count_0 < n0:
            mask0 = y_batch == 0
            if np.any(mask0):
                take0 = x_batch[mask0][: n0 - count_0]
                collected_0.append(take0)
                count_0 += int(take0.shape[0])
        if count_1 < n1:
            mask1 = y_batch == 1
            if np.any(mask1):
                take1 = x_batch[mask1][: n1 - count_1]
                collected_1.append(take1)
                count_1 += int(take1.shape[0])

    if count_0 < n0 or count_1 < n1:
        raise RuntimeError(
            f"Rejection sampling failed to reach target counts (got {count_0}/{n0}, "
            f"{count_1}/{n1}) within {max_batches} batches."
        )

    x0 = np.vstack(collected_0)
    x1 = np.vstack(collected_1)
    X = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return X, y


def _compute_class_summary(y: np.ndarray) -> tuple[dict[str, int], dict[str, float]]:
    n_total = int(y.shape[0])
    c0 = int(np.sum(y == 0))
    c1 = int(np.sum(y == 1))
    counts = {"0": c0, "1": c1}
    ratios = {"0": round(c0 / n_total, 6), "1": round(c1 / n_total, 6)}
    return counts, ratios


def generate_synthetic_dataset(
    family_cfg: SyntheticFamilyConfig,
    profile_cfg: SyntheticProfileConfig,
    *,
    n_samples: int,
    seed_root: int,
    registry: dict[str, FamilyGeneratorFn] | None = None,
) -> SyntheticDataset:
    """Generate a single synthetic dataset instance respecting v1.0.0 protocol invariants."""
    if registry is None:
        from qml_model_selection.benchmark.synthetic.families import FAMILY_REGISTRY

        registry = FAMILY_REGISTRY

    if family_cfg.family_id not in registry:
        raise KeyError(f"Unknown synthetic family_id: '{family_cfg.family_id}'.")

    dataset_id = f"{family_cfg.family_id}_{family_cfg.name}__{profile_cfg.profile_id}"
    rng = derive_rng(seed_root, "synthetic_dataset", family_cfg.family_id, profile_cfg.profile_id)

    d_total = int(profile_cfg.n_features)
    d_irrel = int(profile_cfg.d_irrel)
    d_red = int(profile_cfg.d_red)
    d_block = int(profile_cfg.d_block)

    n1_clean = int(round(n_samples * profile_cfg.clean_minority_ratio))
    n0_clean = n_samples - n1_clean
    s_sep = 1.0 if profile_cfg.separability == "medium" else 0.65
    sigma_f = float(getattr(family_cfg.noise_levels, profile_cfg.feature_noise_level))

    family_fn = registry[family_cfg.family_id]
    fam_out = family_fn(n0_clean, n1_clean, d_block, s_sep, sigma_f, rng)
    X_block = np.asarray(fam_out.X_block, dtype=np.float64)
    y_clean = np.asarray(fam_out.y_clean, dtype=np.int64)

    if X_block.shape != (n_samples, d_block):
        raise ValueError(
            f"Family '{family_cfg.family_id}' returned X_block shape {X_block.shape}, "
            f"expected {(n_samples, d_block)}."
        )
    if y_clean.shape != (n_samples,):
        raise ValueError(
            f"Family '{family_cfg.family_id}' returned y_clean shape {y_clean.shape}, "
            f"expected {(n_samples,)}."
        )

    blocks: list[np.ndarray] = [X_block]

    # Redundant linear combinations of X_block (P7).
    if d_red > 0:
        w_raw = rng.standard_normal(size=(d_block, d_red))
        col_norms = np.linalg.norm(w_raw, axis=0, keepdims=True)
        w_red = w_raw / np.where(col_norms > 1e-12, col_norms, 1.0)
        x_red = X_block @ w_red + rng.normal(loc=0.0, scale=0.10, size=(n_samples, d_red))
        blocks.append(x_red)

    # Purely irrelevant Gaussian features (P6, P7).
    if d_irrel > 0:
        x_irrel = rng.standard_normal(size=(n_samples, d_irrel))
        blocks.append(x_irrel)

    X_0 = np.hstack(blocks)
    if fam_out.adds_global_feature_noise:
        X_0 = X_0 + rng.normal(loc=0.0, scale=sigma_f, size=X_0.shape)

    # Deterministic column permutation and row shuffling.
    col_perm = rng.permutation(d_total)
    row_perm = rng.permutation(n_samples)
    X_final = np.ascontiguousarray(X_0[:, col_perm][row_perm], dtype=np.float64)
    y_clean_final = np.ascontiguousarray(y_clean[row_perm], dtype=np.int64)

    # Stratified label noise flipping exact round(eta * n_c_clean) per class.
    y_obs = y_clean_final.copy()
    eta = float(profile_cfg.label_noise)
    n_flipped_by_class = {"0": 0, "1": 0}
    if eta > 0.0:
        for cls in (0, 1):
            cls_idx = np.flatnonzero(y_clean_final == cls)
            n_flip = int(round(eta * len(cls_idx)))
            if n_flip > 0:
                chosen = rng.choice(cls_idx, size=n_flip, replace=False)
                y_obs[chosen] = 1 - cls
                n_flipped_by_class[str(cls)] = n_flip

    if not np.all(np.isfinite(X_final)):
        raise ValueError(f"Non-finite values generated in dataset '{dataset_id}'.")

    clean_counts, clean_ratios = _compute_class_summary(y_clean_final)
    obs_counts, obs_ratios = _compute_class_summary(y_obs)
    dataset_sha256 = compute_dataset_sha256(X_final, y_obs)

    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_source": "synthetic",
        "family_id": family_cfg.family_id,
        "family_name": family_cfg.name,
        "profile_id": profile_cfg.profile_id,
        "seed_root": int(seed_root),
        "n_samples": int(n_samples),
        "d_total": d_total,
        "d_block": d_block,
        "d_signal": int(fam_out.d_signal),
        "d_family_noise": int(fam_out.d_family_noise),
        "d_irrel": d_irrel,
        "d_red": d_red,
        "separability": profile_cfg.separability,
        "s_sep": s_sep,
        "feature_noise_level": profile_cfg.feature_noise_level,
        "sigma_f": sigma_f,
        "label_noise": eta,
        "adds_global_feature_noise": bool(fam_out.adds_global_feature_noise),
        "clean_class_counts": clean_counts,
        "clean_class_ratio": clean_ratios,
        "observed_class_counts": obs_counts,
        "observed_class_ratio": obs_ratios,
        "n_flipped_labels": int(n_flipped_by_class["0"] + n_flipped_by_class["1"]),
        "n_flipped_by_class": n_flipped_by_class,
        "col_permutation": [int(i) for i in col_perm],
        "dataset_sha256": dataset_sha256,
        "family_details": fam_out.family_details,
    }

    return SyntheticDataset(
        dataset_id=dataset_id,
        family_id=family_cfg.family_id,
        profile_id=profile_cfg.profile_id,
        X=X_final,
        y=y_obs,
        y_clean=y_clean_final,
        metadata=metadata,
    )
