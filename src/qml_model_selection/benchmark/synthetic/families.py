"""Explicit mathematical implementations of synthetic families F01..F12 (v1.0.0)."""

from __future__ import annotations

import numpy as np

from qml_model_selection.benchmark.synthetic.base import (
    FamilyGeneratorFn,
    FamilyOutput,
    embed_subspace,
    isotropic_standardize,
    random_orthonormal_columns,
    stratified_rejection_sample,
)


def _balanced_counts(total: int, n_groups: int) -> list[int]:
    base, rem = divmod(total, n_groups)
    return [base + (1 if i < rem else 0) for i in range(n_groups)]


def _generate_f01_linear_gaussian(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,
    rng: np.random.Generator,
) -> FamilyOutput:
    """F01: Two isotropic Gaussians separated along a random unit vector w."""
    g = rng.standard_normal(size=d_block)
    w = g / np.linalg.norm(g)
    mu = 1.1 * s_sep
    x0 = rng.normal(loc=-mu * w, scale=sigma_f, size=(n0, d_block))
    x1 = rng.normal(loc=+mu * w, scale=sigma_f, size=(n1, d_block))
    X = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return FamilyOutput(
        X_block=X,
        y_clean=y,
        d_signal=d_block,
        d_family_noise=0,
        adds_global_feature_noise=False,
        family_details={"mu": mu},
    )


def _generate_f02_multimodal_blobs(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,
    rng: np.random.Generator,
) -> FamilyOutput:
    """F02: 3 Gaussian sub-clusters per class with enforced inter-class centroid separation."""
    n_clusters_per_class = 3
    centroid_std = 2.2 * s_sep
    min_inter_dist = 2.5 * s_sep

    centers_0 = rng.normal(loc=0.0, scale=centroid_std, size=(n_clusters_per_class, d_block))
    centers_1_list: list[np.ndarray] = []
    for _ in range(5000):
        if len(centers_1_list) == n_clusters_per_class:
            break
        cand = rng.normal(loc=0.0, scale=centroid_std, size=d_block)
        dists = np.linalg.norm(centers_0 - cand[np.newaxis, :], axis=1)
        if np.all(dists >= min_inter_dist):
            centers_1_list.append(cand)
    if len(centers_1_list) < n_clusters_per_class:
        raise RuntimeError("Failed to sample separated centroids for F02_multimodal_blobs.")
    centers_1 = np.vstack(centers_1_list)

    parts_0 = [
        rng.normal(loc=centers_0[i], scale=sigma_f, size=(cnt, d_block))
        for i, cnt in enumerate(_balanced_counts(n0, n_clusters_per_class))
    ]
    parts_1 = [
        rng.normal(loc=centers_1[i], scale=sigma_f, size=(cnt, d_block))
        for i, cnt in enumerate(_balanced_counts(n1, n_clusters_per_class))
    ]
    X = np.vstack([*parts_0, *parts_1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return FamilyOutput(
        X_block=X,
        y_clean=y,
        d_signal=d_block,
        d_family_noise=0,
        adds_global_feature_noise=False,
        family_details={
            "n_clusters_per_class": n_clusters_per_class,
            "centroid_std": centroid_std,
            "min_inter_dist": min_inter_dist,
        },
    )


def _generate_f03_moons_embedded(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F03: Two 2D half-moons with isotropic standardization embedded into R^{d_block}."""
    theta0 = rng.uniform(0.0, np.pi, size=n0)
    theta1 = rng.uniform(0.0, np.pi, size=n1)
    u0 = np.column_stack([np.cos(theta0), np.sin(theta0)])
    u1 = np.column_stack([1.0 - np.cos(theta1), 1.0 - np.sin(theta1) - 0.5 * s_sep])
    u = np.vstack([u0, u1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    u_tilde = isotropic_standardize(u)
    X_block, _ = embed_subspace(u_tilde, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"sigma_perp": 0.15},
    )


def _generate_f04_concentric_shells(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,
    rng: np.random.Generator,
) -> FamilyOutput:
    """F04: Concentric hyperspherical shells in R^{d_block} with radial noise sigma_f."""
    r0_mean = 1.0
    r1_mean = 1.0 + 1.2 * s_sep
    g0 = rng.standard_normal(size=(n0, d_block))
    v0 = g0 / np.linalg.norm(g0, axis=1, keepdims=True)
    r0 = np.maximum(0.1, rng.normal(loc=r0_mean, scale=sigma_f, size=(n0, 1)))

    g1 = rng.standard_normal(size=(n1, d_block))
    v1 = g1 / np.linalg.norm(g1, axis=1, keepdims=True)
    r1 = np.maximum(0.1, rng.normal(loc=r1_mean, scale=sigma_f, size=(n1, 1)))

    X = np.vstack([r0 * v0, r1 * v1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return FamilyOutput(
        X_block=X,
        y_clean=y,
        d_signal=d_block,
        d_family_noise=0,
        adds_global_feature_noise=False,
        family_details={"r0_mean": r0_mean, "r1_mean": r1_mean},
    )


def _generate_f05_intertwined_spirals(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F05: Intertwined Archimedes spirals where s_sep controls angular winding."""
    omega = (3.0 * np.pi) / s_sep
    t0 = rng.uniform(0.25, 1.0, size=n0)
    t1 = rng.uniform(0.25, 1.0, size=n1)
    a0 = omega * t0
    a1 = omega * t1
    u0 = np.column_stack([t0 * np.cos(a0), t0 * np.sin(a0)])
    u1 = np.column_stack([-t1 * np.cos(a1), -t1 * np.sin(a1)])
    u = np.vstack([u0, u1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    u_tilde = isotropic_standardize(u)
    X_block, _ = embed_subspace(u_tilde, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"omega": omega, "turns": 1.5 / s_sep, "sigma_perp": 0.15},
    )


def _generate_f06_generalized_xor(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F06: 4 Gaussian corners on (+-m, +-m) with XOR labels embedded into R^{d_block}."""
    m = 1.0 * s_sep
    corner_std = 0.25
    verts_0 = np.array([[-m, -m], [+m, +m]], dtype=np.float64)
    verts_1 = np.array([[-m, +m], [+m, -m]], dtype=np.float64)
    parts_0 = [
        rng.normal(loc=verts_0[i], scale=corner_std, size=(cnt, 2))
        for i, cnt in enumerate(_balanced_counts(n0, 2))
    ]
    parts_1 = [
        rng.normal(loc=verts_1[i], scale=corner_std, size=(cnt, 2))
        for i, cnt in enumerate(_balanced_counts(n1, 2))
    ]
    u = np.vstack([*parts_0, *parts_1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    X_block, _ = embed_subspace(u, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"m": m, "corner_std": corner_std, "sigma_perp": 0.15},
    )


def _generate_f07_checkerboard_periodic(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F07: 3x3 periodic checkerboard on [0, 3]^2 with exclusion margin around {1, 2}."""
    delta = 0.10 * s_sep

    def _draw_batch(bs: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pts = g.uniform(0.0, 3.0, size=(bs, 2))
        dist1 = np.abs(pts - 1.0)
        dist2 = np.abs(pts - 2.0)
        valid = np.all((dist1 >= delta) & (dist2 >= delta), axis=1)
        pts = pts[valid]
        y_b = (np.floor(pts[:, 0]).astype(np.int64) + np.floor(pts[:, 1]).astype(np.int64)) % 2
        return pts, y_b

    u0, y = stratified_rejection_sample(_draw_batch, n0, n1, rng)
    u_tilde = isotropic_standardize(u0)
    X_block, _ = embed_subspace(u_tilde, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"margin_delta": delta, "sigma_perp": 0.15},
    )


def _generate_f08_multiplicative_parity(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F08: 4D multiplicative parity sign(prod u_j) with axial exclusion margin."""
    delta = 0.25 * s_sep

    def _draw_batch(bs: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pts = g.standard_normal(size=(bs, 4))
        valid = np.all(np.abs(pts) >= delta, axis=1)
        pts = pts[valid]
        prod = np.prod(pts, axis=1)
        y_b = (prod > 0.0).astype(np.int64)
        return pts, y_b

    u, y = stratified_rejection_sample(_draw_batch, n0, n1, rng)
    X_block, _ = embed_subspace(u, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=4,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"margin_delta": delta, "sigma_perp": 0.15},
    )


def _generate_f09_sinusoidal_boundary(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F09: Sinusoidal boundary u2 > sin(2*u1) with vertical margin."""
    delta = 0.20 * s_sep

    def _draw_batch(bs: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        u1 = g.uniform(-np.pi, np.pi, size=bs)
        u2 = g.uniform(-2.0, 2.0, size=bs)
        diff = u2 - np.sin(2.0 * u1)
        valid = np.abs(diff) >= delta
        pts = np.column_stack([u1[valid], u2[valid]])
        y_b = (diff[valid] > 0.0).astype(np.int64)
        return pts, y_b

    u, y = stratified_rejection_sample(_draw_batch, n0, n1, rng)
    u_tilde = isotropic_standardize(u)
    X_block, _ = embed_subspace(u_tilde, d_block, rng, sigma_perp=0.15)
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"margin_delta": delta, "sigma_perp": 0.15},
    )


def _generate_f10_low_rank_manifold(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F10: Narrow quadratic 2D manifold projected via correlated rank-2 matrix M."""
    t0 = rng.uniform(-2.0, 2.0, size=n0)
    t1 = rng.uniform(-2.0, 2.0, size=n1)
    offset = 0.7 * s_sep
    u0 = np.column_stack([t0, 0.5 * (t0**2) - offset])
    u1 = np.column_stack([t1, 0.5 * (t1**2) + offset])
    u = np.vstack([u0, u1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    u_tilde = isotropic_standardize(u)

    basis = random_orthonormal_columns(d_block, 2, rng)
    a1 = basis[:, 0]
    a2 = basis[:, 1]
    col2 = a2 + 0.8 * a1
    col2 = col2 / np.linalg.norm(col2)
    m_mat = np.column_stack([a1, col2])

    X_block, _ = embed_subspace(
        u_tilde, d_block, rng, sigma_perp=0.05, basis=basis, proj_matrix=m_mat
    )
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=2,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"offset": offset, "collinearity": 0.8, "sigma_perp": 0.05},
    )


def _generate_f11_anisotropic_gaussians(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,  # noqa: ARG001 - noise added globally
    rng: np.random.Generator,
) -> FamilyOutput:
    """F11: Two Gaussians with distinct rotated covariances (condition number kappa=50)."""
    q0 = random_orthonormal_columns(d_block, d_block, rng)
    q1 = random_orthonormal_columns(d_block, d_block, rng)
    eigs = np.geomspace(1.0, 0.02, num=d_block)
    sqrt_eigs = np.sqrt(eigs)

    g_m = rng.standard_normal(size=d_block)
    m_vec = (0.6 * s_sep) * (g_m / np.linalg.norm(g_m))

    z0 = rng.standard_normal(size=(n0, d_block)) * sqrt_eigs[np.newaxis, :]
    z1 = rng.standard_normal(size=(n1, d_block)) * sqrt_eigs[np.newaxis, :]
    x0 = -m_vec[np.newaxis, :] + z0 @ q0.T
    x1 = +m_vec[np.newaxis, :] + z1 @ q1.T
    X_block = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=d_block,
        d_family_noise=0,
        adds_global_feature_noise=True,
        family_details={"kappa": 50.0, "mean_norm": 0.6 * s_sep},
    )


def _generate_f12_sparse_corners(
    n0: int,
    n1: int,
    d_block: int,
    s_sep: float,
    sigma_f: float,
    rng: np.random.Generator,
) -> FamilyOutput:
    """F12: Sparse quadratic rule on 3 coordinates; remaining d_block - 3 are unrotated noise."""
    tau = 0.70
    delta = 0.25 * s_sep

    def _draw_batch(bs: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pts = g.standard_normal(size=(bs, 3))
        h_val = pts[:, 0] ** 2 + pts[:, 1] ** 2 - pts[:, 2] ** 2
        valid = np.abs(h_val - tau) >= delta
        pts = pts[valid]
        y_b = (h_val[valid] > tau).astype(np.int64)
        return pts, y_b

    u_active, y = stratified_rejection_sample(_draw_batch, n0, n1, rng)
    # Apply feature noise ONLY to the 3 active coordinates (no rotation).
    u_active_noisy = u_active + rng.normal(loc=0.0, scale=sigma_f, size=u_active.shape)

    d_family_noise = d_block - 3
    if d_family_noise > 0:
        x_noise = rng.standard_normal(size=(u_active.shape[0], d_family_noise))
        X_block = np.hstack([u_active_noisy, x_noise])
    else:
        X_block = u_active_noisy

    return FamilyOutput(
        X_block=X_block,
        y_clean=y,
        d_signal=3,
        d_family_noise=d_family_noise,
        adds_global_feature_noise=False,
        family_details={"tau": tau, "margin_delta": delta, "rotated": False},
    )


FAMILY_REGISTRY: dict[str, FamilyGeneratorFn] = {
    "F01": _generate_f01_linear_gaussian,
    "F02": _generate_f02_multimodal_blobs,
    "F03": _generate_f03_moons_embedded,
    "F04": _generate_f04_concentric_shells,
    "F05": _generate_f05_intertwined_spirals,
    "F06": _generate_f06_generalized_xor,
    "F07": _generate_f07_checkerboard_periodic,
    "F08": _generate_f08_multiplicative_parity,
    "F09": _generate_f09_sinusoidal_boundary,
    "F10": _generate_f10_low_rank_manifold,
    "F11": _generate_f11_anisotropic_gaussians,
    "F12": _generate_f12_sparse_corners,
}
