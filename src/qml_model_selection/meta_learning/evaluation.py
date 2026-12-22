"""Ranking metrics, physical tie-breaking, statistical tests, and H4/H5 diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon


def rank_configurations(
    df_ds: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    tie_tol: float = 1e-12,
) -> pd.DataFrame:
    """Rank configurations descending by y_pred with transitive physical tie-breaking.

    Ties within < tie_tol are ordered by:
      (1) lower total_2q_gates, (2) lower total_depth, (3) lexicographic config_id.
    """
    preds = np.asarray(y_pred, dtype=np.float64)
    if len(preds) != len(df_ds):
        raise ValueError(f"Length mismatch: df_ds={len(df_ds)}, y_pred={len(preds)}.")

    work = df_ds.copy()
    work["y_pred"] = preds
    work = work.sort_values("y_pred", ascending=False, kind="mergesort").reset_index(drop=True)

    # Group adjacent predictions within tie_tol into tie buckets.
    ordered_parts: list[pd.DataFrame] = []
    start = 0
    n = len(work)
    while start < n:
        end = start + 1
        ref_val = float(work["y_pred"].iloc[start])
        while end < n and abs(ref_val - float(work["y_pred"].iloc[end])) < tie_tol:
            end += 1
        bucket = work.iloc[start:end].sort_values(
            ["total_2q_gates", "total_depth", "config_id"],
            ascending=[True, True, True],
            kind="mergesort",
        )
        ordered_parts.append(bucket)
        start = end

    return pd.concat(ordered_parts, ignore_index=True)


def compute_dataset_ranking_metrics(
    df_ds: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    hit_epsilon: float = 0.01,
    tie_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact v1.0.0 recommendation/ranking metrics for one dataset."""
    ranked = rank_configurations(df_ds, y_pred, tie_tol=tie_tol)
    y_true = ranked["roc_auc_mean"].to_numpy(dtype=np.float64)
    y_hat = ranked["y_pred"].to_numpy(dtype=np.float64)

    oracle_idx = int(np.argmax(y_true))
    oracle_auc = float(y_true[oracle_idx])
    min_auc = float(np.min(y_true))
    spread = oracle_auc - min_auc

    rec_auc = float(y_true[0])
    regret = float(max(0.0, oracle_auc - rec_auc))
    norm_regret = float(regret / spread) if spread > 1e-6 else 0.0

    top3_max = float(np.max(y_true[: min(3, len(y_true))]))
    hit_at_1 = float(rec_auc >= oracle_auc - hit_epsilon)
    hit_at_3 = float(top3_max >= oracle_auc - hit_epsilon)

    if len(y_true) < 2 or float(np.std(y_true)) <= 1e-12 or float(np.std(y_hat)) <= 1e-12:
        tau = 0.0
        rho = 0.0
    else:
        tau_raw = float(kendalltau(y_true, y_hat, variant="b").statistic)
        rho_raw = float(spearmanr(y_true, y_hat).statistic)
        tau = tau_raw if np.isfinite(tau_raw) else 0.0
        rho = rho_raw if np.isfinite(rho_raw) else 0.0

    err = y_true - y_hat
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    first = ranked.iloc[0]
    return {
        "dataset_id": str(first["dataset_id"]),
        "subsample_variant_id": str(first["subsample_variant_id"]),
        "family_id": str(first["family_id"]),
        "external_origin_type": str(first["external_origin_type"]),
        "n_features_target": int(first["n_features_target"]),
        "regret": regret,
        "norm_regret": norm_regret,
        "hit_at_1_eps": hit_at_1,
        "hit_at_3_eps": hit_at_3,
        "kendall_tau": tau,
        "spearman_rho": rho,
        "rmse": rmse,
        "mae": mae,
        "recommended_config_id": str(first["config_id"]),
        "oracle_config_id": str(ranked.iloc[oracle_idx]["config_id"]),
        "recommended_auc": rec_auc,
        "oracle_auc": oracle_auc,
    }


def evaluate_predictions_by_dataset(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    hit_epsilon: float = 0.01,
) -> pd.DataFrame:
    """Compute per-dataset ranking metrics from row-aligned predictions."""
    work = df.copy()
    work["__pred__"] = np.asarray(y_pred, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for _, grp in work.groupby(["dataset_id", "subsample_variant_id"], sort=True):
        rows.append(
            compute_dataset_ranking_metrics(
                grp.drop(columns=["__pred__"]),
                grp["__pred__"].to_numpy(dtype=np.float64),
                hit_epsilon=hit_epsilon,
            )
        )
    return pd.DataFrame(rows)


def summarize_dataset_metrics(ds_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate per-dataset ranking metrics (dataset mean and family mean/median)."""
    if ds_df.empty:
        return {}
    fam_regret = ds_df.groupby("family_id")["regret"].mean()
    return {
        "n_datasets": int(len(ds_df)),
        "n_families": int(ds_df["family_id"].nunique()),
        "regret_mean": float(ds_df["regret"].mean()),
        "regret_median": float(ds_df["regret"].median()),
        "regret_family_mean": float(fam_regret.mean()),
        "regret_family_median": float(fam_regret.median()),
        "norm_regret_mean": float(ds_df["norm_regret"].mean()),
        "hit_at_1_eps": float(ds_df["hit_at_1_eps"].mean()),
        "hit_at_3_eps": float(ds_df["hit_at_3_eps"].mean()),
        "kendall_tau_mean": float(ds_df["kendall_tau"].mean()),
        "spearman_rho_mean": float(ds_df["spearman_rho"].mean()),
        "rmse_mean": float(ds_df["rmse"].mean()),
        "mae_mean": float(ds_df["mae"].mean()),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values clipped to [0, 1]."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * float(m - rank)
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return [float(v) for v in adjusted]


def family_bootstrap_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI over family-level scalar values."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return float("nan"), float("nan")
    if n == 1 or float(np.std(arr)) <= 1e-15:
        val = float(arr.mean())
        return val, val
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def compare_recommenders_by_family(
    model_ds_df: pd.DataFrame,
    baseline_ds_df: pd.DataFrame,
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired family-level comparison testing model_regret < baseline_regret."""
    m_fam = model_ds_df.groupby("family_id")["regret"].mean().sort_index()
    b_fam = baseline_ds_df.groupby("family_id")["regret"].mean().sort_index()
    common = m_fam.index.intersection(b_fam.index)
    m_vals = m_fam.loc[common].to_numpy(dtype=np.float64)
    b_vals = b_fam.loc[common].to_numpy(dtype=np.float64)
    diffs = m_vals - b_vals  # negative means model beats baseline

    ci_lo, ci_hi = family_bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    m_ci_lo, m_ci_hi = family_bootstrap_ci(m_vals, n_resamples=n_resamples, seed=seed + 1)

    if np.all(np.abs(diffs) <= 1e-15):
        p_val = 1.0
        stat = 0.0
    else:
        res = wilcoxon(diffs, alternative="less", zero_method="wilcox")
        stat = float(res.statistic)
        p_val = float(res.pvalue)

    wins = int(np.sum(diffs < -1e-12))
    losses = int(np.sum(diffs > 1e-12))
    ties = int(len(diffs) - wins - losses)

    return {
        "n_families": int(len(common)),
        "model_regret_mean": float(np.mean(m_vals)),
        "model_regret_median": float(np.median(m_vals)),
        "model_regret_ci95": [m_ci_lo, m_ci_hi],
        "baseline_regret_mean": float(np.mean(b_vals)),
        "baseline_regret_median": float(np.median(b_vals)),
        "diff_mean": float(np.mean(diffs)),
        "diff_median": float(np.median(diffs)),
        "diff_ci95": [ci_lo, ci_hi],
        "wins_ties_losses": {"wins": wins, "ties": ties, "losses": losses},
        "wilcoxon_stat": stat,
        "p_value_one_sided": p_val,
    }


def compute_h4a_concentration(syn_summary_df: pd.DataFrame) -> dict[str, Any]:
    """Paired P1_base_d4 vs P2_base_d8 kernel variance and AUC comparison (H4a)."""
    sub = syn_summary_df[
        syn_summary_df["profile_id"].isin(["P1_base_d4", "P2_base_d8"])
        & syn_summary_df["config_id"].str.startswith(("fqk_", "pqk_"))
    ].copy()
    rows: list[dict[str, Any]] = []
    for cid, grp in sub.groupby("config_id", sort=True):
        p1 = grp[grp["profile_id"] == "P1_base_d4"].set_index("family_id")
        p2 = grp[grp["profile_id"] == "P2_base_d8"].set_index("family_id")
        common = p1.index.intersection(p2.index)
        v1 = float(p1.loc[common, "kernel_offdiag_var_mean"].mean())
        v2 = float(p2.loc[common, "kernel_offdiag_var_mean"].mean())
        a1 = float(p1.loc[common, "roc_auc_mean"].mean())
        a2 = float(p2.loc[common, "roc_auc_mean"].mean())
        rows.append(
            {
                "config_id": str(cid),
                "var_p1_d4": v1,
                "var_p2_d8": v2,
                "var_drop_ratio": float(v1 / v2) if v2 > 1e-12 else float("nan"),
                "auc_p1_d4": a1,
                "auc_p2_d8": a2,
                "delta_auc_d8_minus_d4": float(a2 - a1),
                "erank_ratio_p1_d4": float(p1.loc[common, "kernel_erank_ratio_mean"].mean()),
                "erank_ratio_p2_d8": float(p2.loc[common, "kernel_erank_ratio_mean"].mean()),
            }
        )
    return {"by_kernel": rows}


def _compute_seed_rank_flip_rates(fold_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact seed_rank_flip_rate per experimental-protocol.md Section 4.3."""
    if fold_df.empty:
        return {}
    ok = fold_df[fold_df["status"] == "ok"].copy()
    vqc_df = ok[ok["config_id"].str.startswith("vqc_")]
    kern_df = ok[ok["config_id"].str.startswith(("fqk_", "pqk_"))]
    if vqc_df.empty or kern_df.empty:
        return {}

    n_ds = 0
    vqc_leader_flips = 0
    vqc_vs_kernel_flips = 0
    combined_flips = 0

    for (ds_id, var_id), v_grp in vqc_df.groupby(
        ["dataset_id", "subsample_variant_id"], sort=True
    ):
        k_grp = kern_df[
            (kern_df["dataset_id"] == ds_id) & (kern_df["subsample_variant_id"] == var_id)
        ]
        if k_grp.empty:
            continue
        best_kern_auc = float(k_grp.groupby("config_id")["roc_auc_test"].mean().max())
        seeds = sorted(v_grp["init_seed"].unique().tolist())
        if len(seeds) < 2:
            continue

        n_ds += 1
        leaders: set[str] = set()
        vqc_beats_kern: set[bool] = set()
        for s in seeds:
            s_means = v_grp[v_grp["init_seed"] == s].groupby("config_id")["roc_auc_test"].mean()
            top_vqc = str(s_means.idxmax())
            top_vqc_auc = float(s_means.max())
            leaders.add(top_vqc)
            vqc_beats_kern.add(bool(top_vqc_auc > best_kern_auc))

        lf = len(leaders) > 1
        vkf = len(vqc_beats_kern) > 1
        vqc_leader_flips += int(lf)
        vqc_vs_kernel_flips += int(vkf)
        combined_flips += int(lf or vkf)

    if n_ds == 0:
        return {}
    return {
        "n_datasets": n_ds,
        "vqc_leader_flip_count": vqc_leader_flips,
        "vqc_leader_flip_rate": float(vqc_leader_flips / n_ds),
        "vqc_vs_kernel_flip_count": vqc_vs_kernel_flips,
        "vqc_vs_kernel_flip_rate": float(vqc_vs_kernel_flips / n_ds),
        "combined_flip_count": combined_flips,
        "combined_seed_rank_flip_rate": float(combined_flips / n_ds),
    }


def compute_h4b_vqc_analysis(
    syn_summary_df: pd.DataFrame,
    syn_fold_df: pd.DataFrame,
    ext_summary_df: pd.DataFrame,
    ext_fold_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare VQC std vs Data Re-uploading and quantify seed instability (H4b)."""
    nonlin_fams = ("F05", "F06", "F07", "F08", "F09")

    def _reup_vs_std(df: pd.DataFrame) -> dict[str, Any]:
        std_df = df[df["config_id"].str.startswith("vqc_std_")]
        reup_df = df[df["config_id"].str.startswith("vqc_reup_")]
        std_best = std_df.groupby(["dataset_id", "subsample_variant_id"])["roc_auc_mean"].max()
        reup_best = reup_df.groupby(["dataset_id", "subsample_variant_id"])["roc_auc_mean"].max()
        common = std_best.index.intersection(reup_best.index)
        diff = reup_best.loc[common] - std_best.loc[common]
        return {
            "n_datasets": int(len(common)),
            "best_std_mean": float(std_best.loc[common].mean()),
            "best_reup_mean": float(reup_best.loc[common].mean()),
            "delta_reup_minus_std": float(diff.mean()),
            "reup_win_rate": float((diff > 0).mean()),
        }

    ext_prim = ext_summary_df[ext_summary_df["subsample_variant_id"].isin(["full", "primary"])]
    ext_prim_fold = ext_fold_df[ext_fold_df["subsample_variant_id"].isin(["full", "primary"])]

    syn_seed_share = (
        syn_summary_df[syn_summary_df["config_id"].str.startswith("vqc_")]
        .groupby("config_id")["seed_variance_share"]
        .mean()
        .to_dict()
    )
    ext_seed_share = (
        ext_prim[ext_prim["config_id"].str.startswith("vqc_")]
        .groupby("config_id")["seed_variance_share"]
        .mean()
        .to_dict()
    )
    return {
        "synthetic_overall": _reup_vs_std(syn_summary_df),
        "synthetic_nonlinear_f05_f09": _reup_vs_std(
            syn_summary_df[syn_summary_df["family_id"].isin(nonlin_fams)]
        ),
        "external_primary": _reup_vs_std(ext_prim),
        "synthetic_seed_variance_share": {str(k): float(v) for k, v in syn_seed_share.items()},
        "external_seed_variance_share": {str(k): float(v) for k, v in ext_seed_share.items()},
        "synthetic_seed_rank_flip": _compute_seed_rank_flip_rates(syn_fold_df),
        "external_seed_rank_flip": _compute_seed_rank_flip_rates(ext_prim_fold),
    }


def _pareto_frontier_2q(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute exact Pareto frontier minimizing total_2q_gates and maximizing roc_auc_mean."""
    q_df = df[~df["config_id"].astype(str).str.startswith("classical_")].copy()
    agg = (
        q_df.groupby("config_id")
        .agg(
            roc_auc_mean=("roc_auc_mean", "mean"),
            total_2q_gates=("total_2q_gates", "mean"),
            total_depth=("total_depth", "mean"),
            paradigm=("paradigm", "first"),
        )
        .reset_index()
    )
    agg = agg.sort_values(
        ["total_2q_gates", "roc_auc_mean", "config_id"], ascending=[True, False, True]
    ).reset_index(drop=True)

    frontier: list[dict[str, Any]] = []
    best_auc = -np.inf
    for _, row in agg.iterrows():
        auc = float(row["roc_auc_mean"])
        if auc > best_auc + 1e-12:
            best_auc = auc
            frontier.append(
                {
                    "config_id": str(row["config_id"]),
                    "paradigm": str(row["paradigm"]),
                    "total_2q_gates_mean": float(row["total_2q_gates"]),
                    "total_depth_mean": float(row["total_depth"]),
                    "roc_auc_mean": auc,
                    "is_pareto_optimal": True,
                }
            )
    return frontier


def compute_h4c_entanglement_and_pareto(
    syn_summary_df: pd.DataFrame,
    ext_summary_df: pd.DataFrame,
    *,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    """Evaluate entanglement-free ablation on F01/F02 and Pareto frontiers (H4c)."""
    simple_sub = syn_summary_df[
        syn_summary_df["family_id"].isin(["F01", "F02"])
        & ~syn_summary_df["config_id"].str.startswith("classical_")
    ].copy()
    prod_df = simple_sub[simple_sub["total_2q_gates"] == 0]
    ent_df = simple_sub[simple_sub["total_2q_gates"] > 0]

    per_ds_gaps: list[float] = []
    for ds_id in sorted(simple_sub["dataset_id"].unique()):
        p_auc = float(prod_df[prod_df["dataset_id"] == ds_id]["roc_auc_mean"].max())
        e_auc = float(ent_df[ent_df["dataset_id"] == ds_id]["roc_auc_mean"].max())
        per_ds_gaps.append(p_auc - e_auc)
    gaps_arr = np.asarray(per_ds_gaps, dtype=np.float64)

    ext_prim = ext_summary_df[ext_summary_df["subsample_variant_id"].isin(["full", "primary"])]
    return {
        "f01_f02_entanglement_ablation": {
            "n_datasets": int(len(gaps_arr)),
            "mean_gap_product_minus_entangled": float(np.mean(gaps_arr)),
            "median_gap_product_minus_entangled": float(np.median(gaps_arr)),
            "frac_product_within_eps_or_better": float(np.mean(gaps_arr >= -epsilon)),
            "epsilon": epsilon,
        },
        "synthetic_pareto_frontier": _pareto_frontier_2q(syn_summary_df),
        "external_pareto_frontier": _pareto_frontier_2q(ext_prim),
    }


def compute_classical_calibration_gap(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Δ_QML-Classical = best_quantum_auc - best_classical_auc per dataset."""
    is_cls = summary_df["config_id"].astype(str).str.startswith("classical_")
    q_best = (
        summary_df[~is_cls]
        .groupby(["dataset_id", "subsample_variant_id"])["roc_auc_mean"]
        .max()
    )
    c_best = (
        summary_df[is_cls]
        .groupby(["dataset_id", "subsample_variant_id"])["roc_auc_mean"]
        .max()
    )
    common = q_best.index.intersection(c_best.index)
    delta = q_best.loc[common] - c_best.loc[common]
    return {
        "n_datasets": int(len(common)),
        "best_quantum_mean": float(q_best.loc[common].mean()),
        "best_classical_mean": float(c_best.loc[common].mean()),
        "delta_qml_minus_classical_mean": float(delta.mean()),
        "delta_qml_minus_classical_median": float(delta.median()),
        "qml_win_rate": float((delta > 0.0).mean()),
    }


def compute_subsampling_sensitivity(ext_summary_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize primary vs sens_1/sens_2 stability on the 3 largest external datasets."""
    rows: list[dict[str, Any]] = []
    for did in ("htru2_pulsar", "magic_gamma_telescope", "spambase"):
        sub = ext_summary_df[ext_summary_df["dataset_id"] == did]
        if sub.empty:
            continue
        piv = sub.pivot(index="config_id", columns="subsample_variant_id", values="roc_auc_mean")
        if not {"primary", "sens_1", "sens_2"}.issubset(piv.columns):
            continue
        d1 = float((piv["sens_1"] - piv["primary"]).abs().mean())
        d2 = float((piv["sens_2"] - piv["primary"]).abs().mean())
        r1 = float(spearmanr(piv["primary"], piv["sens_1"]).statistic)
        r2 = float(spearmanr(piv["primary"], piv["sens_2"]).statistic)
        piv_q = piv[~piv.index.str.startswith("classical_")]
        rows.append(
            {
                "dataset_id": did,
                "mean_abs_delta_auc_sens1": d1,
                "mean_abs_delta_auc_sens2": d2,
                "spearman_rho_sens1": r1,
                "spearman_rho_sens2": r2,
                "top_overall": {v: str(piv[v].idxmax()) for v in ("primary", "sens_1", "sens_2")},
                "top_quantum": {
                    v: str(piv_q[v].idxmax()) for v in ("primary", "sens_1", "sens_2")
                },
            }
        )
    return rows
