"""Mandatory meta-learning baselines: Oracle, analytical Random, SingleBestSolver, MetaKNN."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from qml_model_selection.meta_learning.dataset_builder import sanitize_meta_features_train_test
from qml_model_selection.meta_learning.evaluation import (
    compute_dataset_ranking_metrics,
)

METAKNN_K_GRID: tuple[int, ...] = (3, 5, 7)
METAKNN_METRICS: tuple[str, ...] = ("euclidean", "cosine")


def evaluate_oracle(df: pd.DataFrame, *, hit_epsilon: float = 0.01) -> pd.DataFrame:
    """Oracle baseline knowing exact true roc_auc_mean per configuration."""
    rows = []
    for _, grp in df.groupby(["dataset_id", "subsample_variant_id"], sort=True):
        rows.append(
            compute_dataset_ranking_metrics(
                grp,
                grp["roc_auc_mean"].to_numpy(dtype=np.float64),
                hit_epsilon=hit_epsilon,
            )
        )
    return pd.DataFrame(rows)


def evaluate_random_analytical(df: pd.DataFrame, *, hit_epsilon: float = 0.01) -> pd.DataFrame:
    """Exact analytical expected metrics for a uniformly random configuration ranking."""
    rows = []
    for _, grp in df.groupby(["dataset_id", "subsample_variant_id"], sort=True):
        y_true = grp["roc_auc_mean"].to_numpy(dtype=np.float64)
        m = len(y_true)
        oracle_idx = int(np.argmax(y_true))
        oracle_auc = float(y_true[oracle_idx])
        min_auc = float(np.min(y_true))
        spread = oracle_auc - min_auc

        exp_auc = float(np.mean(y_true))
        exp_regret = float(max(0.0, oracle_auc - exp_auc))
        exp_norm_regret = float(exp_regret / spread) if spread > 1e-6 else 0.0

        h = int(np.sum(y_true >= oracle_auc - hit_epsilon))
        hit_at_1 = float(h / m)
        if m >= 3 and (m - h) >= 3:
            hit_at_3 = float(1.0 - math.comb(m - h, 3) / math.comb(m, 3))
        else:
            hit_at_3 = 1.0

        first = grp.iloc[0]
        rows.append(
            {
                "dataset_id": str(first["dataset_id"]),
                "subsample_variant_id": str(first["subsample_variant_id"]),
                "family_id": str(first["family_id"]),
                "external_origin_type": str(first["external_origin_type"]),
                "n_features_target": int(first["n_features_target"]),
                "regret": exp_regret,
                "norm_regret": exp_norm_regret,
                "hit_at_1_eps": hit_at_1,
                "hit_at_3_eps": hit_at_3,
                "kendall_tau": 0.0,
                "spearman_rho": 0.0,
                "rmse": float("nan"),
                "mae": float("nan"),
                "recommended_config_id": "random_expected",
                "oracle_config_id": str(grp.iloc[oracle_idx]["config_id"]),
                "recommended_auc": exp_auc,
                "oracle_auc": oracle_auc,
            }
        )
    return pd.DataFrame(rows)


def predict_single_best_solver(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Predict each config's training mean ROC-AUC (physical tie-breaker handles ties)."""
    means = train_df.groupby("config_id")["roc_auc_mean"].mean().to_dict()
    fallback = float(train_df["roc_auc_mean"].mean())
    return np.array(
        [float(means.get(str(cid), fallback)) for cid in test_df["config_id"]],
        dtype=np.float64,
    )


def _predict_metaknn_fixed(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    k: int,
    metric: str,
) -> np.ndarray:
    """Fit sanitized + standardized MetaKNN on unique training datasets and predict test_df."""
    m_tr_all, m_te_all, _ = sanitize_meta_features_train_test(
        train_df, test_df, meta_feature_cols
    )
    ds_keys = ["dataset_id", "subsample_variant_id"]
    tr_idx = train_df.drop_duplicates(subset=ds_keys).index
    te_idx = test_df.drop_duplicates(subset=ds_keys).index

    scaler = StandardScaler()
    x_tr_u = scaler.fit_transform(m_tr_all.loc[tr_idx].to_numpy(dtype=np.float64))
    x_te_u = scaler.transform(m_te_all.loc[te_idx].to_numpy(dtype=np.float64))

    tr_ds_df = train_df.loc[tr_idx, ds_keys].reset_index(drop=True)
    te_ds_df = test_df.loc[te_idx, ds_keys].reset_index(drop=True)

    piv = train_df.pivot(index=ds_keys, columns="config_id", values="roc_auc_mean")
    piv = piv.reindex(pd.MultiIndex.from_frame(tr_ds_df))
    global_means = piv.mean(axis=0)
    k_eff = min(int(k), len(tr_ds_df))

    dists = (
        euclidean_distances(x_te_u, x_tr_u)
        if metric == "euclidean"
        else cosine_distances(x_te_u, x_tr_u)
    )
    dists = np.where(np.isfinite(dists), dists, 1e6)

    pred_map: dict[tuple[str, str, str], float] = {}
    for row_i in range(len(te_ds_df)):
        nn_idx = np.argsort(dists[row_i], kind="mergesort")[:k_eff]
        nn_means = piv.iloc[nn_idx].mean(axis=0).fillna(global_means)
        ds_id = str(te_ds_df.loc[row_i, "dataset_id"])
        var_id = str(te_ds_df.loc[row_i, "subsample_variant_id"])
        for cid, val in nn_means.items():
            pred_map[(ds_id, var_id, str(cid))] = float(val)

    return np.array(
        [
            pred_map[(str(r["dataset_id"]), str(r["subsample_variant_id"]), str(r["config_id"]))]
            for _, r in test_df.iterrows()
        ],
        dtype=np.float64,
    )


def fit_predict_metaknn_nested(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    n_inner_splits: int = 5,
    hit_epsilon: float = 0.01,
) -> tuple[np.ndarray, dict[str, object]]:
    """Tune MetaKNN (k, metric) inside train_df via GroupKFold minimizing mean Regret."""
    groups = train_df["family_id"].to_numpy()
    n_groups = int(len(np.unique(groups)))
    n_splits = min(int(n_inner_splits), n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    best_regret = float("inf")
    best_params: dict[str, object] = {"k": METAKNN_K_GRID[0], "metric": METAKNN_METRICS[0]}
    splits = list(gkf.split(train_df, groups=groups))

    for k in METAKNN_K_GRID:
        for metric in METAKNN_METRICS:
            fold_regrets: list[float] = []
            for in_tr_idx, in_va_idx in splits:
                in_tr = train_df.iloc[in_tr_idx]
                in_va = train_df.iloc[in_va_idx]
                preds = _predict_metaknn_fixed(
                    in_tr, in_va, meta_feature_cols, k=k, metric=metric
                )
                work = in_va.copy()
                work["__p__"] = preds
                for _, grp in work.groupby(["dataset_id", "subsample_variant_id"], sort=False):
                    m = compute_dataset_ranking_metrics(
                        grp.drop(columns=["__p__"]),
                        grp["__p__"].to_numpy(dtype=np.float64),
                        hit_epsilon=hit_epsilon,
                    )
                    fold_regrets.append(float(m["regret"]))
            mean_regret = float(np.mean(fold_regrets))
            if mean_regret < best_regret - 1e-12:
                best_regret = mean_regret
                best_params = {"k": int(k), "metric": metric}

    test_preds = _predict_metaknn_fixed(
        train_df,
        test_df,
        meta_feature_cols,
        k=int(best_params["k"]),  # type: ignore[arg-type]
        metric=str(best_params["metric"]),
    )
    return test_preds, best_params
