"""Meta-regressors (HistGBR, Ridge SVD, RF, ExtraTrees), ablations 0-3, and CV."""

from __future__ import annotations

import itertools
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from qml_model_selection.config import MetaLearningConfig
from qml_model_selection.meta_learning.baselines import (
    evaluate_oracle,
    evaluate_random_analytical,
    fit_predict_metaknn_nested,
    predict_single_best_solver,
)
from qml_model_selection.meta_learning.dataset_builder import (
    build_design_matrices,
    load_meta_table,
    sanitize_meta_features_train_test,
)
from qml_model_selection.meta_learning.evaluation import (
    compare_recommenders_by_family,
    compute_classical_calibration_gap,
    compute_dataset_ranking_metrics,
    compute_h4a_concentration,
    compute_h4b_vqc_analysis,
    compute_h4c_entanglement_and_pareto,
    compute_subsampling_sensitivity,
    evaluate_predictions_by_dataset,
    holm_bonferroni_adjust,
    summarize_dataset_metrics,
)
from qml_model_selection.seeding import derive_int_seed
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet

PRIMARY_REGRESSOR = "hist_gbr"
ALL_REGRESSORS: tuple[str, ...] = ("hist_gbr", "ridge", "rf", "extra_trees")
RIDGE_ALPHAS: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _worker_init() -> None:
    """Prevent OpenMP/BLAS oversubscription inside spawned worker processes."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass


def get_param_grid(regressor_name: str) -> list[dict[str, Any]]:
    """Return the exact v1.0.0 fixed hyperparameter grid for each meta-regressor."""
    if regressor_name == "hist_gbr":
        return [
            {
                "max_iter": mi,
                "learning_rate": lr,
                "max_depth": md,
                "min_samples_leaf": msl,
                "l2_regularization": l2,
            }
            for mi, lr, md, msl, l2 in itertools.product(
                (100, 200), (0.03, 0.10), (3, 6), (5, 15), (0.0, 1.0, 10.0)
            )
        ]
    if regressor_name == "ridge":
        return [{"alpha": a} for a in RIDGE_ALPHAS]
    if regressor_name in {"rf", "extra_trees"}:
        return [
            {
                "n_estimators": 300,
                "max_depth": md,
                "min_samples_leaf": msl,
                "max_features": mf,
            }
            for md, msl, mf in itertools.product((4, 8, None), (1, 3, 5), ("sqrt", 0.5, 1.0))
        ]
    raise ValueError(f"Unknown regressor '{regressor_name}'.")


def _hist_gbr_base_grid() -> list[dict[str, Any]]:
    """24 base HistGBR configs fitted once at max_iter=200 (staged at 100 and 200)."""
    return [
        {
            "max_iter": 200,
            "learning_rate": lr,
            "max_depth": md,
            "min_samples_leaf": msl,
            "l2_regularization": l2,
        }
        for lr, md, msl, l2 in itertools.product(
            (0.03, 0.10), (3, 6), (5, 15), (0.0, 1.0, 10.0)
        )
    ]


def _build_estimator(regressor_name: str, params: dict[str, Any], seed: int) -> Any:
    if regressor_name == "hist_gbr":
        return HistGradientBoostingRegressor(
            max_iter=int(params["max_iter"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            early_stopping=False,
            random_state=int(seed),
        )
    if regressor_name == "ridge":
        return Ridge(alpha=float(params["alpha"]))
    if regressor_name == "rf":
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            n_jobs=1,
            random_state=int(seed),
        )
    if regressor_name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            n_jobs=1,
            random_state=int(seed),
        )
    raise ValueError(f"Unknown regressor '{regressor_name}'.")


def _ridge_svd_predict_alphas(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    alphas: tuple[float, ...] | list[float],
) -> dict[float, np.ndarray]:
    """Exact closed-form SVD Ridge evaluating all alphas from a single decomposition."""
    x_mean = np.mean(x_tr, axis=0)
    y_mean = float(np.mean(y_tr))
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    u_mat, s_vals, vt_mat = np.linalg.svd(xc, full_matrices=False)
    uty = u_mat.T @ yc
    xte_v = (x_te - x_mean) @ vt_mat.T

    out: dict[float, np.ndarray] = {}
    for alpha in alphas:
        a = float(alpha)
        filt = s_vals / (s_vals * s_vals + a)
        out[a] = y_mean + xte_v @ (filt * uty)
    return out


def build_ridge_interaction_matrix(
    x_tr_df: pd.DataFrame,
    x_te_df: pd.DataFrame,
    m_cols: list[str],
    c_cat_cols: list[str],
    c_num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Scale m_D and c_num on train and build [m_D, c_i, m_D ⊗ c_i] matrices."""
    scaler_m = StandardScaler()
    m_tr = scaler_m.fit_transform(x_tr_df[m_cols].to_numpy(dtype=np.float64))
    m_te = scaler_m.transform(x_te_df[m_cols].to_numpy(dtype=np.float64))

    c_tr_parts: list[np.ndarray] = []
    c_te_parts: list[np.ndarray] = []
    if c_cat_cols:
        c_tr_parts.append(x_tr_df[c_cat_cols].to_numpy(dtype=np.float64))
        c_te_parts.append(x_te_df[c_cat_cols].to_numpy(dtype=np.float64))
    if c_num_cols:
        scaler_c = StandardScaler()
        c_tr_parts.append(
            scaler_c.fit_transform(x_tr_df[c_num_cols].to_numpy(dtype=np.float64))
        )
        c_te_parts.append(scaler_c.transform(x_te_df[c_num_cols].to_numpy(dtype=np.float64)))

    if not c_tr_parts:
        return m_tr, m_te

    c_tr = np.hstack(c_tr_parts)
    c_te = np.hstack(c_te_parts)
    inter_tr = (m_tr[:, :, None] * c_tr[:, None, :]).reshape(m_tr.shape[0], -1)
    inter_te = (m_te[:, :, None] * c_te[:, None, :]).reshape(m_te.shape[0], -1)
    return np.hstack([m_tr, c_tr, inter_tr]), np.hstack([m_te, c_te, inter_te])


def _prepare_fold_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    regressor_name: str,
    ablation: str,
    all_config_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return precomputed (X_tr, X_va) ready for estimator fit/predict."""
    if ablation == "ablation_0":
        m_tr, m_va, _ = sanitize_meta_features_train_test(
            train_df, val_df, meta_feature_cols
        )
        if regressor_name == "ridge":
            scaler = StandardScaler()
            tr_arr = scaler.fit_transform(m_tr.to_numpy(dtype=np.float64))
            va_arr = scaler.transform(m_va.to_numpy(dtype=np.float64))
            return tr_arr, va_arr
        return m_tr.to_numpy(dtype=np.float64), m_va.to_numpy(dtype=np.float64)

    x_tr_df, x_va_df, m_cols, c_cat_cols, c_num_cols = build_design_matrices(
        train_df,
        val_df,
        meta_feature_cols,
        ablation=ablation,
        all_config_ids=all_config_ids,
    )
    if regressor_name == "ridge":
        return build_ridge_interaction_matrix(
            x_tr_df, x_va_df, m_cols, c_cat_cols, c_num_cols
        )
    return x_tr_df.to_numpy(dtype=np.float64), x_va_df.to_numpy(dtype=np.float64)


def _fit_predict_multi_output(
    x_tr: np.ndarray,
    train_df: pd.DataFrame,
    x_va: np.ndarray,
    val_df: pd.DataFrame,
    *,
    regressor_name: str,
    params: dict[str, Any],
    all_config_ids: list[str],
    seed: int,
) -> np.ndarray:
    """Ablation-0: fit 12 independent per-config regressors g_i(m_D) -> mu_{D,i}."""
    preds = np.zeros(len(val_df), dtype=np.float64)
    tr_cids = train_df["config_id"].astype(str).to_numpy()
    va_cids = val_df["config_id"].astype(str).to_numpy()
    y_tr_all = train_df["roc_auc_mean"].to_numpy(dtype=np.float64)
    global_mean = float(np.mean(y_tr_all))

    for idx, cid in enumerate(sorted(all_config_ids)):
        tr_mask = tr_cids == cid
        va_mask = va_cids == cid
        if not np.any(va_mask):
            continue
        if np.sum(tr_mask) < 2:
            preds[va_mask] = global_mean
            continue
        est = _build_estimator(regressor_name, params, seed + idx)
        est.fit(x_tr[tr_mask], y_tr_all[tr_mask])
        preds[va_mask] = est.predict(x_va[va_mask])
    return preds


def _fit_predict_multi_output_hist_staged(
    x_tr: np.ndarray,
    train_df: pd.DataFrame,
    x_va: np.ndarray,
    val_df: pd.DataFrame,
    *,
    base_params: dict[str, Any],
    all_config_ids: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit each per-config HistGBR once at max_iter=200 and extract preds at 100 and 200."""
    preds_100 = np.zeros(len(val_df), dtype=np.float64)
    preds_200 = np.zeros(len(val_df), dtype=np.float64)
    tr_cids = train_df["config_id"].astype(str).to_numpy()
    va_cids = val_df["config_id"].astype(str).to_numpy()
    y_tr_all = train_df["roc_auc_mean"].to_numpy(dtype=np.float64)
    global_mean = float(np.mean(y_tr_all))

    for idx, cid in enumerate(sorted(all_config_ids)):
        tr_mask = tr_cids == cid
        va_mask = va_cids == cid
        if not np.any(va_mask):
            continue
        if np.sum(tr_mask) < 2:
            preds_100[va_mask] = global_mean
            preds_200[va_mask] = global_mean
            continue
        est = _build_estimator("hist_gbr", base_params, seed + idx)
        est.fit(x_tr[tr_mask], y_tr_all[tr_mask])
        p100 = None
        p200 = None
        for step_idx, sp in enumerate(est.staged_predict(x_va[va_mask])):
            if step_idx == 99:
                p100 = np.asarray(sp, dtype=np.float64)
            p200 = np.asarray(sp, dtype=np.float64)
        assert p200 is not None
        preds_100[va_mask] = p200 if p100 is None else p100
        preds_200[va_mask] = p200
    return preds_100, preds_200


def _fit_predict_multi_output_ridge_svd(
    x_tr: np.ndarray,
    train_df: pd.DataFrame,
    x_va: np.ndarray,
    val_df: pd.DataFrame,
    *,
    alphas: tuple[float, ...],
    all_config_ids: list[str],
) -> dict[float, np.ndarray]:
    """Fit each per-config Ridge via economy SVD across all alphas simultaneously."""
    out: dict[float, np.ndarray] = {
        float(a): np.zeros(len(val_df), dtype=np.float64) for a in alphas
    }
    tr_cids = train_df["config_id"].astype(str).to_numpy()
    va_cids = val_df["config_id"].astype(str).to_numpy()
    y_tr_all = train_df["roc_auc_mean"].to_numpy(dtype=np.float64)
    global_mean = float(np.mean(y_tr_all))

    for cid in sorted(all_config_ids):
        tr_mask = tr_cids == cid
        va_mask = va_cids == cid
        if not np.any(va_mask):
            continue
        if np.sum(tr_mask) < 2:
            for a in alphas:
                out[float(a)][va_mask] = global_mean
            continue
        res = _ridge_svd_predict_alphas(x_tr[tr_mask], y_tr_all[tr_mask], x_va[va_mask], alphas)
        for a, vals in res.items():
            out[a][va_mask] = vals
    return out


def _score_val_predictions(
    val_df: pd.DataFrame, y_pred: np.ndarray, *, hit_epsilon: float
) -> tuple[float, float]:
    """Return (mean_regret, rmse) for inner hyperparameter selection."""
    work = val_df.copy()
    work["__p__"] = y_pred
    regrets: list[float] = []
    for _, grp in work.groupby(["dataset_id", "subsample_variant_id"], sort=False):
        m = compute_dataset_ranking_metrics(
            grp.drop(columns=["__p__"]),
            grp["__p__"].to_numpy(dtype=np.float64),
            hit_epsilon=hit_epsilon,
        )
        regrets.append(float(m["regret"]))
    y_true = val_df["roc_auc_mean"].to_numpy(dtype=np.float64)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return float(np.mean(regrets)), rmse


def _eval_cand_group_worker(
    payload: tuple[Any, ...],
) -> list[tuple[dict[str, Any], float, float]]:
    """Evaluate one hyperparameter candidate (or HistGBR 100/200 pair) across inner folds."""
    (
        regressor_name,
        ablation,
        params,
        precomp,
        all_config_ids,
        hit_epsilon,
        cand_idx,
        seed,
    ) = payload

    if regressor_name == "hist_gbr":
        regs_100, rmses_100 = [], []
        regs_200, rmses_200 = [], []
        for split_idx, (x_in_tr, in_tr, x_in_va, in_va) in enumerate(precomp):
            c_seed = derive_int_seed(seed, "inner", regressor_name, ablation, cand_idx, split_idx)
            if ablation == "ablation_0":
                p100, p200 = _fit_predict_multi_output_hist_staged(
                    x_in_tr,
                    in_tr,
                    x_in_va,
                    in_va,
                    base_params=params,
                    all_config_ids=all_config_ids,
                    seed=c_seed,
                )
            else:
                est = _build_estimator("hist_gbr", params, c_seed)
                est.fit(x_in_tr, in_tr["roc_auc_mean"].to_numpy(dtype=np.float64))
                p100_arr = None
                p200_arr = None
                for step_idx, sp in enumerate(est.staged_predict(x_in_va)):
                    if step_idx == 99:
                        p100_arr = np.asarray(sp, dtype=np.float64)
                    p200_arr = np.asarray(sp, dtype=np.float64)
                assert p200_arr is not None
                p100 = p200_arr if p100_arr is None else p100_arr
                p200 = p200_arr
            r1, rm1 = _score_val_predictions(in_va, p100, hit_epsilon=hit_epsilon)
            r2, rm2 = _score_val_predictions(in_va, p200, hit_epsilon=hit_epsilon)
            regs_100.append(r1)
            rmses_100.append(rm1)
            regs_200.append(r2)
            rmses_200.append(rm2)
        p_100_cfg = {**params, "max_iter": 100}
        p_200_cfg = {**params, "max_iter": 200}
        return [
            (p_100_cfg, float(np.mean(regs_100)), float(np.mean(rmses_100))),
            (p_200_cfg, float(np.mean(regs_200)), float(np.mean(rmses_200))),
        ]

    fold_regrets: list[float] = []
    fold_rmses: list[float] = []
    for split_idx, (x_in_tr, in_tr, x_in_va, in_va) in enumerate(precomp):
        c_seed = derive_int_seed(seed, "inner", regressor_name, ablation, cand_idx, split_idx)
        if ablation == "ablation_0":
            preds = _fit_predict_multi_output(
                x_in_tr,
                in_tr,
                x_in_va,
                in_va,
                regressor_name=regressor_name,
                params=params,
                all_config_ids=all_config_ids,
                seed=c_seed,
            )
        else:
            est = _build_estimator(regressor_name, params, c_seed)
            est.fit(x_in_tr, in_tr["roc_auc_mean"].to_numpy(dtype=np.float64))
            preds = np.asarray(est.predict(x_in_va), dtype=np.float64)
        reg, rmse = _score_val_predictions(in_va, preds, hit_epsilon=hit_epsilon)
        fold_regrets.append(reg)
        fold_rmses.append(rmse)
    return [(dict(params), float(np.mean(fold_regrets)), float(np.mean(fold_rmses)))]


def _select_best_params(
    candidates: list[tuple[dict[str, Any], float, float]],
) -> dict[str, Any]:
    best_regret = float("inf")
    best_rmse = float("inf")
    best_params: dict[str, Any] = candidates[0][0]
    for params, mean_reg, mean_rmse in candidates:
        if (mean_reg < best_regret - 1e-12) or (
            abs(mean_reg - best_regret) <= 1e-12 and mean_rmse < best_rmse - 1e-12
        ):
            best_regret = mean_reg
            best_rmse = mean_rmse
            best_params = dict(params)
    return best_params


def _fit_predict_nested_once(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    regressor_name: str,
    ablation: str,
    all_config_ids: list[str],
    n_inner_splits: int,
    hit_epsilon: float,
    seed: int,
    inner_workers: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run inner GroupKFold minimizing mean Regret, then refit on 100% of train_df."""
    groups = train_df["family_id"].to_numpy()
    n_groups = int(len(np.unique(groups)))
    n_splits = min(int(n_inner_splits), n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    precomp: list[tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]] = []
    for in_tr_idx, in_va_idx in gkf.split(train_df, groups=groups):
        in_tr = train_df.iloc[in_tr_idx].reset_index(drop=True)
        in_va = train_df.iloc[in_va_idx].reset_index(drop=True)
        x_in_tr, x_in_va = _prepare_fold_matrices(
            in_tr,
            in_va,
            meta_feature_cols,
            regressor_name=regressor_name,
            ablation=ablation,
            all_config_ids=all_config_ids,
        )
        precomp.append((x_in_tr, in_tr, x_in_va, in_va))

    if regressor_name == "ridge":
        scores: dict[float, tuple[list[float], list[float]]] = {
            float(a): ([], []) for a in RIDGE_ALPHAS
        }
        for x_in_tr, in_tr, x_in_va, in_va in precomp:
            if ablation == "ablation_0":
                pred_map = _fit_predict_multi_output_ridge_svd(
                    x_in_tr,
                    in_tr,
                    x_in_va,
                    in_va,
                    alphas=RIDGE_ALPHAS,
                    all_config_ids=all_config_ids,
                )
            else:
                pred_map = _ridge_svd_predict_alphas(
                    x_in_tr,
                    in_tr["roc_auc_mean"].to_numpy(dtype=np.float64),
                    x_in_va,
                    RIDGE_ALPHAS,
                )
            for a, preds in pred_map.items():
                reg, rmse = _score_val_predictions(in_va, preds, hit_epsilon=hit_epsilon)
                scores[a][0].append(reg)
                scores[a][1].append(rmse)
        scored_cands = [
            (
                {"alpha": float(a)},
                float(np.mean(scores[float(a)][0])),
                float(np.mean(scores[float(a)][1])),
            )
            for a in RIDGE_ALPHAS
        ]
        best_params = _select_best_params(scored_cands)
    else:
        grid = (
            _hist_gbr_base_grid()
            if regressor_name == "hist_gbr"
            else get_param_grid(regressor_name)
        )
        payloads = [
            (
                regressor_name,
                ablation,
                params,
                precomp,
                all_config_ids,
                hit_epsilon,
                cand_idx,
                seed,
            )
            for cand_idx, params in enumerate(grid)
        ]
        if inner_workers > 1 and len(payloads) > 1:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(inner_workers, len(payloads)),
                mp_context=mp_ctx,
                initializer=_worker_init,
            ) as pool:
                nested = list(pool.map(_eval_cand_group_worker, payloads))
        else:
            nested = [_eval_cand_group_worker(p) for p in payloads]
        scored_cands = [item for sub in nested for item in sub]
        best_params = _select_best_params(scored_cands)

    x_tr_full, x_te_full = _prepare_fold_matrices(
        train_df,
        test_df,
        meta_feature_cols,
        regressor_name=regressor_name,
        ablation=ablation,
        all_config_ids=all_config_ids,
    )
    final_seed = derive_int_seed(seed, "outer_refit", regressor_name, ablation)
    if ablation == "ablation_0":
        test_preds = _fit_predict_multi_output(
            x_tr_full,
            train_df,
            x_te_full,
            test_df,
            regressor_name=regressor_name,
            params=best_params,
            all_config_ids=all_config_ids,
            seed=final_seed,
        )
    else:
        est = _build_estimator(regressor_name, best_params, final_seed)
        est.fit(x_tr_full, train_df["roc_auc_mean"].to_numpy(dtype=np.float64))
        test_preds = np.asarray(est.predict(x_te_full), dtype=np.float64)

    return test_preds, best_params


def _run_outer_group_fold_worker(payload: tuple[Any, ...]) -> tuple[str, pd.DataFrame, dict]:
    (
        held_group,
        df,
        meta_feature_cols,
        regressor_name,
        ablation,
        all_config_ids,
        n_inner_splits,
        hit_epsilon,
        seed,
    ) = payload
    tr_df = df[df["family_id"] != held_group].reset_index(drop=True)
    te_df = df[df["family_id"] == held_group].reset_index(drop=True)
    if regressor_name == "single_best_solver":
        preds = predict_single_best_solver(tr_df, te_df)
        best_params: dict[str, Any] = {}
    elif regressor_name == "meta_knn":
        preds, best_params = fit_predict_metaknn_nested(
            tr_df,
            te_df,
            meta_feature_cols,
            n_inner_splits=n_inner_splits,
            hit_epsilon=hit_epsilon,
        )
    else:
        preds, best_params = _fit_predict_nested_once(
            tr_df,
            te_df,
            meta_feature_cols,
            regressor_name=regressor_name,
            ablation=ablation,
            all_config_ids=all_config_ids,
            n_inner_splits=n_inner_splits,
            hit_epsilon=hit_epsilon,
            seed=seed,
            inner_workers=1,
        )
    ds_metrics = evaluate_predictions_by_dataset(te_df, preds, hit_epsilon=hit_epsilon)
    return str(held_group), ds_metrics, best_params


def run_nested_group_cv(
    df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    regressor_name: str,
    ablation: str,
    all_config_ids: list[str],
    n_inner_splits: int = 5,
    hit_epsilon: float = 0.01,
    master_seed: int = 20261220,
    workers: int = 1,
    tag: str = "lofo",
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Run Leave-One-Group-Out CV (LOFO-CV on synthetic families or LODO-CV on real)."""
    groups = sorted(df["family_id"].astype(str).unique().tolist())
    payloads = [
        (
            g,
            df,
            meta_feature_cols,
            regressor_name,
            ablation,
            all_config_ids,
            n_inner_splits,
            hit_epsilon,
            derive_int_seed(master_seed, tag, regressor_name, ablation, g),
        )
        for g in groups
    ]
    if workers <= 1 or len(payloads) == 1 or regressor_name in {"single_best_solver", "ridge"}:
        results = [_run_outer_group_fold_worker(p) for p in payloads]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(payloads)),
            mp_context=mp_ctx,
            initializer=_worker_init,
        ) as pool:
            results = list(pool.map(_run_outer_group_fold_worker, payloads))

    frames = [r[1] for r in results]
    params_by_group = {r[0]: r[2] for r in results}
    return pd.concat(frames, ignore_index=True), params_by_group


def run_zero_shot_external(
    syn_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    regressor_name: str,
    ablation: str,
    all_config_ids: list[str],
    n_inner_splits: int = 5,
    hit_epsilon: float = 0.01,
    master_seed: int = 20261220,
    workers: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train on all synthetic families and evaluate zero-shot on external real datasets."""
    seed = derive_int_seed(master_seed, "zero_shot", regressor_name, ablation)
    if regressor_name == "single_best_solver":
        preds = predict_single_best_solver(syn_df, ext_df)
        best_params: dict[str, Any] = {}
    elif regressor_name == "meta_knn":
        preds, best_params = fit_predict_metaknn_nested(
            syn_df,
            ext_df,
            meta_feature_cols,
            n_inner_splits=n_inner_splits,
            hit_epsilon=hit_epsilon,
        )
    else:
        inner_w = 1 if regressor_name == "ridge" else workers
        preds, best_params = _fit_predict_nested_once(
            syn_df,
            ext_df,
            meta_feature_cols,
            regressor_name=regressor_name,
            ablation=ablation,
            all_config_ids=all_config_ids,
            n_inner_splits=n_inner_splits,
            hit_epsilon=hit_epsilon,
            seed=seed,
            inner_workers=inner_w,
        )
    ds_metrics = evaluate_predictions_by_dataset(ext_df, preds, hit_epsilon=hit_epsilon)
    return ds_metrics, best_params


def _tag_frame(
    ds_df: pd.DataFrame,
    *,
    eval_split: str,
    feature_set: str,
    ablation: str,
    model_name: str,
) -> pd.DataFrame:
    out = ds_df.copy()
    out.insert(0, "eval_split", eval_split)
    out.insert(1, "feature_set", feature_set)
    out.insert(2, "ablation", ablation)
    out.insert(3, "model_name", model_name)
    return out


def _cached_task(
    tasks_dir: Path,
    *,
    eval_split: str,
    feature_set: str,
    ablation: str,
    model_name: str,
    compute_fn: Any,
) -> pd.DataFrame:
    path = tasks_dir / f"{eval_split}__{feature_set}__{ablation}__{model_name}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        print(
            f"[cache] {eval_split:9s} | {feature_set} | {ablation} | {model_name:18s} "
            f"-> regret={float(df['regret'].mean()):.4f}",
            flush=True,
        )
        return df

    t_start = time.perf_counter()
    raw_df = compute_fn()
    tagged = _tag_frame(
        raw_df,
        eval_split=eval_split,
        feature_set=feature_set,
        ablation=ablation,
        model_name=model_name,
    )
    atomic_write_parquet(tagged, path)
    elapsed = time.perf_counter() - t_start
    print(
        f"[done ] {eval_split:9s} | {feature_set} | {ablation} | {model_name:18s} "
        f"-> regret={float(tagged['regret'].mean()):.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return tagged


def _annotate_lofo_stats(
    lofo_frames: list[pd.DataFrame],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute primary (2 tests) and secondary (8 tests) Holm-Bonferroni tables."""
    all_lofo = pd.concat(lofo_frames, ignore_index=True)
    rand_df = all_lofo[all_lofo["model_name"] == "random"]
    sbs_df = all_lofo[all_lofo["model_name"] == "single_best_solver"]

    per_set: dict[str, Any] = {}
    for fs in sorted(all_lofo["feature_set"].unique()):
        fs_sub = all_lofo[(all_lofo["feature_set"] == fs) & (all_lofo["ablation"] == "ablation_3")]
        r_sub = rand_df[rand_df["feature_set"] == fs]
        s_sub = sbs_df[sbs_df["feature_set"] == fs]

        primary_comps = []
        for bname, bdf in (("random", r_sub), ("single_best_solver", s_sub)):
            mdf = fs_sub[fs_sub["model_name"] == PRIMARY_REGRESSOR]
            comp = compare_recommenders_by_family(
                mdf, bdf, n_resamples=n_resamples, seed=seed
            )
            comp["model_name"] = PRIMARY_REGRESSOR
            comp["baseline_name"] = bname
            primary_comps.append(comp)
        p_adj_prim = holm_bonferroni_adjust([c["p_value_one_sided"] for c in primary_comps])
        for c, pa in zip(primary_comps, p_adj_prim, strict=True):
            c["p_holm_primary_2"] = pa

        secondary_comps = []
        for mname in ALL_REGRESSORS:
            mdf = fs_sub[fs_sub["model_name"] == mname]
            for bname, bdf in (("random", r_sub), ("single_best_solver", s_sub)):
                comp = compare_recommenders_by_family(
                    mdf, bdf, n_resamples=n_resamples, seed=seed
                )
                comp["model_name"] = mname
                comp["baseline_name"] = bname
                secondary_comps.append(comp)
        p_adj_sec = holm_bonferroni_adjust([c["p_value_one_sided"] for c in secondary_comps])
        for c, pa in zip(secondary_comps, p_adj_sec, strict=True):
            c["p_holm_secondary_8"] = pa

        per_set[str(fs)] = {
            "primary_hist_gbr_2_tests": primary_comps,
            "secondary_all_regressors_8_tests": secondary_comps,
        }
    return per_set


def run_full_meta_experiment(
    cfg: MetaLearningConfig,
    *,
    workers: int = 12,
) -> dict[str, Any]:
    """Execute complete Phase 3 meta-learning evaluation, ablations, and diagnostics."""
    _worker_init()
    t0 = time.perf_counter()
    out_dir = Path(cfg.output_dir)
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    syn_run_dir = Path(cfg.synthetic_run_dir)
    ext_run_dir = Path(cfg.external_run_dir)
    syn_summary_raw = pd.read_parquet(syn_run_dir / "summary_results.parquet")
    ext_summary_raw = pd.read_parquet(ext_run_dir / "summary_results.parquet")
    syn_fold_raw = pd.read_parquet(syn_run_dir / "fold_results.parquet")
    ext_fold_raw = pd.read_parquet(ext_run_dir / "fold_results.parquet")

    lofo_frames: list[pd.DataFrame] = []
    zs_frames: list[pd.DataFrame] = []
    lodo_frames: list[pd.DataFrame] = []
    lofo_summary_rows: list[dict[str, Any]] = []
    zs_summary_rows: list[dict[str, Any]] = []
    lodo_summary_rows: list[dict[str, Any]] = []

    def _record_zs(fs: str, abl: str, mname: str, zs_df: pd.DataFrame) -> None:
        zs_frames.append(zs_df)
        zs_summary_rows.append(
            {
                "feature_set": fs,
                "ablation": abl,
                "model_name": mname,
                "subset": "all_12",
                **summarize_dataset_metrics(zs_df),
            }
        )
        zs_obs = zs_df[zs_df["external_origin_type"] == "observational"]
        zs_summary_rows.append(
            {
                "feature_set": fs,
                "ablation": abl,
                "model_name": mname,
                "subset": "obs_11",
                **summarize_dataset_metrics(zs_obs),
            }
        )

    for fs in cfg.feature_sets:
        syn_bundle = load_meta_table(syn_run_dir, feature_set=fs, include_variants=("full",))
        ext_bundle = load_meta_table(
            ext_run_dir, feature_set=fs, include_variants=("full", "primary")
        )
        shared_m_cols = sorted(
            set(syn_bundle.meta_feature_cols) & set(ext_bundle.meta_feature_cols)
        )
        q_ids = syn_bundle.quantum_config_ids

        for b_tag, fn_eval in (
            ("oracle", evaluate_oracle),
            ("random", evaluate_random_analytical),
        ):
            syn_b = _cached_task(
                tasks_dir,
                eval_split="lofo",
                feature_set=fs,
                ablation="ablation_3",
                model_name=b_tag,
                compute_fn=lambda fn=fn_eval, d=syn_bundle.df: fn(d, hit_epsilon=cfg.hit_epsilon),
            )
            ext_zs = _cached_task(
                tasks_dir,
                eval_split="zero_shot",
                feature_set=fs,
                ablation="ablation_3",
                model_name=b_tag,
                compute_fn=lambda fn=fn_eval, d=ext_bundle.df: fn(d, hit_epsilon=cfg.hit_epsilon),
            )
            ext_ld = _cached_task(
                tasks_dir,
                eval_split="lodo",
                feature_set=fs,
                ablation="ablation_3",
                model_name=b_tag,
                compute_fn=lambda fn=fn_eval, d=ext_bundle.df: fn(d, hit_epsilon=cfg.hit_epsilon),
            )
            lofo_frames.append(syn_b)
            lofo_summary_rows.append(
                {
                    "feature_set": fs,
                    "ablation": "ablation_3",
                    "model_name": b_tag,
                    **summarize_dataset_metrics(syn_b),
                }
            )
            _record_zs(fs, "ablation_3", b_tag, ext_zs)
            lodo_frames.append(ext_ld)
            lodo_summary_rows.append(
                {
                    "feature_set": fs,
                    "ablation": "ablation_3",
                    "model_name": b_tag,
                    **summarize_dataset_metrics(ext_ld),
                }
            )

        for mname in ("single_best_solver", "meta_knn", *ALL_REGRESSORS):
            w_outer = 1 if mname in {"single_best_solver", "meta_knn", "ridge"} else workers
            lofo_df = _cached_task(
                tasks_dir,
                eval_split="lofo",
                feature_set=fs,
                ablation="ablation_3",
                model_name=mname,
                compute_fn=(
                    lambda mn=mname, wo=w_outer, sb=syn_bundle, q=q_ids: run_nested_group_cv(
                        sb.df,
                        sb.meta_feature_cols,
                        regressor_name=mn,
                        ablation="ablation_3",
                        all_config_ids=q,
                        n_inner_splits=cfg.n_inner_splits,
                        hit_epsilon=cfg.hit_epsilon,
                        master_seed=cfg.master_seed,
                        workers=wo,
                        tag="lofo",
                    )[0]
                ),
            )
            zs_df = _cached_task(
                tasks_dir,
                eval_split="zero_shot",
                feature_set=fs,
                ablation="ablation_3",
                model_name=mname,
                compute_fn=(
                    lambda mn=mname, sb=syn_bundle, eb=ext_bundle, sm=shared_m_cols, q=q_ids: (
                        run_zero_shot_external(
                            sb.df,
                            eb.df,
                            sm,
                            regressor_name=mn,
                            ablation="ablation_3",
                            all_config_ids=q,
                            n_inner_splits=cfg.n_inner_splits,
                            hit_epsilon=cfg.hit_epsilon,
                            master_seed=cfg.master_seed,
                            workers=workers,
                        )[0]
                    )
                ),
            )
            lodo_df = _cached_task(
                tasks_dir,
                eval_split="lodo",
                feature_set=fs,
                ablation="ablation_3",
                model_name=mname,
                compute_fn=(
                    lambda mn=mname, wo=w_outer, eb=ext_bundle, q=q_ids: run_nested_group_cv(
                        eb.df,
                        eb.meta_feature_cols,
                        regressor_name=mn,
                        ablation="ablation_3",
                        all_config_ids=q,
                        n_inner_splits=cfg.n_inner_splits,
                        hit_epsilon=cfg.hit_epsilon,
                        master_seed=cfg.master_seed,
                        workers=wo,
                        tag="lodo",
                    )[0]
                ),
            )
            lofo_frames.append(lofo_df)
            lofo_summary_rows.append(
                {
                    "feature_set": fs,
                    "ablation": "ablation_3",
                    "model_name": mname,
                    **summarize_dataset_metrics(lofo_df),
                }
            )
            _record_zs(fs, "ablation_3", mname, zs_df)
            lodo_frames.append(lodo_df)
            lodo_summary_rows.append(
                {
                    "feature_set": fs,
                    "ablation": "ablation_3",
                    "model_name": mname,
                    **summarize_dataset_metrics(lodo_df),
                }
            )

        if fs in cfg.ablation_feature_sets:
            for abl in ("ablation_0", "ablation_1", "ablation_2"):
                for mname in ("hist_gbr", "ridge"):
                    w_outer = 1 if mname == "ridge" else workers
                    lofo_df = _cached_task(
                        tasks_dir,
                        eval_split="lofo",
                        feature_set=fs,
                        ablation=abl,
                        model_name=mname,
                        compute_fn=(
                            lambda mn=mname, ab=abl, wo=w_outer, sb=syn_bundle, q=q_ids: (
                                run_nested_group_cv(
                                    sb.df,
                                    sb.meta_feature_cols,
                                    regressor_name=mn,
                                    ablation=ab,
                                    all_config_ids=q,
                                    n_inner_splits=cfg.n_inner_splits,
                                    hit_epsilon=cfg.hit_epsilon,
                                    master_seed=cfg.master_seed,
                                    workers=wo,
                                    tag="lofo",
                                )[0]
                            )
                        ),
                    )
                    zs_df = _cached_task(
                        tasks_dir,
                        eval_split="zero_shot",
                        feature_set=fs,
                        ablation=abl,
                        model_name=mname,
                        compute_fn=(
                            lambda mn=mname,
                            ab=abl,
                            sb=syn_bundle,
                            eb=ext_bundle,
                            sm=shared_m_cols,
                            q=q_ids: (
                                run_zero_shot_external(
                                    sb.df,
                                    eb.df,
                                    sm,
                                    regressor_name=mn,
                                    ablation=ab,
                                    all_config_ids=q,
                                    n_inner_splits=cfg.n_inner_splits,
                                    hit_epsilon=cfg.hit_epsilon,
                                    master_seed=cfg.master_seed,
                                    workers=workers,
                                )[0]
                            )
                        ),
                    )
                    lofo_frames.append(lofo_df)
                    lofo_summary_rows.append(
                        {
                            "feature_set": fs,
                            "ablation": abl,
                            "model_name": mname,
                            **summarize_dataset_metrics(lofo_df),
                        }
                    )
                    _record_zs(fs, abl, mname, zs_df)

    lofo_all_df = pd.concat(lofo_frames, ignore_index=True)
    zs_all_df = pd.concat(zs_frames, ignore_index=True)
    lodo_all_df = pd.concat(lodo_frames, ignore_index=True)

    atomic_write_parquet(lofo_all_df, out_dir / "lofo_per_dataset.parquet")
    atomic_write_parquet(zs_all_df, out_dir / "zeroshot_per_dataset.parquet")
    atomic_write_parquet(lodo_all_df, out_dir / "lodo_per_dataset.parquet")

    stat_tests = _annotate_lofo_stats(
        lofo_frames,
        n_resamples=cfg.bootstrap_resamples,
        seed=cfg.master_seed,
    )

    ext_prim = ext_summary_raw[
        ext_summary_raw["subsample_variant_id"].isin(["full", "primary"])
    ]
    ext_obs = ext_prim[ext_prim["external_origin_type"] == "observational"]

    h1_fam_rows: list[dict[str, Any]] = []
    fs_ref = "set_b" if "set_b" in cfg.feature_sets else cfg.feature_sets[0]
    ref_hgb = lofo_all_df[
        (lofo_all_df["feature_set"] == fs_ref)
        & (lofo_all_df["ablation"] == "ablation_3")
        & (lofo_all_df["model_name"] == PRIMARY_REGRESSOR)
    ]
    ref_sbs = lofo_all_df[
        (lofo_all_df["feature_set"] == fs_ref)
        & (lofo_all_df["ablation"] == "ablation_3")
        & (lofo_all_df["model_name"] == "single_best_solver")
    ]
    ref_rnd = lofo_all_df[
        (lofo_all_df["feature_set"] == fs_ref)
        & (lofo_all_df["ablation"] == "ablation_3")
        & (lofo_all_df["model_name"] == "random")
    ]
    for fam in sorted(ref_hgb["family_id"].unique()):
        h_r = float(ref_hgb[ref_hgb["family_id"] == fam]["regret"].mean())
        s_r = float(ref_sbs[ref_sbs["family_id"] == fam]["regret"].mean())
        r_r = float(ref_rnd[ref_rnd["family_id"] == fam]["regret"].mean())
        h1_fam_rows.append(
            {
                "family_id": str(fam),
                "hist_gbr_regret": h_r,
                "single_best_regret": s_r,
                "random_regret": r_r,
                "diff_vs_sbs": h_r - s_r,
                "diff_vs_random": h_r - r_r,
            }
        )

    results: dict[str, Any] = {
        "experiment_id": cfg.experiment_id,
        "spec_version": cfg.spec_version,
        "primary_regressor": PRIMARY_REGRESSOR,
        "reference_feature_set": fs_ref,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "lofo_summary": lofo_summary_rows,
        "zeroshot_summary": zs_summary_rows,
        "lodo_summary": lodo_summary_rows,
        "lofo_stat_tests": stat_tests,
        "h1_by_family": h1_fam_rows,
        "diagnostics": {
            "h4a_concentration": compute_h4a_concentration(syn_summary_raw),
            "h4b_vqc": compute_h4b_vqc_analysis(
                syn_summary_raw, syn_fold_raw, ext_summary_raw, ext_fold_raw
            ),
            "h4c_entanglement_and_pareto": compute_h4c_entanglement_and_pareto(
                syn_summary_raw, ext_summary_raw, epsilon=cfg.hit_epsilon
            ),
            "h5_calibration_gap": {
                "synthetic_84": compute_classical_calibration_gap(syn_summary_raw),
                "external_12": compute_classical_calibration_gap(ext_prim),
                "external_11_obs": compute_classical_calibration_gap(ext_obs),
            },
            "external_subsampling_sensitivity": compute_subsampling_sensitivity(ext_summary_raw),
        },
    }
    atomic_write_json(results, out_dir / "meta_results.json")
    return results
