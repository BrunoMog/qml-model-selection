"""Integrity audit, profiling summary, and Phase 1 cost projection for benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from qml_model_selection.runner.jobs import canonical_job_key
from qml_model_selection.storage.io import read_json


def audit_benchmark_run(
    run_dir: Path | str,
    *,
    expected_runs: int | None = None,
    phase1_d4_datasets: int = 48,
    phase1_d8_datasets: int = 36,
    phase1_folds: int = 5,
    phase1_vqc_seeds: int = 3,
    ram_total_gb: float = 15.0,
) -> dict[str, Any]:
    """Audit completeness, ROC-AUC reproducibility, profiling, and Phase 1 projection."""
    rdir = Path(run_dir)
    fold_df = pd.read_parquet(rdir / "fold_results.parquet")
    pred_df = pd.read_parquet(rdir / "predictions.parquet")
    summary_df = pd.read_parquet(rdir / "summary_results.parquet")
    manifest = read_json(rdir / "manifest.json") if (rdir / "manifest.json").exists() else {}

    n_total = int(len(fold_df))
    n_ok = int((fold_df["status"] == "ok").sum()) if not fold_df.empty else 0
    n_failed = n_total - n_ok
    n_nan_auc = (
        int(fold_df.loc[fold_df["status"] == "ok", "roc_auc_test"].isna().sum())
        if n_ok > 0
        else 0
    )

    # Independent ROC-AUC verification from predictions.parquet.
    max_auc_err = 0.0
    checked_preds = 0
    if not fold_df.empty and not pred_df.empty:
        ok_rows = fold_df[fold_df["status"] == "ok"]
        pred_groups = {
            key: grp
            for key, grp in pred_df.groupby(
                ["dataset_id", "subsample_variant_id", "config_id", "fold_id", "init_seed"],
                sort=False,
            )
        }
        for _, row in ok_rows.iterrows():
            key = (
                row["dataset_id"],
                row["subsample_variant_id"],
                row["config_id"],
                int(row["fold_id"]),
                int(row["init_seed"]),
            )
            sub = pred_groups.get(key)
            if sub is None or sub.empty:
                max_auc_err = float("inf")
                continue
            recomputed = float(roc_auc_score(sub["y_true"], sub["y_score"]))
            err = abs(recomputed - float(row["roc_auc_test"]))
            if err > max_auc_err:
                max_auc_err = err
            checked_preds += 1

    # Aggregate profiling per (config_id, n_features_target).
    profiling_rows: list[dict[str, Any]] = []
    if n_ok > 0:
        ok_df = fold_df[fold_df["status"] == "ok"].copy()
        diags = [json.loads(s) for s in ok_df["diagnostics_json"]]
        for dkey in ("vqc_best_epoch", "vqc_init_grad_norm", "kernel_offdiag_var"):
            ok_df[dkey] = [
                float(d[dkey]) if dkey in d and d[dkey] is not None else float("nan")
                for d in diags
            ]

        for (cid, d_tgt), grp in ok_df.groupby(["config_id", "n_features_target"], sort=True):
            def _opt_mean(series: pd.Series) -> float | None:
                vals = series.to_numpy(dtype=np.float64)
                fin = vals[np.isfinite(vals)]
                return round(float(np.mean(fin)), 5) if fin.size > 0 else None

            profiling_rows.append(
                {
                    "config_id": str(cid),
                    "n_features_target": int(d_tgt),
                    "n_runs": int(len(grp)),
                    "roc_auc_mean": round(float(grp["roc_auc_test"].mean()), 4),
                    "fit_time_mean_sec": round(float(grp["fit_time_sec"].mean()), 4),
                    "fit_time_max_sec": round(float(grp["fit_time_sec"].max()), 4),
                    "eval_time_mean_sec": round(float(grp["eval_time_sec"].mean()), 4),
                    "peak_rss_max_mb": round(float(grp["peak_rss_mb"].max()), 2),
                    "vqc_best_epoch_mean": _opt_mean(grp["vqc_best_epoch"]),
                    "vqc_init_grad_norm_mean": _opt_mean(grp["vqc_init_grad_norm"]),
                    "kernel_offdiag_var_mean": _opt_mean(grp["kernel_offdiag_var"]),
                }
            )

    # Empirical Phase 1 projection (84 datasets = 48 d=4 + 36 d=8, 11,340 total runs).
    # Reports both category-mean and conservative category-max bounds explicitly.
    prof_df = pd.DataFrame(profiling_rows)
    peak_rss_global_mb = (
        float(prof_df["peak_rss_max_mb"].max()) if not prof_df.empty else 0.0
    )

    projected_cpu_sec = 0.0
    conservative_cpu_sec = 0.0
    proj_details: dict[str, Any] = {}
    if not prof_df.empty:
        categories = {
            "vqc": (
                lambda cid: cid.startswith("vqc_"),
                6 * phase1_folds * phase1_vqc_seeds,
            ),
            "kernel": (
                lambda cid: cid.startswith(("fqk_", "pqk_")),
                6 * phase1_folds,
            ),
            "classical": (
                lambda cid: cid.startswith("classical_"),
                3 * phase1_folds,
            ),
        }
        for cat_name, (pred, runs_per_ds) in categories.items():
            sub_cat = prof_df[prof_df["config_id"].map(pred)]
            if sub_cat.empty:
                continue
            d4_sub = sub_cat[sub_cat["n_features_target"] == 4]
            d8_sub = sub_cat[sub_cat["n_features_target"] == 8]
            d4_totals = (
                d4_sub["fit_time_mean_sec"] + d4_sub["eval_time_mean_sec"]
                if not d4_sub.empty
                else pd.Series(dtype=np.float64)
            )
            d8_totals = (
                d8_sub["fit_time_mean_sec"] + d8_sub["eval_time_mean_sec"]
                if not d8_sub.empty
                else pd.Series(dtype=np.float64)
            )
            t4_mean = float(d4_totals.mean()) if not d4_totals.empty else 0.0
            t8_mean = float(d8_totals.mean()) if not d8_totals.empty else t4_mean
            t4_max = float(d4_totals.max()) if not d4_totals.empty else 0.0
            t8_max = float(d8_totals.max()) if not d8_totals.empty else t4_max

            cat_cpu_sec = (
                phase1_d4_datasets * t4_mean + phase1_d8_datasets * t8_mean
            ) * runs_per_ds
            cat_max_sec = (
                phase1_d4_datasets * t4_max + phase1_d8_datasets * t8_max
            ) * runs_per_ds
            projected_cpu_sec += cat_cpu_sec
            conservative_cpu_sec += cat_max_sec
            proj_details[cat_name] = {
                "mean_sec_per_run_d4": round(t4_mean, 4),
                "mean_sec_per_run_d8": round(t8_mean, 4),
                "max_sec_per_run_d4": round(t4_max, 4),
                "max_sec_per_run_d8": round(t8_max, 4),
                "runs_phase1": int((phase1_d4_datasets + phase1_d8_datasets) * runs_per_ds),
                "cpu_hours": round(cat_cpu_sec / 3600.0, 3),
                "conservative_max_cpu_hours": round(cat_max_sec / 3600.0, 3),
            }

    safe_workers_ram = (
        max(1, int((ram_total_gb * 1024.0 * 0.75) // max(peak_rss_global_mb, 1.0)))
        if peak_rss_global_mb > 0.0
        else 8
    )
    proj_workers_8_hours = (projected_cpu_sec / 8.0) / 3600.0
    proj_workers_16_hours = (projected_cpu_sec / 16.0) / 3600.0
    cons_workers_8_hours = (conservative_cpu_sec / 8.0) / 3600.0
    cons_workers_16_hours = (conservative_cpu_sec / 16.0) / 3600.0

    # Strict non-empty, count, canonical-key coverage, duplicate, and summary completeness gates.
    non_empty_ok = bool(n_total > 0 and n_ok > 0)
    expected_runs_eff = (
        expected_runs if expected_runs is not None else manifest.get("expected_runs")
    )
    if expected_runs_eff is None:
        count_ok = bool(n_total > 0)
    else:
        count_ok = bool(n_total > 0 and n_total == int(expected_runs_eff))

    actual_keys: list[str] = []
    if not fold_df.empty:
        req_cols = (
            "experiment_id",
            "dataset_id",
            "subsample_variant_id",
            "config_id",
            "fold_id",
            "init_seed",
        )
        if all(col in fold_df.columns for col in req_cols):
            actual_keys = [
                canonical_job_key(
                    str(r["experiment_id"]),
                    str(r["dataset_id"]),
                    str(r["subsample_variant_id"]),
                    str(r["config_id"]),
                    int(r["fold_id"]),
                    int(r["init_seed"]),
                )
                for _, r in fold_df.iterrows()
            ]
    n_duplicate_keys = len(actual_keys) - len(set(actual_keys))
    actual_key_set = set(actual_keys)

    if "expected_job_keys" in manifest and manifest["expected_job_keys"] is not None:
        expected_key_set = {str(k) for k in manifest["expected_job_keys"]}
        n_missing_keys = len(expected_key_set - actual_key_set)
        n_unexpected_keys = len(actual_key_set - expected_key_set)
        coverage_ok = bool(
            n_total > 0
            and n_missing_keys == 0
            and n_unexpected_keys == 0
            and n_duplicate_keys == 0
            and len(actual_keys) == n_total
        )
    else:
        n_missing_keys = 0
        n_unexpected_keys = 0
        coverage_ok = bool(n_total > 0 and n_duplicate_keys == 0 and len(actual_keys) == n_total)

    if summary_df.empty:
        summary_complete_ok = False
    elif "is_complete" in summary_df.columns:
        summary_complete_ok = bool(summary_df["is_complete"].fillna(False).all())
    else:
        summary_complete_ok = True

    auc_ok = bool(n_ok > 0 and max_auc_err < 1e-12 and checked_preds == n_ok)
    all_ok = bool(
        non_empty_ok
        and count_ok
        and coverage_ok
        and summary_complete_ok
        and n_failed == 0
        and n_nan_auc == 0
        and auc_ok
    )

    return {
        "run_dir": str(rdir),
        "experiment_id": manifest.get("experiment_id", rdir.name),
        "integrity": {
            "all_checks_pass": all_ok,
            "non_empty_ok": non_empty_ok,
            "n_total_runs": n_total,
            "expected_runs": expected_runs,
            "expected_runs_effective": (
                None if expected_runs_eff is None else int(expected_runs_eff)
            ),
            "count_matches_expected": count_ok,
            "coverage_ok": coverage_ok,
            "n_duplicate_keys": n_duplicate_keys,
            "n_missing_keys": n_missing_keys,
            "n_unexpected_keys": n_unexpected_keys,
            "summary_complete_ok": summary_complete_ok,
            "n_ok": n_ok,
            "n_failed": n_failed,
            "n_nan_roc_auc": n_nan_auc,
            "n_predictions_rows": int(len(pred_df)),
            "n_summary_rows": int(len(summary_df)),
            "checked_predictions_groups": checked_preds,
            "max_roc_auc_recompute_err": (
                None if not np.isfinite(max_auc_err) else float(max_auc_err)
            ),
            "roc_auc_recompute_ok": auc_ok,
        },
        "profiling": profiling_rows,
        "phase1_projection": {
            "note": (
                "Reports both category-mean and conservative category-max bounds across 84 "
                "datasets (48 d=4, 36 d=8, 11,340 total runs). Kernel fit_time_sec includes "
                "shared statevector time per config, so summing FQK+PQK is slightly conservative."
            ),
            "peak_rss_max_mb": round(peak_rss_global_mb, 2),
            "safe_max_workers_75pct_ram": safe_workers_ram,
            "total_cpu_hours": round(projected_cpu_sec / 3600.0, 3),
            "est_wall_hours_8_workers": round(proj_workers_8_hours, 3),
            "est_wall_hours_16_workers": round(proj_workers_16_hours, 3),
            "conservative_max_cpu_hours": round(conservative_cpu_sec / 3600.0, 3),
            "conservative_est_wall_hours_8_workers": round(cons_workers_8_hours, 3),
            "conservative_est_wall_hours_16_workers": round(cons_workers_16_hours, 3),
            "by_category": proj_details,
        },
    }
