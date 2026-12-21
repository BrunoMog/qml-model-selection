"""Base abstractions, fold/support extraction, sanitization, and auditing for meta-features."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from qml_model_selection.benchmark.splits import DatasetSplits
from qml_model_selection.preprocessing.transforms import MetaFeatureTransformPipeline
from qml_model_selection.seeding import derive_int_seed

ID_COLUMNS = ("dataset_id", "subsample_variant_id", "feature_set", "fold_id")


@contextmanager
def scoped_legacy_numpy_seed(seed: int) -> Iterator[None]:
    """Temporarily seed global np.random state and restore it cleanly afterwards."""
    state = np.random.get_state()
    try:
        np.random.seed(int(seed) & 0xFFFFFFFF)
        yield
    finally:
        np.random.set_state(state)


def coerce_float(value: Any) -> float:
    """Convert scalar values to finite float or np.nan if missing/non-finite."""
    if value is None:
        return float("nan")
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return val if np.isfinite(val) else float("nan")


class MetaFeatureExtractor(ABC):
    """Library-agnostic interface for dataset meta-feature extractors."""

    @property
    @abstractmethod
    def feature_set_name(self) -> str:
        """Canonical feature set identifier (e.g. 'set_a', 'set_b', 'set_c', 'set_d')."""

    @abstractmethod
    def extract(
        self,
        X_train_std: np.ndarray,
        y_train: np.ndarray,
        *,
        d_model: int,
        seed: int,
    ) -> dict[str, float]:
        """Extract meta-features exclusively from standardized pre-PCA training data."""


def _aggregate_feature_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-fold feature dicts into mean and fold std (ddof=1)."""
    if not rows:
        return {}
    meta_keys = ("dataset_id", "subsample_variant_id", "feature_set")
    agg: dict[str, Any] = {k: rows[0][k] for k in meta_keys if k in rows[0]}
    feat_keys = sorted(k for k in rows[0] if k not in ID_COLUMNS)
    for k in feat_keys:
        vals = np.array([coerce_float(r.get(k)) for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            agg[k] = float("nan")
            agg[f"{k}__fold_std"] = float("nan")
        elif finite.size == 1:
            agg[k] = float(finite[0])
            agg[f"{k}__fold_std"] = float("nan")
        else:
            agg[k] = float(np.mean(finite))
            agg[f"{k}__fold_std"] = float(np.std(finite, ddof=1))
    return agg


def extract_meta_features_on_folds(
    X: np.ndarray,
    y: np.ndarray,
    splits: DatasetSplits,
    extractors: list[MetaFeatureExtractor],
    *,
    d_model: int,
    master_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract meta-features strictly on outer training folds using pre-PCA preprocessing.

    Returns (per_fold_df, aggregated_df). Test fold data is never accessed.
    """
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)

    per_fold_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []
    by_set: dict[str, list[dict[str, Any]]] = {ext.feature_set_name: [] for ext in extractors}

    for fold in splits.outer_folds:
        x_tr_raw = x_arr[fold.train_idx]
        y_tr = y_arr[fold.train_idx]

        pre_pca = MetaFeatureTransformPipeline()
        x_tr_std = pre_pca.fit_transform(x_tr_raw)

        for ext in extractors:
            fold_seed = derive_int_seed(
                master_seed,
                "meta_features",
                splits.dataset_id,
                splits.subsample_variant_id,
                ext.feature_set_name,
                fold.fold_id,
            )
            feats = ext.extract(x_tr_std, y_tr, d_model=d_model, seed=fold_seed)
            row: dict[str, Any] = {
                "dataset_id": splits.dataset_id,
                "subsample_variant_id": splits.subsample_variant_id,
                "feature_set": ext.feature_set_name,
                "fold_id": int(fold.fold_id),
            }
            for key in sorted(feats):
                row[key] = coerce_float(feats[key])
            per_fold_rows.append(row)
            by_set[ext.feature_set_name].append(row)

    for ext in extractors:
        agg_rows.append(_aggregate_feature_rows(by_set[ext.feature_set_name]))

    return pd.DataFrame(per_fold_rows), pd.DataFrame(agg_rows)


def extract_meta_features_on_support(
    X_support: np.ndarray,
    y_support: np.ndarray,
    extractors: list[MetaFeatureExtractor],
    *,
    d_model: int,
    master_seed: int,
    n_splits: int = 5,
    dataset_key: str = "inference_support",
) -> dict[str, dict[str, float]]:
    """Extract inference-time meta-features matching the 5-split 80% training protocol."""
    x_arr = np.asarray(X_support, dtype=np.float64)
    y_arr = np.asarray(y_support, dtype=np.int64)
    split_seed = derive_int_seed(master_seed, "support_meta_split", dataset_key)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)

    results: dict[str, list[dict[str, float]]] = {ext.feature_set_name: [] for ext in extractors}
    for split_id, (tr_idx, _) in enumerate(skf.split(np.zeros(len(y_arr)), y_arr)):
        pre_pca = MetaFeatureTransformPipeline()
        x_tr_std = pre_pca.fit_transform(x_arr[tr_idx])
        y_tr = y_arr[tr_idx]
        for ext in extractors:
            s_seed = derive_int_seed(
                master_seed,
                "support_meta_features",
                dataset_key,
                ext.feature_set_name,
                split_id,
            )
            feats = ext.extract(x_tr_std, y_tr, d_model=d_model, seed=s_seed)
            results[ext.feature_set_name].append({k: coerce_float(v) for k, v in feats.items()})

    averaged: dict[str, dict[str, float]] = {}
    for ext in extractors:
        rows = results[ext.feature_set_name]
        keys = sorted(rows[0].keys())
        mean_dict: dict[str, float] = {}
        for k in keys:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            mean_dict[k] = float(np.mean(finite)) if finite.size > 0 else float("nan")
        averaged[ext.feature_set_name] = mean_dict
    return averaged


class MetaFeatureSanitizer:
    """Fold-safe sanitizer dropping high-NaN/constant features and imputing train medians."""

    def __init__(self, max_nan_frac: float = 0.20, var_threshold: float = 1e-12) -> None:
        if not (0.0 <= max_nan_frac <= 1.0):
            raise ValueError(f"max_nan_frac must be in [0, 1], got {max_nan_frac}.")
        if var_threshold < 0.0:
            raise ValueError(f"var_threshold must be non-negative, got {var_threshold}.")
        self.max_nan_frac = float(max_nan_frac)
        self.var_threshold = float(var_threshold)
        self.kept_columns_: list[str] = []
        self.dropped_nan_columns_: list[str] = []
        self.dropped_constant_columns_: list[str] = []
        self.medians_: dict[str, float] = {}
        self._fitted = False

    def fit(self, df_train: pd.DataFrame, feature_cols: list[str]) -> MetaFeatureSanitizer:
        self.kept_columns_ = []
        self.dropped_nan_columns_ = []
        self.dropped_constant_columns_ = []
        self.medians_ = {}

        for col in feature_cols:
            arr = df_train[col].to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            nan_frac = float(np.mean(np.isnan(arr)))
            if nan_frac > self.max_nan_frac:
                self.dropped_nan_columns_.append(col)
                continue
            finite = arr[np.isfinite(arr)]
            if finite.size == 0 or float(np.var(finite, ddof=0)) <= self.var_threshold:
                self.dropped_constant_columns_.append(col)
                continue
            self.kept_columns_.append(col)
            self.medians_[col] = float(np.median(finite))

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("MetaFeatureSanitizer must be fitted before transform().")
        data: dict[str, np.ndarray] = {}
        for col in self.kept_columns_:
            arr = df[col].to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            mask = np.isnan(arr)
            if np.any(mask):
                arr[mask] = self.medians_[col]
            data[col] = arr
        return pd.DataFrame(data, index=df.index)

    def fit_transform(self, df_train: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        return self.fit(df_train, feature_cols).transform(df_train)


def compute_feature_audit(
    per_fold_df: pd.DataFrame,
    *,
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Audit NaN/inf rates, constant features, fold stability, and set_a vs set_c redundancy."""
    audit: dict[str, Any] = {"feature_sets": {}, "set_a_vs_set_c_high_corr_pairs": []}
    if per_fold_df.empty:
        return audit

    grouped_means: dict[str, pd.DataFrame] = {}

    for set_name, sub in per_fold_df.groupby("feature_set", sort=True):
        feat_cols = sorted(c for c in sub.columns if c not in ID_COLUMNS)
        non_empty_cols = [c for c in feat_cols if not sub[c].isna().all()]
        nan_rates: dict[str, float] = {}
        constant_cols: list[str] = []
        fold_stds: list[float] = []

        for col in non_empty_cols:
            arr = sub[col].to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            rate = float(np.mean(np.isnan(arr)))
            if rate > 0.0:
                nan_rates[col] = round(rate, 4)
            finite = arr[np.isfinite(arr)]
            if finite.size == 0 or float(np.var(finite, ddof=0)) <= 1e-12:
                constant_cols.append(col)

            per_ds_std = sub.groupby(["dataset_id", "subsample_variant_id"])[col].std(ddof=1)
            valid_std = per_ds_std.dropna().to_numpy(dtype=np.float64)
            if valid_std.size > 0:
                fold_stds.append(float(np.mean(valid_std)))

        audit["feature_sets"][str(set_name)] = {
            "n_rows": int(len(sub)),
            "n_features": len(non_empty_cols),
            "n_features_with_nan": len(nan_rates),
            "nan_rates": nan_rates,
            "n_constant_features": len(constant_cols),
            "constant_features": constant_cols,
            "mean_fold_std": round(float(np.mean(fold_stds)), 6) if fold_stds else None,
        }

        if str(set_name) in {"set_a", "set_c"} and non_empty_cols:
            ds_mean = sub.groupby(["dataset_id", "subsample_variant_id"])[non_empty_cols].mean()
            grouped_means[str(set_name)] = ds_mean

    if "set_a" in grouped_means and "set_c" in grouped_means:
        df_a = grouped_means["set_a"]
        df_c = grouped_means["set_c"]
        common_idx = df_a.index.intersection(df_c.index)
        if len(common_idx) >= 3:
            df_a = df_a.loc[common_idx]
            df_c = df_c.loc[common_idx]
            high_pairs: list[dict[str, Any]] = []
            for col_a in df_a.columns:
                xa = df_a[col_a].to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(xa)) or np.std(xa) <= 1e-12:
                    continue
                for col_c in df_c.columns:
                    xc = df_c[col_c].to_numpy(dtype=np.float64)
                    if not np.all(np.isfinite(xc)) or np.std(xc) <= 1e-12:
                        continue
                    r = float(np.corrcoef(xa, xc)[0, 1])
                    if np.isfinite(r) and abs(r) >= corr_threshold:
                        high_pairs.append(
                            {
                                "set_a_feature": col_a,
                                "set_c_feature": col_c,
                                "pearson_r": round(r, 4),
                            }
                        )
            high_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)
            audit["set_a_vs_set_c_high_corr_pairs"] = high_pairs

    return audit
