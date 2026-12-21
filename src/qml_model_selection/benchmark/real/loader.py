"""External real dataset ingestion, Pima cleaning, deterministic subsampling, and SHA-256 lock."""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit

from qml_model_selection.benchmark.splits import (
    DatasetSplits,
    build_nested_splits,
    save_splits_manifest,
)
from qml_model_selection.benchmark.synthetic.base import compute_dataset_sha256
from qml_model_selection.config import RealBenchmarkConfig, RealDatasetSpec
from qml_model_selection.seeding import derive_int_seed
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet
from qml_model_selection.version import PIPELINE_VERSION


@dataclass(frozen=True)
class RawRealDataset:
    """Validated raw binary real dataset before subsampling and fold preprocessing."""

    dataset_id: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    raw_sha256: str
    n_nan_values: int
    n_constant_cols: int


def _canonical_label_str(val: Any) -> str:
    if pd.isna(val):
        raise ValueError("Target array contains missing (NaN) label values.")
    if isinstance(val, (bool, np.bool_)):
        return str(int(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if np.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return str(fval)
    text = str(val).strip()
    try:
        fval = float(text)
    except ValueError:
        return text
    if np.isfinite(fval) and fval.is_integer() and "." in text:
        return str(int(fval))
    return text


def apply_zero_to_nan_cleaning(
    df: pd.DataFrame, zero_to_nan_cols: list[str]
) -> pd.DataFrame:
    """Replace exact 0 / 0.0 values with NaN ONLY in specified columns (non-mutating)."""
    if not zero_to_nan_cols:
        return df.copy()
    missing = [col for col in zero_to_nan_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"zero_to_nan_cols contains columns not found in dataframe: {missing}. "
            f"Available: {list(df.columns)}"
        )
    out = df.copy()
    for col in zero_to_nan_cols:
        numeric_col = pd.to_numeric(out[col], errors="raise").astype(np.float64)
        out[col] = numeric_col.mask(numeric_col == 0.0, np.nan)
    return out


def binarize_target(
    y_raw: pd.Series | np.ndarray,
    *,
    positive_label: str,
    expected_n_classes: int = 2,
) -> np.ndarray:
    """Convert raw labels to binary int64 {0, 1} using an explicit positive_label string."""
    y_series = pd.Series(y_raw).reset_index(drop=True)
    y_str = np.array([_canonical_label_str(v) for v in y_series], dtype=object)
    unique_vals = sorted(set(y_str.tolist()))
    if len(unique_vals) != expected_n_classes:
        raise ValueError(
            f"Expected {expected_n_classes} distinct target classes, "
            f"got {len(unique_vals)}: {unique_vals}."
        )
    pos_key = _canonical_label_str(positive_label)
    if pos_key not in unique_vals:
        raise ValueError(
            f"positive_label='{positive_label}' (canonical='{pos_key}') not found in "
            f"target classes {unique_vals}."
        )
    return (y_str == pos_key).astype(np.int64)


def stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    *,
    dataset_id: str,
    variant_id: str,
    subsample_n: int,
    master_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic stratified subsample (X_sub, y_sub, sorted_orig_indices)."""
    x_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    n_samples = int(y_arr.shape[0])

    if variant_id == "full":
        if n_samples > subsample_n:
            raise ValueError(
                f"Dataset '{dataset_id}' has N={n_samples} > subsample_n={subsample_n}; "
                f"variant 'full' is only allowed when N <= subsample_n."
            )
        idx = np.arange(n_samples, dtype=np.int64)
        return x_arr.copy(), y_arr.copy(), idx

    if n_samples <= subsample_n:
        raise ValueError(
            f"Dataset '{dataset_id}' has N={n_samples} <= subsample_n={subsample_n}; "
            f"variant '{variant_id}' requires N > subsample_n."
        )
    seed = derive_int_seed(master_seed, "real_subsample", dataset_id, variant_id)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=subsample_n, random_state=seed)
    train_idx, _ = next(sss.split(np.zeros(n_samples), y_arr))
    idx = np.sort(np.asarray(train_idx, dtype=np.int64))
    return x_arr[idx].copy(), y_arr[idx].copy(), idx


def _load_source_frame(
    spec: RealDatasetSpec,
    *,
    raw_cache_dir: Path | None,
    offline_only: bool,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Load raw (X_df, y_series, expected_n_classes) using cache for openml/uci."""
    if spec.source == "sklearn":
        if spec.source_id == "load_wine":
            bunch = load_wine(as_frame=True)
            return bunch.data.copy(), bunch.target.copy(), 3
        if spec.source_id == "load_breast_cancer":
            bunch = load_breast_cancer(as_frame=True)
            return bunch.data.copy(), bunch.target.copy(), 2
        raise ValueError(
            f"Unsupported sklearn source_id='{spec.source_id}' for '{spec.dataset_id}'."
        )

    cache_path = (
        raw_cache_dir / f"{spec.dataset_id}__raw.parquet" if raw_cache_dir is not None else None
    )
    if cache_path is not None and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if "__target__" not in cached.columns:
            raise ValueError(f"Cached parquet '{cache_path}' is missing '__target__' column.")
        y_ser = cached["__target__"].copy()
        x_df = cached.drop(columns=["__target__"]).copy()
        return x_df, y_ser, 2

    if offline_only:
        raise FileNotFoundError(
            f"Offline mode requested, but raw cache file not found for '{spec.dataset_id}': "
            f"{cache_path}"
        )

    if spec.source == "openml":
        bunch = fetch_openml(
            data_id=int(spec.source_id),
            as_frame=True,
            parser="auto",
            cache=False,
        )
        x_df = bunch.data.copy()
        y_ser = bunch.target.copy()
    elif spec.source == "uci":
        assert spec.url is not None  # guaranteed by RealDatasetSpec validator
        req = urllib.request.Request(spec.url, headers={"User-Agent": "qml-msl/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_bytes = resp.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
        x_df = df.iloc[:, :-1].copy()
        y_ser = df.iloc[:, -1].copy()
    else:
        raise ValueError(f"Unsupported source '{spec.source}' for '{spec.dataset_id}'.")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = x_df.copy()
        bundle["__target__"] = [_canonical_label_str(v) for v in y_ser]
        atomic_write_parquet(bundle, cache_path)

    return x_df, y_ser, 2


def load_raw_real_dataset(
    spec: RealDatasetSpec,
    *,
    raw_cache_dir: Path | None = None,
    offline_only: bool = False,
    verify_sha: bool = True,
) -> RawRealDataset:
    """Fetch, clean, validate, and SHA-256 verify a single real dataset specification."""
    x_df, y_ser, expected_n_classes = _load_source_frame(
        spec, raw_cache_dir=raw_cache_dir, offline_only=offline_only
    )
    feature_names = [str(c) for c in x_df.columns]

    numeric_cols: dict[str, pd.Series] = {}
    for col in x_df.columns:
        numeric_cols[str(col)] = pd.to_numeric(x_df[col], errors="raise").astype(np.float64)
    x_num_df = pd.DataFrame(numeric_cols)

    x_clean_df = apply_zero_to_nan_cleaning(x_num_df, spec.zero_to_nan_cols)
    X = x_clean_df.to_numpy(dtype=np.float64, copy=True)
    # Canonicalize NaN bit patterns for stable cross-platform SHA-256 hashing.
    X = np.where(np.isnan(X), np.nan, X)

    if np.any(np.isinf(X)):
        raise ValueError(f"Dataset '{spec.dataset_id}' contains infinite feature values.")

    y = binarize_target(
        y_ser,
        positive_label=spec.positive_label,
        expected_n_classes=expected_n_classes,
    )

    if X.shape != (spec.n_samples_raw, spec.n_features_raw):
        raise ValueError(
            f"Shape mismatch for '{spec.dataset_id}': expected "
            f"({spec.n_samples_raw}, {spec.n_features_raw}), got {X.shape}."
        )

    raw_sha = compute_dataset_sha256(X, y)
    if verify_sha:
        if spec.raw_sha256 is None:
            raise ValueError(
                f"raw_sha256 is not pinned for dataset '{spec.dataset_id}' "
                f"(computed={raw_sha}). Pass --allow-unpinned-sha to discover hashes."
            )
        if raw_sha != spec.raw_sha256:
            raise ValueError(
                f"Raw dataset SHA-256 mismatch for '{spec.dataset_id}': "
                f"expected {spec.raw_sha256}, got {raw_sha}."
            )

    n_nan = int(np.isnan(X).sum())
    n_const = 0
    for j in range(X.shape[1]):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0 or float(np.var(finite, ddof=0)) <= 0.0:
            n_const += 1

    return RawRealDataset(
        dataset_id=spec.dataset_id,
        X=X,
        y=y,
        feature_names=feature_names,
        raw_sha256=raw_sha,
        n_nan_values=n_nan,
        n_constant_cols=n_const,
    )


def _validate_fold_health(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    splits: DatasetSplits,
    *,
    dataset_id: str,
    variant_id: str,
    d_target: int,
) -> None:
    """Ensure every outer/inner fold has both classes (>=2 minority) and enough features."""
    label = f"{dataset_id}__{variant_id}"

    def _check_train(indices: list[int], tag: str) -> None:
        x_tr = X_sub[indices]
        all_nan_cols = [int(j) for j in range(x_tr.shape[1]) if np.all(np.isnan(x_tr[:, j]))]
        if all_nan_cols:
            raise ValueError(
                f"Fold {tag} of '{label}' has all-NaN feature columns: {all_nan_cols}."
            )
        imp = SimpleImputer(strategy="median").fit_transform(x_tr)
        n_nonconst = int(np.sum(np.var(imp, axis=0, ddof=0) > 0.0))
        if n_nonconst < d_target:
            raise ValueError(
                f"Fold {tag} of '{label}' has only {n_nonconst} non-constant features "
                f"< d_target={d_target}."
            )

    def _check_eval(indices: list[int], tag: str) -> None:
        counts = np.bincount(y_sub[indices], minlength=2)
        if int(counts.min()) < 2:
            raise ValueError(
                f"Fold {tag} of '{label}' has minority class count {int(counts.min())} < 2 "
                f"(counts={counts.tolist()})."
            )

    for fold in splits.outer_folds:
        _check_train(fold.train_idx, f"outer{fold.fold_id}_train")
        _check_eval(fold.test_idx, f"outer{fold.fold_id}_test")
        for inner in fold.inner_folds:
            _check_train(inner.train_idx, f"outer{fold.fold_id}_inner{inner.inner_fold_id}_train")
            _check_eval(inner.val_idx, f"outer{fold.fold_id}_inner{inner.inner_fold_id}_val")


def prepare_real_datasets(
    cfg: RealBenchmarkConfig,
    output_dir: Path | str,
    *,
    allow_unpinned_sha: bool = False,
    offline_only: bool = False,
) -> tuple[dict[str, Any], Path, Path]:
    """Prepare all real dataset bundles, nested splits, and SHA-256 manifests atomically."""
    out_dir = Path(output_dir)
    data_dir = out_dir / "datasets"
    raw_cache_dir = out_dir / "raw_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: dict[str, dict[str, Any]] = {}
    splits_map: dict[str, DatasetSplits] = {}

    for spec in cfg.datasets:
        raw = load_raw_real_dataset(
            spec,
            raw_cache_dir=raw_cache_dir,
            offline_only=offline_only,
            verify_sha=not allow_unpinned_sha,
        )

        for variant_id in spec.subsample_variants:
            X_sub, y_sub, orig_idx = stratified_subsample(
                raw.X,
                raw.y,
                dataset_id=spec.dataset_id,
                variant_id=variant_id,
                subsample_n=cfg.subsample_n,
                master_seed=cfg.master_seed,
            )
            ds_sha = compute_dataset_sha256(X_sub, y_sub)
            bundle_key = f"{spec.dataset_id}__{variant_id}"
            npz_path = data_dir / f"{bundle_key}.npz"
            tmp_path = data_dir / f".{bundle_key}.npz.tmp"
            with tmp_path.open("wb") as fh:
                np.savez_compressed(fh, X=X_sub, y=y_sub, orig_indices=orig_idx)
            tmp_path.replace(npz_path)

            ds_splits = build_nested_splits(
                y_sub,
                dataset_id=spec.dataset_id,
                subsample_variant_id=variant_id,
                dataset_sha256=ds_sha,
                master_seed=cfg.master_seed,
                n_outer_folds=cfg.n_outer_folds,
                n_inner_folds=cfg.n_inner_folds,
            )
            _validate_fold_health(
                X_sub,
                y_sub,
                ds_splits,
                dataset_id=spec.dataset_id,
                variant_id=variant_id,
                d_target=spec.n_features_target,
            )
            splits_map[bundle_key] = ds_splits

            counts = np.bincount(y_sub, minlength=2)
            n_sub = int(len(y_sub))
            manifest_entries[bundle_key] = {
                "dataset_id": spec.dataset_id,
                "subsample_variant_id": variant_id,
                "dataset_source": "real",
                "family_id": spec.dataset_id,
                "profile_id": "real",
                "external_origin_type": spec.external_origin_type,
                "domain": spec.domain,
                "source": spec.source,
                "source_id": spec.source_id,
                "version": spec.version,
                "license": spec.license,
                "n_samples": n_sub,
                "n_samples_raw": spec.n_samples_raw,
                "n_features_raw": spec.n_features_raw,
                "n_features_target": int(spec.n_features_target),
                "d_total": int(spec.n_features_target),
                "n_nan_values": int(np.isnan(X_sub).sum()),
                "n_nan_values_raw": raw.n_nan_values,
                "n_constant_cols": raw.n_constant_cols,
                "observed_class_counts": {"0": int(counts[0]), "1": int(counts[1])},
                "observed_minority_ratio": round(float(counts.min() / n_sub), 6),
                "raw_sha256": raw.raw_sha256,
                "dataset_sha256": ds_sha,
                "path": str(npz_path.relative_to(out_dir)),
            }

    prepared_manifest: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "spec_version": cfg.spec_version,
        "dataset_source": "real",
        "master_seed": cfg.master_seed,
        "subsample_n": cfg.subsample_n,
        "n_unique_datasets": len(cfg.datasets),
        "n_datasets": len(manifest_entries),
        "datasets": manifest_entries,
    }
    manifest_path = atomic_write_json(
        prepared_manifest, out_dir / "real_prepared_manifest.json"
    )
    splits_path = save_splits_manifest(splits_map, out_dir / "splits_manifest.json")
    return prepared_manifest, manifest_path, splits_path
