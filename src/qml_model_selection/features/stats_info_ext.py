"""Set B meta-feature extractor: problexity (22) + 10 exact statistical/info descriptors."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis
from sklearn.feature_selection import mutual_info_classif

from qml_model_selection.features.base import MetaFeatureExtractor, coerce_float
from qml_model_selection.features.problexity_ext import ProblexityExtractor


def _discrete_entropy_nats(col: np.ndarray, n_bins: int) -> float:
    """Compute discrete Shannon entropy in nats using equal-width histogram bins."""
    col_min = float(np.min(col))
    col_max = float(np.max(col))
    if col_max - col_min <= 1e-12:
        return 0.0
    counts, _ = np.histogram(col, bins=n_bins, range=(col_min, col_max))
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    probs = counts[counts > 0].astype(np.float64) / total
    return float(-np.sum(probs * np.log(probs)))


def _effective_rank_ratio(X_std: np.ndarray) -> float:
    """Normalized effective rank (Roy & Vetterli, 2007) of the correlation matrix."""
    d_pre = int(X_std.shape[1])
    if d_pre <= 1:
        return 1.0
    corr = np.corrcoef(X_std, rowvar=False)
    corr = np.atleast_2d(np.asarray(corr, dtype=np.float64))
    corr[~np.isfinite(corr)] = 0.0
    # Enforce exact symmetry for eigvalsh.
    corr = 0.5 * (corr + corr.T)
    eigs = np.linalg.eigvalsh(corr)
    pos = eigs[eigs > 1e-12]
    if pos.size == 0:
        return 0.0
    probs = pos / np.sum(pos)
    erank = float(np.exp(-np.sum(probs * np.log(probs))))
    return erank / float(d_pre)


def compute_stats_info_descriptors(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    *,
    d_model: int,
    seed: int,
) -> dict[str, float]:
    """Compute the 10 exact Set B statistical/informational descriptors (pre-PCA)."""
    x_arr = np.asarray(X_train_std, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    n_tr, d_pre = x_arr.shape

    _, class_counts = np.unique(y_arr, return_counts=True)
    minority_ratio = float(np.min(class_counts) / n_tr) if class_counts.size > 0 else 0.0

    # Sturges rule: B = ceil(log2(N_tr)) + 1.
    n_bins = int(math.ceil(math.log2(max(n_tr, 2)))) + 1
    entropies = [_discrete_entropy_nats(x_arr[:, j], n_bins) for j in range(d_pre)]
    mean_entropy = float(np.mean(entropies)) if entropies else float("nan")

    mi_vals = mutual_info_classif(x_arr, y_arr, n_neighbors=5, random_state=int(seed))
    mean_mi = float(np.mean(mi_vals))
    max_mi = float(np.max(mi_vals))

    if d_pre >= 2:
        corr = np.corrcoef(x_arr, rowvar=False)
        iu = np.triu_indices(d_pre, k=1)
        abs_off = np.abs(corr[iu])
        abs_off = abs_off[np.isfinite(abs_off)]
        mean_abs_corr = float(np.mean(abs_off)) if abs_off.size > 0 else 0.0
        max_abs_corr = float(np.max(abs_off)) if abs_off.size > 0 else 0.0
    else:
        mean_abs_corr = 0.0
        max_abs_corr = 0.0

    kurt_vals = kurtosis(x_arr, axis=0, fisher=True, bias=False)
    kurt_arr = np.asarray(kurt_vals, dtype=np.float64)
    finite_kurt = kurt_arr[np.isfinite(kurt_arr)]
    mean_kurt = float(np.mean(finite_kurt)) if finite_kurt.size > 0 else float("nan")

    erank_ratio = _effective_rank_ratio(x_arr)

    return {
        "n_features_model": float(d_model),
        "log_n_over_d_model": float(np.log(float(n_tr) / float(d_model))),
        "minority_class_ratio": minority_ratio,
        "mean_feature_entropy": mean_entropy,
        "mean_mutual_info_target": mean_mi,
        "max_mutual_info_target": max_mi,
        "mean_abs_feature_corr": mean_abs_corr,
        "max_abs_feature_corr": max_abs_corr,
        "mean_excess_kurtosis": mean_kurt,
        "pca_effective_rank_ratio": erank_ratio,
    }


class StatsInfoExtractor(MetaFeatureExtractor):
    """Set B extractor combining problexity (22) with 10 statistical/info descriptors (32 total)."""

    def __init__(self) -> None:
        self._problexity = ProblexityExtractor()

    @property
    def feature_set_name(self) -> str:
        return "set_b"

    def extract(
        self,
        X_train_std: np.ndarray,
        y_train: np.ndarray,
        *,
        d_model: int,
        seed: int,
    ) -> dict[str, float]:
        out = self._problexity.extract(X_train_std, y_train, d_model=d_model, seed=seed)
        extra = compute_stats_info_descriptors(
            X_train_std, y_train, d_model=d_model, seed=seed
        )
        for k, v in extra.items():
            out[k] = coerce_float(v)
        return out
