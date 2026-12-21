"""Preprocessing pipelines separated for models (conditional PCA) vs. meta-features (pre-PCA)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def _as_2d_float(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
    return arr


class MetaFeatureTransformPipeline:
    """Fit-on-train-only pre-PCA pipeline for meta-feature extraction.

    Applies median imputation -> zero-variance drop -> standardization,
    intentionally omitting PCA so correlations and effective rank are preserved.
    """

    def __init__(self) -> None:
        self._imputer = SimpleImputer(strategy="median")
        self._var_filter = VarianceThreshold(threshold=0.0)
        self._scaler = StandardScaler()
        self._fitted = False
        self.n_features_in_: int = 0
        self.n_features_out_: int = 0
        self.dropped_constant_indices_: list[int] = []

    def fit(self, X_train: np.ndarray) -> MetaFeatureTransformPipeline:
        x_arr = _as_2d_float(X_train)
        self.n_features_in_ = int(x_arr.shape[1])

        x_imp = self._imputer.fit_transform(x_arr)
        x_var = self._var_filter.fit_transform(x_imp)
        support = self._var_filter.get_support()
        self.dropped_constant_indices_ = [int(i) for i, keep in enumerate(support) if not keep]
        self._scaler.fit(x_var)
        self.n_features_out_ = int(x_var.shape[1])
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("MetaFeatureTransformPipeline must be fitted before transform().")
        x_arr = _as_2d_float(X)
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_arr.shape[1]}."
            )
        x_imp = self._imputer.transform(x_arr)
        x_var = self._var_filter.transform(x_imp)
        return np.asarray(self._scaler.transform(x_var), dtype=np.float64)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


class ModelTransformPipeline:
    """Fit-on-train-only pipeline for classical and quantum models with conditional PCA."""

    def __init__(self, d_target: int) -> None:
        if d_target <= 0:
            raise ValueError(f"d_target must be positive, got {d_target}.")
        self.d_target = int(d_target)
        self._imputer = SimpleImputer(strategy="median")
        self._var_filter = VarianceThreshold(threshold=0.0)
        self._scaler_pre = StandardScaler()
        self._pca: PCA | None = None
        self._scaler_post: StandardScaler | None = None
        self._fitted = False

        self.n_features_in_: int = 0
        self.n_features_out_: int = 0
        self.dropped_constant_indices_: list[int] = []
        self.pca_applied_: bool = False
        self.pca_var_explained_: float = 1.0

    def fit(self, X_train: np.ndarray) -> ModelTransformPipeline:
        x_arr = _as_2d_float(X_train)
        self.n_features_in_ = int(x_arr.shape[1])

        x_imp = self._imputer.fit_transform(x_arr)
        x_var = self._var_filter.fit_transform(x_imp)
        support = self._var_filter.get_support()
        self.dropped_constant_indices_ = [int(i) for i, keep in enumerate(support) if not keep]

        n_after_drop = int(x_var.shape[1])
        if n_after_drop < self.d_target:
            raise ValueError(
                f"Cannot reduce to d_target={self.d_target}: only {n_after_drop} "
                f"non-constant features remain (dropped={self.dropped_constant_indices_})."
            )

        x_std = self._scaler_pre.fit_transform(x_var)
        if n_after_drop != self.d_target:
            self._pca = PCA(n_components=self.d_target, svd_solver="full")
            x_pca = self._pca.fit_transform(x_std)
            self._scaler_post = StandardScaler()
            self._scaler_post.fit(x_pca)
            self.pca_applied_ = True
            self.pca_var_explained_ = float(np.sum(self._pca.explained_variance_ratio_))
        else:
            self._pca = None
            self._scaler_post = None
            self.pca_applied_ = False
            self.pca_var_explained_ = 1.0

        self.n_features_out_ = self.d_target
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("ModelTransformPipeline must be fitted before transform().")
        x_arr = _as_2d_float(X)
        if x_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {x_arr.shape[1]}."
            )
        x_imp = self._imputer.transform(x_arr)
        x_var = self._var_filter.transform(x_imp)
        x_std = self._scaler_pre.transform(x_var)
        if self._pca is not None and self._scaler_post is not None:
            x_pca = self._pca.transform(x_std)
            return np.asarray(self._scaler_post.transform(x_pca), dtype=np.float64)
        return np.asarray(x_std, dtype=np.float64)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def angle_tanh_transform(Z: np.ndarray) -> np.ndarray:
    """Smooth bijective scaling phi(z) = (pi/2) * tanh(z/2) in (-pi/2, +pi/2)."""
    z_arr = _as_2d_float(Z)
    return (np.pi / 2.0) * np.tanh(z_arr / 2.0)


def amplitude_norm_preserving_transform(Z: np.ndarray) -> tuple[np.ndarray, int]:
    """Augment Z with constant 1.0, zero-pad to 2^n_q, and L2-normalize each row.

    For d=4 -> n_q=3 (8 amplitudes); for d=8 -> n_q=4 (16 amplitudes).
    Preserves radial norm information and avoids division by zero on all-zero rows.
    """
    z_arr = _as_2d_float(Z)
    n_samples, d = z_arr.shape
    n_q = int(np.ceil(np.log2(d + 1)))
    target_dim = 1 << n_q
    pad_len = target_dim - (d + 1)

    ones = np.ones((n_samples, 1), dtype=np.float64)
    if pad_len > 0:
        zeros = np.zeros((n_samples, pad_len), dtype=np.float64)
        x_aug = np.hstack([z_arr, ones, zeros])
    else:
        x_aug = np.hstack([z_arr, ones])

    norms = np.linalg.norm(x_aug, axis=1, keepdims=True)
    return x_aug / norms, n_q
