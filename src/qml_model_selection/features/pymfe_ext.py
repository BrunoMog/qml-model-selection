"""PyMFE wrappers for Set C (intrinsic groups) and Set D (Set B + landmarking diagnostics)."""

from __future__ import annotations

import warnings

import numpy as np

from qml_model_selection.features.base import (
    MetaFeatureExtractor,
    coerce_float,
    scoped_legacy_numpy_seed,
)
from qml_model_selection.features.problexity_ext import ProblexityExtractor
from qml_model_selection.features.stats_info_ext import StatsInfoExtractor

SET_C_GROUPS = ["general", "statistical", "info-theory", "complexity"]
SET_D_LANDMARKING_FEATURES = ["one_nn", "naive_bayes", "linear_discr", "best_node"]


class PyMFEIntrinsicExtractor(MetaFeatureExtractor):
    """Set C extractor using intrinsic PyMFE groups."""

    @property
    def feature_set_name(self) -> str:
        return "set_c"

    def extract(
        self,
        X_train_std: np.ndarray,
        y_train: np.ndarray,
        *,
        d_model: int,  # noqa: ARG002 - unused by PyMFE intrinsic groups
        seed: int,
    ) -> dict[str, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pymfe.mfe import MFE

            with scoped_legacy_numpy_seed(seed):
                mfe = MFE(
                    groups=SET_C_GROUPS,
                    summary=["mean", "sd"],
                    random_state=int(seed),
                )
                mfe.fit(X_train_std, y_train)
                names, values = mfe.extract(suppress_warnings=True)

        return {str(name): coerce_float(val) for name, val in zip(names, values, strict=True)}


class PyMFELandmarkingExtractor(MetaFeatureExtractor):
    """Set D diagnostic extractor combining Set B (32) with 4 PyMFE landmarking estimators (40)."""

    def __init__(self) -> None:
        self._set_b = StatsInfoExtractor()

    @property
    def feature_set_name(self) -> str:
        return "set_d"

    def extract(
        self,
        X_train_std: np.ndarray,
        y_train: np.ndarray,
        *,
        d_model: int,
        seed: int,
    ) -> dict[str, float]:
        out = self._set_b.extract(X_train_std, y_train, d_model=d_model, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pymfe.mfe import MFE

            with scoped_legacy_numpy_seed(seed):
                mfe = MFE(
                    groups=["landmarking"],
                    features=SET_D_LANDMARKING_FEATURES,
                    summary=["mean", "sd"],
                    score="balanced-accuracy",
                    num_cv_folds=5,
                    shuffle_cv_folds=True,
                    lm_sample_frac=1.0,
                    random_state=int(seed),
                )
                mfe.fit(X_train_std, y_train)
                names, values = mfe.extract(suppress_warnings=True)

        for name, val in zip(names, values, strict=True):
            out[str(name)] = coerce_float(val)
        return out


def build_extractors(names: list[str]) -> list[MetaFeatureExtractor]:
    """Instantiate extractors by canonical name ('set_a', 'set_b', 'set_c', 'set_d')."""
    mapping: dict[str, type[MetaFeatureExtractor]] = {
        "set_a": ProblexityExtractor,
        "set_b": StatsInfoExtractor,
        "set_c": PyMFEIntrinsicExtractor,
        "set_d": PyMFELandmarkingExtractor,
    }
    extractors: list[MetaFeatureExtractor] = []
    for raw_name in names:
        key = raw_name.strip().lower()
        if key not in mapping:
            raise ValueError(f"Unknown feature set '{raw_name}'. Valid: {sorted(mapping)}.")
        extractors.append(mapping[key]())
    return extractors
