"""Set A meta-feature extractor wrapping problexity (22 classification complexity measures)."""

from __future__ import annotations

import warnings

import numpy as np

from qml_model_selection.features.base import (
    MetaFeatureExtractor,
    coerce_float,
    scoped_legacy_numpy_seed,
)

EXPECTED_PROBLEXITY_KEYS = (
    "c1",
    "c2",
    "clsCoef",
    "density",
    "f1",
    "f1v",
    "f2",
    "f3",
    "f4",
    "hubs",
    "l1",
    "l2",
    "l3",
    "lsc",
    "n1",
    "n2",
    "n3",
    "n4",
    "t1",
    "t2",
    "t3",
    "t4",
)


class ProblexityExtractor(MetaFeatureExtractor):
    """Extract the 22 standard problexity classification complexity measures (Set A)."""

    @property
    def feature_set_name(self) -> str:
        return "set_a"

    def extract(
        self,
        X_train_std: np.ndarray,
        y_train: np.ndarray,
        *,
        d_model: int,  # noqa: ARG002 - unused by problexity
        seed: int,
    ) -> dict[str, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import problexity as px

            with scoped_legacy_numpy_seed(seed):
                cc = px.ComplexityCalculator()
                cc.fit(X_train_std, y_train)
                report = cc.report()

        raw_metrics = report.get("complexities", {})
        return {k: coerce_float(raw_metrics.get(k)) for k in EXPECTED_PROBLEXITY_KEYS}
