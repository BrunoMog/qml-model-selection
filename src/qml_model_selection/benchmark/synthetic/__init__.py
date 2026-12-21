"""Synthetic benchmark generator package."""

from qml_model_selection.benchmark.synthetic.base import (
    FamilyOutput,
    SyntheticDataset,
    compute_dataset_sha256,
    embed_subspace,
    generate_synthetic_dataset,
    isotropic_standardize,
    random_orthonormal_columns,
    stratified_rejection_sample,
)
from qml_model_selection.benchmark.synthetic.families import FAMILY_REGISTRY

__all__ = [
    "FAMILY_REGISTRY",
    "FamilyOutput",
    "SyntheticDataset",
    "compute_dataset_sha256",
    "embed_subspace",
    "generate_synthetic_dataset",
    "isotropic_standardize",
    "random_orthonormal_columns",
    "stratified_rejection_sample",
]
