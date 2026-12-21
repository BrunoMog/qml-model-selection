"""Dispatch job dataclasses and canonical checkpoint filename helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def checkpoint_filename(
    dataset_id: str,
    subsample_variant_id: str,
    config_id: str,
    fold_id: int,
    init_seed: int,
) -> str:
    """Return canonical atomic checkpoint filename incorporating variant and init_seed."""
    return f"{dataset_id}__{subsample_variant_id}__{config_id}__f{fold_id}__s{init_seed}.json"


@dataclass(frozen=True)
class DatasetBundleRef:
    """Reference to a prepared dataset on disk and its split metadata."""

    dataset_id: str
    subsample_variant_id: str
    dataset_source: str
    family_id: str
    profile_id: str
    n_features_target: int
    n_features_raw: int
    external_origin_type: str
    dataset_sha256: str
    npz_path: str
    splits_path: str
    splits_key: str


@dataclass(frozen=True)
class KernelPairJob:
    """Dispatch unit computing FQK and PQK together in a single worker sharing statevectors."""

    experiment_id: str
    dataset_ref: DatasetBundleRef
    encoding_family: str
    fold_id: int
    fqk_config_id: str
    pqk_config_id: str
    fqk_spec: dict[str, Any]
    pqk_spec: dict[str, Any]
    fqk_config_hash: str
    pqk_config_hash: str
    run_fqk: bool = True
    run_pqk: bool = True


@dataclass(frozen=True)
class VQCJob:
    """Dispatch unit for one VQC training run (single fold + single init_seed)."""

    experiment_id: str
    dataset_ref: DatasetBundleRef
    config_dict: dict[str, Any]
    fold_id: int
    init_seed: int
    master_seed: int
    config_hash: str


@dataclass(frozen=True)
class ClassicalJob:
    """Dispatch unit for one classical baseline evaluation on one outer fold."""

    experiment_id: str
    dataset_ref: DatasetBundleRef
    config_dict: dict[str, Any]
    fold_id: int
    master_seed: int
    config_hash: str
