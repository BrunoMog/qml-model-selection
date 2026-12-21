"""Dispatch job dataclasses and canonical checkpoint filename helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def checkpoint_filename(
    experiment_id: str,
    dataset_id: str,
    subsample_variant_id: str,
    config_id: str,
    fold_id: int,
    init_seed: int,
) -> str:
    """Return canonical atomic checkpoint filename incorporating experiment, variant, and seed."""
    return (
        f"{experiment_id}__{dataset_id}__{subsample_variant_id}"
        f"__{config_id}__f{fold_id}__s{init_seed}.json"
    )


def canonical_job_key(
    experiment_id: str,
    dataset_id: str,
    subsample_variant_id: str,
    config_id: str,
    fold_id: int,
    init_seed: int,
) -> str:
    """Return canonical unique job key string for coverage and duplicate validation."""
    return (
        f"{experiment_id}|{dataset_id}|{subsample_variant_id}"
        f"|{config_id}|f{int(fold_id)}|s{int(init_seed)}"
    )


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


def expected_checkpoint_specs(
    kernel_pair_jobs: list[KernelPairJob] | None = None,
    vqc_jobs: list[VQCJob] | None = None,
    classical_jobs: list[ClassicalJob] | None = None,
) -> list[dict[str, Any]]:
    """Expand scheduled jobs into unique expected checkpoint specifications."""
    specs: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(
        *,
        experiment_id: str,
        dataset_id: str,
        subsample_variant_id: str,
        config_id: str,
        fold_id: int,
        init_seed: int,
        config_hash: str,
    ) -> None:
        key = canonical_job_key(
            experiment_id, dataset_id, subsample_variant_id, config_id, fold_id, init_seed
        )
        if key in seen_keys:
            raise ValueError(f"Duplicate scheduled job key detected: '{key}'.")
        seen_keys.add(key)
        specs.append(
            {
                "experiment_id": experiment_id,
                "dataset_id": dataset_id,
                "subsample_variant_id": subsample_variant_id,
                "config_id": config_id,
                "fold_id": int(fold_id),
                "init_seed": int(init_seed),
                "filename": checkpoint_filename(
                    experiment_id, dataset_id, subsample_variant_id, config_id, fold_id, init_seed
                ),
                "job_key": key,
                "config_hash": config_hash,
            }
        )

    for kj in kernel_pair_jobs or []:
        if kj.run_fqk:
            _add(
                experiment_id=kj.experiment_id,
                dataset_id=kj.dataset_ref.dataset_id,
                subsample_variant_id=kj.dataset_ref.subsample_variant_id,
                config_id=kj.fqk_config_id,
                fold_id=kj.fold_id,
                init_seed=0,
                config_hash=kj.fqk_config_hash,
            )
        if kj.run_pqk:
            _add(
                experiment_id=kj.experiment_id,
                dataset_id=kj.dataset_ref.dataset_id,
                subsample_variant_id=kj.dataset_ref.subsample_variant_id,
                config_id=kj.pqk_config_id,
                fold_id=kj.fold_id,
                init_seed=0,
                config_hash=kj.pqk_config_hash,
            )

    for vj in vqc_jobs or []:
        _add(
            experiment_id=vj.experiment_id,
            dataset_id=vj.dataset_ref.dataset_id,
            subsample_variant_id=vj.dataset_ref.subsample_variant_id,
            config_id=str(vj.config_dict["config_id"]),
            fold_id=vj.fold_id,
            init_seed=vj.init_seed,
            config_hash=vj.config_hash,
        )

    for cj in classical_jobs or []:
        _add(
            experiment_id=cj.experiment_id,
            dataset_id=cj.dataset_ref.dataset_id,
            subsample_variant_id=cj.dataset_ref.subsample_variant_id,
            config_id=str(cj.config_dict["config_id"]),
            fold_id=cj.fold_id,
            init_seed=0,
            config_hash=cj.config_hash,
        )

    return specs
