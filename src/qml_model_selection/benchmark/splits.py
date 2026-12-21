"""Deterministic nested StratifiedKFold split generation and manifest persistence."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from qml_model_selection.seeding import derive_int_seed
from qml_model_selection.storage.io import atomic_write_json, read_json


@dataclass(frozen=True)
class InnerFoldSplit:
    """Inner CV fold storing absolute sample indices into the full dataset."""

    inner_fold_id: int
    train_idx: list[int]
    val_idx: list[int]


@dataclass(frozen=True)
class OuterFoldSplit:
    """Outer CV fold with disjoint train/test indices and nested inner folds."""

    fold_id: int
    train_idx: list[int]
    test_idx: list[int]
    inner_folds: list[InnerFoldSplit]


@dataclass(frozen=True)
class DatasetSplits:
    """Complete deterministic nested splits for one (dataset_id, subsample_variant_id)."""

    dataset_id: str
    subsample_variant_id: str
    dataset_sha256: str
    n_samples: int
    n_outer_folds: int
    n_inner_folds: int
    outer_folds: list[OuterFoldSplit]

    def split_id(self, fold_id: int) -> str:
        """Compute a canonical SHA-256 identifier for a specific outer fold and its inner folds."""
        fold = self.outer_folds[fold_id]
        payload = {
            "dataset_id": self.dataset_id,
            "subsample_variant_id": self.subsample_variant_id,
            "dataset_sha256": self.dataset_sha256,
            "fold_id": fold.fold_id,
            "train_idx": fold.train_idx,
            "test_idx": fold.test_idx,
            "inner_folds": [
                {
                    "inner_fold_id": inner.inner_fold_id,
                    "train_idx": inner.train_idx,
                    "val_idx": inner.val_idx,
                }
                for inner in fold.inner_folds
            ],
        }
        import json

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSplits:
        outer_folds = [
            OuterFoldSplit(
                fold_id=int(of["fold_id"]),
                train_idx=[int(i) for i in of["train_idx"]],
                test_idx=[int(i) for i in of["test_idx"]],
                inner_folds=[
                    InnerFoldSplit(
                        inner_fold_id=int(inf["inner_fold_id"]),
                        train_idx=[int(i) for i in inf["train_idx"]],
                        val_idx=[int(i) for i in inf["val_idx"]],
                    )
                    for inf in of["inner_folds"]
                ],
            )
            for of in data["outer_folds"]
        ]
        return cls(
            dataset_id=str(data["dataset_id"]),
            subsample_variant_id=str(data["subsample_variant_id"]),
            dataset_sha256=str(data["dataset_sha256"]),
            n_samples=int(data["n_samples"]),
            n_outer_folds=int(data["n_outer_folds"]),
            n_inner_folds=int(data["n_inner_folds"]),
            outer_folds=outer_folds,
        )


def _validate_nested_split_invariants(splits: DatasetSplits) -> None:
    """Assert strict disjointness, subset containment, and full coverage."""
    all_test_indices: list[int] = []
    full_range = set(range(splits.n_samples))

    for fold in splits.outer_folds:
        train_set = set(fold.train_idx)
        test_set = set(fold.test_idx)
        if len(train_set) != len(fold.train_idx) or len(test_set) != len(fold.test_idx):
            raise ValueError(f"Duplicate indices in outer fold {fold.fold_id}.")
        if train_set & test_set:
            raise ValueError(f"Leakage detected: train/test overlap in outer fold {fold.fold_id}.")
        if (train_set | test_set) != full_range:
            raise ValueError(f"Outer fold {fold.fold_id} does not partition all samples.")
        all_test_indices.extend(fold.test_idx)

        all_inner_val: list[int] = []
        for inner in fold.inner_folds:
            in_tr = set(inner.train_idx)
            in_va = set(inner.val_idx)
            if len(in_tr) != len(inner.train_idx) or len(in_va) != len(inner.val_idx):
                raise ValueError(
                    f"Duplicate indices in outer={fold.fold_id}, inner={inner.inner_fold_id}."
                )
            if in_tr & in_va:
                raise ValueError(
                    f"Leakage detected: inner train/val overlap in "
                    f"outer={fold.fold_id}, inner={inner.inner_fold_id}."
                )
            if (in_tr | in_va) != train_set:
                raise ValueError(
                    f"Inner fold {inner.inner_fold_id} of outer fold {fold.fold_id} "
                    f"does not strictly partition outer train_idx."
                )
            all_inner_val.extend(inner.val_idx)

        if sorted(all_inner_val) != sorted(fold.train_idx):
            raise ValueError(
                f"Inner validation folds do not exactly cover outer train_idx "
                f"for outer fold {fold.fold_id}."
            )

    if sorted(all_test_indices) != list(range(splits.n_samples)):
        raise ValueError("Outer test folds do not exactly cover every sample once.")


def build_nested_splits(
    y: np.ndarray,
    *,
    dataset_id: str,
    subsample_variant_id: str,
    dataset_sha256: str,
    master_seed: int,
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
) -> DatasetSplits:
    """Build deterministic nested StratifiedKFold splits with absolute sample indices."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D label array, got shape {y_arr.shape}.")
    n_samples = int(y_arr.shape[0])

    outer_seed = derive_int_seed(master_seed, "outer_split", dataset_id, subsample_variant_id)
    outer_skf = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=outer_seed)

    outer_folds: list[OuterFoldSplit] = []
    for fold_id, (tr_idx, te_idx) in enumerate(outer_skf.split(np.zeros(n_samples), y_arr)):
        tr_abs = sorted(int(i) for i in tr_idx)
        te_abs = sorted(int(i) for i in te_idx)
        tr_abs_arr = np.asarray(tr_abs, dtype=np.int64)
        y_tr = y_arr[tr_abs_arr]

        inner_seed = derive_int_seed(
            master_seed, "inner_split", dataset_id, subsample_variant_id, fold_id
        )
        inner_skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=inner_seed)

        inner_folds: list[InnerFoldSplit] = []
        for inner_id, (in_tr_rel, in_va_rel) in enumerate(
            inner_skf.split(np.zeros(len(tr_abs_arr)), y_tr)
        ):
            in_tr_abs = sorted(int(i) for i in tr_abs_arr[in_tr_rel])
            in_va_abs = sorted(int(i) for i in tr_abs_arr[in_va_rel])
            inner_folds.append(
                InnerFoldSplit(
                    inner_fold_id=inner_id,
                    train_idx=in_tr_abs,
                    val_idx=in_va_abs,
                )
            )

        outer_folds.append(
            OuterFoldSplit(
                fold_id=fold_id,
                train_idx=tr_abs,
                test_idx=te_abs,
                inner_folds=inner_folds,
            )
        )

    splits = DatasetSplits(
        dataset_id=dataset_id,
        subsample_variant_id=subsample_variant_id,
        dataset_sha256=dataset_sha256,
        n_samples=n_samples,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        outer_folds=outer_folds,
    )
    _validate_nested_split_invariants(splits)
    return splits


def save_splits_manifest(splits_map: dict[str, DatasetSplits], path: Path | str) -> Path:
    """Persist a dictionary of DatasetSplits atomically as splits_manifest.json."""
    payload = {key: ds_splits.to_dict() for key, ds_splits in sorted(splits_map.items())}
    return atomic_write_json(payload, path)


def load_splits_manifest(path: Path | str) -> dict[str, DatasetSplits]:
    """Load and validate a splits_manifest.json file."""
    raw = read_json(path)
    result: dict[str, DatasetSplits] = {}
    for key, entry in raw.items():
        ds_splits = DatasetSplits.from_dict(entry)
        _validate_nested_split_invariants(ds_splits)
        result[key] = ds_splits
    return result
