"""Parallel benchmark orchestrator with atomic resume-safe checkpoints and consolidation."""

from __future__ import annotations

import json
import os
import resource
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from qml_model_selection.benchmark.splits import load_splits_manifest
from qml_model_selection.benchmark.synthetic.base import compute_dataset_sha256
from qml_model_selection.config import ClassicalModelConfig, QuantumModelConfig
from qml_model_selection.features.circuit_descriptors import extract_circuit_descriptors
from qml_model_selection.models.base import FoldEvaluationOutput
from qml_model_selection.models.classical import evaluate_classical_fold
from qml_model_selection.models.quantum.kernels import evaluate_kernel_pair_fold
from qml_model_selection.models.quantum.vqc import evaluate_vqc_fold
from qml_model_selection.runner.jobs import (
    ClassicalJob,
    DatasetBundleRef,
    KernelPairJob,
    VQCJob,
    canonical_job_key,
    checkpoint_filename,
    expected_checkpoint_specs,
)
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet, read_json
from qml_model_selection.version import PIPELINE_VERSION

_VERIFIED_DATASET_CACHE: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray, Any]] = {}


def _worker_init() -> None:
    """Prevent thread oversubscription and reset per-worker dataset cache."""
    _VERIFIED_DATASET_CACHE.clear()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/qml_msl_mpl")
    import torch

    torch.set_num_threads(1)


def _peak_rss_mb() -> float:
    rss_proc = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    ru_maxrss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return float(max(rss_proc, ru_maxrss_mb))


def _load_dataset_and_fold(
    ref: DatasetBundleRef,
    fold_id: int,
) -> tuple[np.ndarray, np.ndarray, Any]:
    cache_key = (ref.npz_path, ref.splits_path, ref.splits_key, ref.dataset_sha256)
    cached = _VERIFIED_DATASET_CACHE.get(cache_key)
    if cached is not None:
        X, y, ds_splits = cached
        return X, y, ds_splits.outer_folds[fold_id]

    with np.load(ref.npz_path) as data:
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.int64)

    actual_sha = compute_dataset_sha256(X, y)
    if actual_sha != ref.dataset_sha256:
        raise ValueError(
            f"Dataset SHA-256 mismatch for '{ref.dataset_id}': "
            f"expected {ref.dataset_sha256}, got {actual_sha}."
        )

    splits_map = load_splits_manifest(ref.splits_path)
    ds_splits = splits_map[ref.splits_key]
    if ds_splits.dataset_sha256 != ref.dataset_sha256:
        raise ValueError(
            f"Splits manifest SHA-256 mismatch for '{ref.dataset_id}': "
            f"expected {ref.dataset_sha256}, got {ds_splits.dataset_sha256}."
        )

    _VERIFIED_DATASET_CACHE[cache_key] = (X, y, ds_splits)
    return X, y, ds_splits.outer_folds[fold_id]


def _make_ok_checkpoint(
    *,
    experiment_id: str,
    ref: DatasetBundleRef,
    fold_id: int,
    init_seed: int,
    config_hash: str,
    out: FoldEvaluationOutput,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "dataset_id": ref.dataset_id,
        "subsample_variant_id": ref.subsample_variant_id,
        "dataset_source": ref.dataset_source,
        "family_id": ref.family_id,
        "profile_id": ref.profile_id,
        "n_features_target": int(ref.n_features_target),
        "n_features_raw": int(ref.n_features_raw),
        "external_origin_type": ref.external_origin_type,
        "config_id": out.config_id,
        "fold_id": int(fold_id),
        "init_seed": int(init_seed),
        "status": "ok",
        "error_message": None,
        "roc_auc_test": float(out.roc_auc_test),
        "roc_auc_train": float(out.roc_auc_train),
        "balanced_acc_test": float(out.balanced_acc_test),
        "f1_macro_test": float(out.f1_macro_test),
        "best_inner_params_json": json.dumps(out.best_inner_params, sort_keys=True),
        "fit_time_sec": float(out.fit_time_sec),
        "eval_time_sec": float(out.eval_time_sec),
        "peak_rss_mb": _peak_rss_mb(),
        "diagnostics_json": json.dumps(out.diagnostics, sort_keys=True),
        "pipeline_version": PIPELINE_VERSION,
        "config_hash": config_hash,
        "predictions": {
            "sample_idx": out.test_indices,
            "y_true": out.y_true_test,
            "y_score": out.y_score_test,
            "y_pred_default": out.y_pred_test,
        },
    }


def _make_failed_checkpoint(
    *,
    experiment_id: str,
    ref: DatasetBundleRef,
    config_id: str,
    fold_id: int,
    init_seed: int,
    config_hash: str,
    exc: BaseException,
) -> dict[str, Any]:
    err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return {
        "experiment_id": experiment_id,
        "dataset_id": ref.dataset_id,
        "subsample_variant_id": ref.subsample_variant_id,
        "dataset_source": ref.dataset_source,
        "family_id": ref.family_id,
        "profile_id": ref.profile_id,
        "n_features_target": int(ref.n_features_target),
        "n_features_raw": int(ref.n_features_raw),
        "external_origin_type": ref.external_origin_type,
        "config_id": config_id,
        "fold_id": int(fold_id),
        "init_seed": int(init_seed),
        "status": "failed",
        "error_message": err,
        "roc_auc_test": float("nan"),
        "roc_auc_train": float("nan"),
        "balanced_acc_test": float("nan"),
        "f1_macro_test": float("nan"),
        "best_inner_params_json": "{}",
        "fit_time_sec": float("nan"),
        "eval_time_sec": float("nan"),
        "peak_rss_mb": _peak_rss_mb(),
        "diagnostics_json": "{}",
        "pipeline_version": PIPELINE_VERSION,
        "config_hash": config_hash,
        "predictions": None,
    }


def _execute_kernel_pair_job(args: tuple[KernelPairJob, str]) -> list[str]:
    job, checkpoints_dir_str = args
    checkpoints_dir = Path(checkpoints_dir_str)
    written: list[str] = []
    try:
        X, y, outer_fold = _load_dataset_and_fold(job.dataset_ref, job.fold_id)
        outputs = evaluate_kernel_pair_fold(
            job.encoding_family,
            X,
            y,
            outer_fold,
            d_target=job.dataset_ref.n_features_target,
            fqk_config_id=job.fqk_config_id,
            pqk_config_id=job.pqk_config_id,
            run_fqk=job.run_fqk,
            run_pqk=job.run_pqk,
        )
        if job.run_fqk and job.fqk_config_id in outputs:
            ckpt = _make_ok_checkpoint(
                experiment_id=job.experiment_id,
                ref=job.dataset_ref,
                fold_id=job.fold_id,
                init_seed=0,
                config_hash=job.fqk_config_hash,
                out=outputs[job.fqk_config_id],
            )
            fname = checkpoint_filename(
                job.experiment_id,
                job.dataset_ref.dataset_id,
                job.dataset_ref.subsample_variant_id,
                job.fqk_config_id,
                job.fold_id,
                0,
            )
            atomic_write_json(ckpt, checkpoints_dir / fname)
            written.append("ok")
        if job.run_pqk and job.pqk_config_id in outputs:
            ckpt = _make_ok_checkpoint(
                experiment_id=job.experiment_id,
                ref=job.dataset_ref,
                fold_id=job.fold_id,
                init_seed=0,
                config_hash=job.pqk_config_hash,
                out=outputs[job.pqk_config_id],
            )
            fname = checkpoint_filename(
                job.experiment_id,
                job.dataset_ref.dataset_id,
                job.dataset_ref.subsample_variant_id,
                job.pqk_config_id,
                job.fold_id,
                0,
            )
            atomic_write_json(ckpt, checkpoints_dir / fname)
            written.append("ok")
    except Exception as exc:
        if job.run_fqk:
            ckpt = _make_failed_checkpoint(
                experiment_id=job.experiment_id,
                ref=job.dataset_ref,
                config_id=job.fqk_config_id,
                fold_id=job.fold_id,
                init_seed=0,
                config_hash=job.fqk_config_hash,
                exc=exc,
            )
            fname = checkpoint_filename(
                job.experiment_id,
                job.dataset_ref.dataset_id,
                job.dataset_ref.subsample_variant_id,
                job.fqk_config_id,
                job.fold_id,
                0,
            )
            atomic_write_json(ckpt, checkpoints_dir / fname)
            written.append("failed")
        if job.run_pqk:
            ckpt = _make_failed_checkpoint(
                experiment_id=job.experiment_id,
                ref=job.dataset_ref,
                config_id=job.pqk_config_id,
                fold_id=job.fold_id,
                init_seed=0,
                config_hash=job.pqk_config_hash,
                exc=exc,
            )
            fname = checkpoint_filename(
                job.experiment_id,
                job.dataset_ref.dataset_id,
                job.dataset_ref.subsample_variant_id,
                job.pqk_config_id,
                job.fold_id,
                0,
            )
            atomic_write_json(ckpt, checkpoints_dir / fname)
            written.append("failed")
    return written


def _execute_vqc_job(args: tuple[VQCJob, str]) -> list[str]:
    job, checkpoints_dir_str = args
    checkpoints_dir = Path(checkpoints_dir_str)
    cfg = QuantumModelConfig.model_validate(job.config_dict)
    fname = checkpoint_filename(
        job.experiment_id,
        job.dataset_ref.dataset_id,
        job.dataset_ref.subsample_variant_id,
        cfg.config_id,
        job.fold_id,
        job.init_seed,
    )
    try:
        X, y, outer_fold = _load_dataset_and_fold(job.dataset_ref, job.fold_id)
        out = evaluate_vqc_fold(
            cfg,
            X,
            y,
            outer_fold,
            d_target=job.dataset_ref.n_features_target,
            master_seed=job.master_seed,
            dataset_id=job.dataset_ref.dataset_id,
            subsample_variant_id=job.dataset_ref.subsample_variant_id,
            init_seed=job.init_seed,
        )
        ckpt = _make_ok_checkpoint(
            experiment_id=job.experiment_id,
            ref=job.dataset_ref,
            fold_id=job.fold_id,
            init_seed=job.init_seed,
            config_hash=job.config_hash,
            out=out,
        )
        atomic_write_json(ckpt, checkpoints_dir / fname)
        return ["ok"]
    except Exception as exc:
        ckpt = _make_failed_checkpoint(
            experiment_id=job.experiment_id,
            ref=job.dataset_ref,
            config_id=cfg.config_id,
            fold_id=job.fold_id,
            init_seed=job.init_seed,
            config_hash=job.config_hash,
            exc=exc,
        )
        atomic_write_json(ckpt, checkpoints_dir / fname)
        return ["failed"]


def _execute_classical_job(args: tuple[ClassicalJob, str]) -> list[str]:
    job, checkpoints_dir_str = args
    checkpoints_dir = Path(checkpoints_dir_str)
    cfg = ClassicalModelConfig.model_validate(job.config_dict)
    fname = checkpoint_filename(
        job.experiment_id,
        job.dataset_ref.dataset_id,
        job.dataset_ref.subsample_variant_id,
        cfg.config_id,
        job.fold_id,
        0,
    )
    try:
        X, y, outer_fold = _load_dataset_and_fold(job.dataset_ref, job.fold_id)
        out = evaluate_classical_fold(
            cfg,
            X,
            y,
            outer_fold,
            d_target=job.dataset_ref.n_features_target,
            master_seed=job.master_seed,
            dataset_id=job.dataset_ref.dataset_id,
            subsample_variant_id=job.dataset_ref.subsample_variant_id,
        )
        ckpt = _make_ok_checkpoint(
            experiment_id=job.experiment_id,
            ref=job.dataset_ref,
            fold_id=job.fold_id,
            init_seed=0,
            config_hash=job.config_hash,
            out=out,
        )
        atomic_write_json(ckpt, checkpoints_dir / fname)
        return ["ok"]
    except Exception as exc:
        ckpt = _make_failed_checkpoint(
            experiment_id=job.experiment_id,
            ref=job.dataset_ref,
            config_id=cfg.config_id,
            fold_id=job.fold_id,
            init_seed=0,
            config_hash=job.config_hash,
            exc=exc,
        )
        atomic_write_json(ckpt, checkpoints_dir / fname)
        return ["failed"]


def _is_checkpoint_complete(
    path: Path, expected_hash: str, expected_experiment_id: str
) -> bool:
    if not path.exists():
        return False
    try:
        data = read_json(path)
    except Exception:
        return False
    return (
        data.get("status") == "ok"
        and data.get("config_hash") == expected_hash
        and data.get("experiment_id") == expected_experiment_id
    )


def _run_job_pool(fn: Any, payloads: list[Any], workers: int) -> list[str]:
    if not payloads:
        return []
    statuses: list[str] = []
    if workers <= 1 or len(payloads) == 1:
        for item in payloads:
            statuses.extend(fn(item))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            for res in pool.map(fn, payloads):
                statuses.extend(res)
    return statuses


class BenchmarkOrchestrator:
    """Schedules kernel pairs, VQCs, and classical baselines with atomic resume."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        kernel_workers: int = 8,
        vqc_workers: int = 4,
        classical_workers: int = 4,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.kernel_workers = int(kernel_workers)
        self.vqc_workers = int(vqc_workers)
        self.classical_workers = int(classical_workers)
        self._last_expected_specs: list[dict[str, Any]] | None = None

    def run_jobs(
        self,
        *,
        kernel_pair_jobs: list[KernelPairJob] | None = None,
        vqc_jobs: list[VQCJob] | None = None,
        classical_jobs: list[ClassicalJob] | None = None,
    ) -> dict[str, int]:
        """Run pending jobs (skipping valid completed checkpoints) and return counts."""
        ckpt_dir_str = str(self.checkpoints_dir)
        self._last_expected_specs = expected_checkpoint_specs(
            kernel_pair_jobs or [], vqc_jobs or [], classical_jobs or []
        )
        skipped = 0
        ok_count = 0
        failed_count = 0

        pending_kernels: list[tuple[KernelPairJob, str]] = []
        for kj in kernel_pair_jobs or []:
            fqk_path = self.checkpoints_dir / checkpoint_filename(
                kj.experiment_id,
                kj.dataset_ref.dataset_id,
                kj.dataset_ref.subsample_variant_id,
                kj.fqk_config_id,
                kj.fold_id,
                0,
            )
            pqk_path = self.checkpoints_dir / checkpoint_filename(
                kj.experiment_id,
                kj.dataset_ref.dataset_id,
                kj.dataset_ref.subsample_variant_id,
                kj.pqk_config_id,
                kj.fold_id,
                0,
            )
            need_fqk = kj.run_fqk and not _is_checkpoint_complete(
                fqk_path, kj.fqk_config_hash, kj.experiment_id
            )
            need_pqk = kj.run_pqk and not _is_checkpoint_complete(
                pqk_path, kj.pqk_config_hash, kj.experiment_id
            )
            if kj.run_fqk and not need_fqk:
                skipped += 1
            if kj.run_pqk and not need_pqk:
                skipped += 1
            if need_fqk or need_pqk:
                filtered = KernelPairJob(
                    experiment_id=kj.experiment_id,
                    dataset_ref=kj.dataset_ref,
                    encoding_family=kj.encoding_family,
                    fold_id=kj.fold_id,
                    fqk_config_id=kj.fqk_config_id,
                    pqk_config_id=kj.pqk_config_id,
                    fqk_spec=kj.fqk_spec,
                    pqk_spec=kj.pqk_spec,
                    fqk_config_hash=kj.fqk_config_hash,
                    pqk_config_hash=kj.pqk_config_hash,
                    run_fqk=need_fqk,
                    run_pqk=need_pqk,
                )
                pending_kernels.append((filtered, ckpt_dir_str))

        pending_vqcs: list[tuple[VQCJob, str]] = []
        for vj in vqc_jobs or []:
            cfg_id = str(vj.config_dict["config_id"])
            path = self.checkpoints_dir / checkpoint_filename(
                vj.experiment_id,
                vj.dataset_ref.dataset_id,
                vj.dataset_ref.subsample_variant_id,
                cfg_id,
                vj.fold_id,
                vj.init_seed,
            )
            if _is_checkpoint_complete(path, vj.config_hash, vj.experiment_id):
                skipped += 1
            else:
                pending_vqcs.append((vj, ckpt_dir_str))

        pending_classical: list[tuple[ClassicalJob, str]] = []
        for cj in classical_jobs or []:
            cfg_id = str(cj.config_dict["config_id"])
            path = self.checkpoints_dir / checkpoint_filename(
                cj.experiment_id,
                cj.dataset_ref.dataset_id,
                cj.dataset_ref.subsample_variant_id,
                cfg_id,
                cj.fold_id,
                0,
            )
            if _is_checkpoint_complete(path, cj.config_hash, cj.experiment_id):
                skipped += 1
            else:
                pending_classical.append((cj, ckpt_dir_str))

        for statuses in (
            _run_job_pool(_execute_kernel_pair_job, pending_kernels, self.kernel_workers),
            _run_job_pool(_execute_vqc_job, pending_vqcs, self.vqc_workers),
            _run_job_pool(_execute_classical_job, pending_classical, self.classical_workers),
        ):
            ok_count += sum(1 for s in statuses if s == "ok")
            failed_count += sum(1 for s in statuses if s == "failed")

        return {
            "executed": ok_count + failed_count,
            "ok": ok_count,
            "failed": failed_count,
            "skipped": skipped,
        }

    def consolidate(
        self,
        *,
        quantum_configs: dict[str, QuantumModelConfig] | None = None,
        expected_specs: list[dict[str, Any]] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Consolidate scheduled checkpoints into fold_results, predictions, and summary."""
        fold_rows: list[dict[str, Any]] = []
        pred_rows: list[dict[str, Any]] = []
        specs = expected_specs if expected_specs is not None else self._last_expected_specs
        expected_counts: dict[tuple[str, str, str, str], int] | None = None

        if specs is not None:
            expected_counts = {}
            ckpt_paths: list[tuple[Path, dict[str, Any] | None]] = []
            for spec in specs:
                grp_key = (
                    str(spec["experiment_id"]),
                    str(spec["dataset_id"]),
                    str(spec["subsample_variant_id"]),
                    str(spec["config_id"]),
                )
                expected_counts[grp_key] = expected_counts.get(grp_key, 0) + 1
                path = self.checkpoints_dir / str(spec["filename"])
                if path.exists():
                    ckpt_paths.append((path, spec))
        else:
            ckpt_paths = [(p, None) for p in sorted(self.checkpoints_dir.glob("*.json"))]

        for path, spec in ckpt_paths:
            ckpt = read_json(path)
            if spec is not None:
                ckpt_key = canonical_job_key(
                    str(ckpt.get("experiment_id", "")),
                    str(ckpt.get("dataset_id", "")),
                    str(ckpt.get("subsample_variant_id", "")),
                    str(ckpt.get("config_id", "")),
                    int(ckpt.get("fold_id", -1)),
                    int(ckpt.get("init_seed", -1)),
                )
                if ckpt_key != str(spec["job_key"]):
                    continue
            preds = ckpt.pop("predictions", None)
            fold_rows.append(ckpt)
            if preds is not None and ckpt.get("status") == "ok":
                for idx, yt, ys, yp in zip(
                    preds["sample_idx"],
                    preds["y_true"],
                    preds["y_score"],
                    preds["y_pred_default"],
                    strict=True,
                ):
                    pred_rows.append(
                        {
                            "experiment_id": ckpt["experiment_id"],
                            "dataset_id": ckpt["dataset_id"],
                            "subsample_variant_id": ckpt["subsample_variant_id"],
                            "config_id": ckpt["config_id"],
                            "fold_id": int(ckpt["fold_id"]),
                            "init_seed": int(ckpt["init_seed"]),
                            "sample_idx": int(idx),
                            "y_true": int(yt),
                            "y_score": float(ys),
                            "y_pred_default": int(yp),
                        }
                    )

        fold_df = pd.DataFrame(fold_rows)
        pred_df = pd.DataFrame(pred_rows)
        summary_df = _build_summary_df(
            fold_df,
            quantum_configs=quantum_configs or {},
            expected_counts=expected_counts,
        )

        atomic_write_parquet(fold_df, self.run_dir / "fold_results.parquet")
        atomic_write_parquet(pred_df, self.run_dir / "predictions.parquet")
        atomic_write_parquet(summary_df, self.run_dir / "summary_results.parquet")
        return fold_df, pred_df, summary_df


def _build_summary_df(
    fold_df: pd.DataFrame,
    *,
    quantum_configs: dict[str, QuantumModelConfig],
    expected_counts: dict[tuple[str, str, str, str], int] | None = None,
) -> pd.DataFrame:
    """Aggregate (experiment, dataset, variant, config) requiring 100% ok runs for targets."""
    if fold_df.empty:
        return pd.DataFrame()

    desc_cache: dict[tuple[str, int], dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    group_cols = ["experiment_id", "dataset_id", "subsample_variant_id", "config_id"]
    for (exp_id, ds_id, variant_id, config_id), grp in fold_df.groupby(group_cols, sort=True):
        ok_grp = grp[grp["status"] == "ok"]
        n_total_runs = int(len(grp))
        n_ok_runs = int(len(ok_grp))
        n_failed_runs = n_total_runs - n_ok_runs
        grp_key = (str(exp_id), str(ds_id), str(variant_id), str(config_id))
        n_expected_runs = (
            int(expected_counts[grp_key])
            if expected_counts is not None and grp_key in expected_counts
            else n_total_runs
        )
        is_complete = bool(
            n_expected_runs > 0
            and n_failed_runs == 0
            and n_ok_runs == n_expected_runs
            and n_total_runs == n_expected_runs
        )
        first = grp.iloc[0]

        d_target = int(first["n_features_target"])
        row: dict[str, Any] = {
            "experiment_id": str(exp_id),
            "dataset_id": str(ds_id),
            "subsample_variant_id": str(variant_id),
            "dataset_source": first["dataset_source"],
            "family_id": first["family_id"],
            "profile_id": first["profile_id"],
            "n_features_target": d_target,
            "n_features_raw": int(first["n_features_raw"]),
            "external_origin_type": first["external_origin_type"],
            "config_id": str(config_id),
            "n_runs_expected": n_expected_runs,
            "n_runs_total": n_total_runs,
            "n_runs_ok": n_ok_runs,
            "n_runs_failed": n_failed_runs,
            "is_complete": is_complete,
        }

        if is_complete:
            # Exact v1.0.0 decomposition (ddof=1), gated on 100% ok runs.
            per_fold_means = ok_grp.groupby("fold_id")["roc_auc_test"].mean()
            mu = float(per_fold_means.mean())
            n_folds = int(per_fold_means.shape[0])
            sigma_fold = float(per_fold_means.std(ddof=1)) if n_folds >= 2 else float("nan")

            per_fold_seed_counts = ok_grp.groupby("fold_id")["init_seed"].nunique()
            has_multi_seed = bool(int(per_fold_seed_counts.max()) > 1)
            if has_multi_seed:
                seed_vars = [
                    float(sub["roc_auc_test"].var(ddof=1))
                    for _, sub in ok_grp.groupby("fold_id")
                    if len(sub) >= 2
                ]
                sigma_seed = float(np.sqrt(np.mean(seed_vars))) if seed_vars else float("nan")
                sigma_total = (
                    float(ok_grp["roc_auc_test"].std(ddof=1)) if n_ok_runs >= 2 else float("nan")
                )
                if np.isfinite(sigma_fold) and np.isfinite(sigma_seed):
                    denom = sigma_fold**2 + sigma_seed**2
                    seed_share = float((sigma_seed**2) / denom) if denom > 1e-12 else 0.0
                else:
                    seed_share = float("nan")
            else:
                sigma_seed = float("nan")
                sigma_total = sigma_fold
                seed_share = float("nan")

            row.update(
                {
                    "roc_auc_mean": mu,
                    "roc_auc_std_folds": sigma_fold,
                    "roc_auc_std_seeds": sigma_seed,
                    "roc_auc_std_total": sigma_total,
                    "seed_variance_share": seed_share,
                    "balanced_acc_mean": float(ok_grp["balanced_acc_test"].mean()),
                    "f1_macro_mean": float(ok_grp["f1_macro_test"].mean()),
                    "fit_time_mean_sec": float(ok_grp["fit_time_sec"].mean()),
                    "eval_time_mean_sec": float(ok_grp["eval_time_sec"].mean()),
                    "peak_rss_max_mb": float(ok_grp["peak_rss_mb"].max()),
                }
            )

            diags = [json.loads(s) for s in ok_grp["diagnostics_json"]]
            for dkey in (
                "kta",
                "ckta",
                "kernel_offdiag_mean",
                "kernel_offdiag_var",
                "kernel_erank",
                "kernel_erank_ratio",
                "vqc_best_epoch",
                "vqc_init_grad_norm",
                "vqc_init_grad_var",
                "pca_var_explained",
            ):
                vals = [float(d[dkey]) for d in diags if dkey in d and d[dkey] is not None]
                finite = [v for v in vals if np.isfinite(v)]
                row[f"{dkey}_mean"] = float(np.mean(finite)) if finite else float("nan")
        else:
            row.update(
                {
                    "roc_auc_mean": float("nan"),
                    "roc_auc_std_folds": float("nan"),
                    "roc_auc_std_seeds": float("nan"),
                    "roc_auc_std_total": float("nan"),
                    "seed_variance_share": float("nan"),
                    "balanced_acc_mean": float("nan"),
                    "f1_macro_mean": float("nan"),
                }
            )

        if str(config_id) in quantum_configs:
            key = (str(config_id), d_target)
            if key not in desc_cache:
                desc_cache[key] = extract_circuit_descriptors(
                    quantum_configs[str(config_id)], d_target
                )
            for dk, dv in desc_cache[key].items():
                if dk != "config_id":
                    row[dk] = dv

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)
