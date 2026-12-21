"""End-to-end tests for BenchmarkOrchestrator atomic checkpoints, resume, and failure logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from qml_model_selection.benchmark.splits import build_nested_splits, save_splits_manifest
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import (
    QuantumModelConfig,
    load_classical_catalog,
    load_quantum_catalog,
    load_synthetic_config,
)
from qml_model_selection.runner.jobs import (
    ClassicalJob,
    DatasetBundleRef,
    KernelPairJob,
    VQCJob,
    checkpoint_filename,
    expected_checkpoint_specs,
)
from qml_model_selection.runner.manifest import (
    collect_environment_manifest,
    compute_execution_config_hash,
)
from qml_model_selection.runner.orchestrator import BenchmarkOrchestrator
from qml_model_selection.storage.io import atomic_write_json, read_json

ROOT = Path(__file__).resolve().parents[1]


def test_orchestrator_resume_predictions_variance_and_failure_status(tmp_path: Path) -> None:
    cfg = load_synthetic_config(ROOT / "configs" / "datasets" / "synthetic_v1.yaml")
    qcat = load_quantum_catalog(ROOT / "configs" / "models" / "quantum_catalog_v1.yaml")
    ccat = load_classical_catalog(ROOT / "configs" / "models" / "classical_v1.yaml")
    qmap = {m.config_id: m for m in qcat.models}

    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[0],
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    npz_path = tmp_path / f"{ds.dataset_id}.npz"
    np.savez_compressed(npz_path, X=ds.X, y=ds.y, y_clean=ds.y_clean)
    splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    splits_path = tmp_path / "splits_manifest.json"
    splits_key = f"{ds.dataset_id}__full"
    save_splits_manifest({splits_key: splits}, splits_path)

    ref = DatasetBundleRef(
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_source="synthetic",
        family_id=ds.family_id,
        profile_id=ds.profile_id,
        n_features_target=4,
        n_features_raw=4,
        external_origin_type="synthetic",
        dataset_sha256=ds.metadata["dataset_sha256"],
        npz_path=str(npz_path),
        splits_path=str(splits_path),
        splits_key=splits_key,
    )
    env = collect_environment_manifest(ROOT)

    # Use shorter VQC epoch cap for fast end-to-end test execution.
    amp_vqc_fast = QuantumModelConfig.model_validate(
        {**qmap["vqc_std_amp_he"].model_dump(), "vqc_epochs": 12, "vqc_patience": 5}
    )

    kernel_jobs: list[KernelPairJob] = []
    vqc_jobs: list[VQCJob] = []
    classical_jobs: list[ClassicalJob] = []

    for fold_id in (0, 1):
        sid = splits.split_id(fold_id)
        fqk_cfg = qmap["fqk_zz_iqp"].model_dump()
        pqk_cfg = qmap["pqk_zz_iqp"].model_dump()
        kernel_jobs.append(
            KernelPairJob(
                experiment_id="test_run",
                dataset_ref=ref,
                encoding_family="zz_iqp",
                fold_id=fold_id,
                fqk_config_id="fqk_zz_iqp",
                pqk_config_id="pqk_zz_iqp",
                fqk_spec=fqk_cfg,
                pqk_spec=pqk_cfg,
                fqk_config_hash=compute_execution_config_hash(
                    env_manifest=env,
                    dataset_sha256=ref.dataset_sha256,
                    subsample_variant_id="full",
                    split_id=sid,
                    config_spec=fqk_cfg,
                    master_seed=cfg.master_seed,
                    init_seed=0,
                ),
                pqk_config_hash=compute_execution_config_hash(
                    env_manifest=env,
                    dataset_sha256=ref.dataset_sha256,
                    subsample_variant_id="full",
                    split_id=sid,
                    config_spec=pqk_cfg,
                    master_seed=cfg.master_seed,
                    init_seed=0,
                ),
            )
        )
        for init_seed in (0, 1):
            v_dict = amp_vqc_fast.model_dump()
            vqc_jobs.append(
                VQCJob(
                    experiment_id="test_run",
                    dataset_ref=ref,
                    config_dict=v_dict,
                    fold_id=fold_id,
                    init_seed=init_seed,
                    master_seed=cfg.master_seed,
                    config_hash=compute_execution_config_hash(
                        env_manifest=env,
                        dataset_sha256=ref.dataset_sha256,
                        subsample_variant_id="full",
                        split_id=sid,
                        config_spec=v_dict,
                        master_seed=cfg.master_seed,
                        init_seed=init_seed,
                    ),
                )
            )
        for c_cfg in ccat.models:
            c_dict = c_cfg.model_dump()
            classical_jobs.append(
                ClassicalJob(
                    experiment_id="test_run",
                    dataset_ref=ref,
                    config_dict=c_dict,
                    fold_id=fold_id,
                    master_seed=cfg.master_seed,
                    config_hash=compute_execution_config_hash(
                        env_manifest=env,
                        dataset_sha256=ref.dataset_sha256,
                        subsample_variant_id="full",
                        split_id=sid,
                        config_spec=c_dict,
                        master_seed=cfg.master_seed,
                        init_seed=0,
                    ),
                )
            )

    run_dir = tmp_path / "run_e2e"
    orch = BenchmarkOrchestrator(run_dir, kernel_workers=1, vqc_workers=1, classical_workers=1)

    # First run: 2*(2 kernel + 2 VQC seeds + 3 classical) = 14 checkpoints.
    stats1 = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs, vqc_jobs=vqc_jobs, classical_jobs=classical_jobs
    )
    assert stats1 == {"executed": 14, "ok": 14, "failed": 0, "skipped": 0}

    # Verify distinct filenames include experiment_id, subsample_variant_id, and init_seed.
    ckpts = sorted(p.name for p in (run_dir / "checkpoints").glob("*.json"))
    assert len(ckpts) == 14
    assert all(name.startswith("test_run__") for name in ckpts)
    assert any("__full__vqc_std_amp_he__f0__s0.json" in name for name in ckpts)
    assert any("__full__vqc_std_amp_he__f0__s1.json" in name for name in ckpts)

    # Re-run skips 100% of completed checkpoints.
    stats2 = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs, vqc_jobs=vqc_jobs, classical_jobs=classical_jobs
    )
    assert stats2 == {"executed": 0, "ok": 0, "failed": 0, "skipped": 14}

    # Delete exactly 1 VQC seed checkpoint and resume -> executes only that 1 job.
    del_path = run_dir / "checkpoints" / checkpoint_filename(
        "test_run", ref.dataset_id, "full", "vqc_std_amp_he", 1, 1
    )
    del_path.unlink()
    stats3 = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs, vqc_jobs=vqc_jobs, classical_jobs=classical_jobs
    )
    assert stats3 == {"executed": 1, "ok": 1, "failed": 0, "skipped": 13}

    expected_specs = expected_checkpoint_specs(kernel_jobs, vqc_jobs, classical_jobs)
    fold_df, pred_df, summary_df = orch.consolidate(
        quantum_configs={**qmap, "vqc_std_amp_he": amp_vqc_fast},
        expected_specs=expected_specs,
    )
    assert len(fold_df) == 14
    assert (fold_df["status"] == "ok").all()
    assert summary_df["is_complete"].all()

    # Recompute ROC-AUC from predictions.parquet and assert exact match.
    for _, row in fold_df.iterrows():
        sub = pred_df[
            (pred_df["config_id"] == row["config_id"])
            & (pred_df["fold_id"] == row["fold_id"])
            & (pred_df["init_seed"] == row["init_seed"])
        ]
        recomputed = float(roc_auc_score(sub["y_true"], sub["y_score"]))
        assert np.isclose(recomputed, row["roc_auc_test"], atol=1e-12, rtol=1e-12)

    # Verify NaN for deterministic seed variance and finite for VQC.
    vqc_row = summary_df[summary_df["config_id"] == "vqc_std_amp_he"].iloc[0]
    assert np.isfinite(vqc_row["roc_auc_std_seeds"])
    assert np.isfinite(vqc_row["seed_variance_share"])
    assert vqc_row["encoding_entanglement_topology"] == "generic_state_prep"
    assert vqc_row["ansatz_entanglement_topology"] == "linear"

    for det_id in ("fqk_zz_iqp", "pqk_zz_iqp", "classical_logreg"):
        det_row = summary_df[summary_df["config_id"] == det_id].iloc[0]
        assert np.isnan(det_row["roc_auc_std_seeds"])
        assert np.isnan(det_row["seed_variance_share"])

    # Verify explicit failure logging (status='failed' + non-empty error_message)
    # and that partial/failed runs block summary targets (is_complete=False, roc_auc_mean=NaN).
    bad_ref = DatasetBundleRef(
        **{**ref.__dict__, "npz_path": str(tmp_path / "nonexistent.npz")}
    )
    bad_job = ClassicalJob(
        experiment_id="test_run",
        dataset_ref=bad_ref,
        config_dict=ccat.models[0].model_dump(),
        fold_id=4,
        master_seed=cfg.master_seed,
        config_hash="bad_hash_test",
    )
    bad_stats = orch.run_jobs(classical_jobs=[bad_job])
    assert bad_stats == {"executed": 1, "ok": 0, "failed": 1, "skipped": 0}
    bad_ckpt_path = run_dir / "checkpoints" / checkpoint_filename(
        "test_run", bad_ref.dataset_id, "full", ccat.models[0].config_id, 4, 0
    )
    bad_ckpt = read_json(bad_ckpt_path)
    assert bad_ckpt["status"] == "failed"
    assert isinstance(bad_ckpt["error_message"], str) and len(bad_ckpt["error_message"]) > 0

    all_specs = expected_checkpoint_specs(
        kernel_jobs, vqc_jobs, [*classical_jobs, bad_job]
    )
    fold_df_after, _, summary_after = orch.consolidate(
        quantum_configs={**qmap, "vqc_std_amp_he": amp_vqc_fast},
        expected_specs=all_specs,
    )
    failed_rows = fold_df_after[fold_df_after["status"] == "failed"]
    assert len(failed_rows) == 1
    bad_summary = summary_after[
        summary_after["config_id"] == ccat.models[0].config_id
    ].iloc[0]
    assert bool(bad_summary["is_complete"]) is False
    assert int(bad_summary["n_runs_expected"]) == 3
    assert int(bad_summary["n_runs_ok"]) == 2
    assert int(bad_summary["n_runs_failed"]) == 1
    assert np.isnan(bad_summary["roc_auc_mean"])


def _make_dummy_ckpt(
    *,
    experiment_id: str,
    dataset_id: str,
    config_id: str,
    fold_id: int,
    init_seed: int,
    status: str = "ok",
    roc_auc_test: float = 0.85,
) -> dict:
    return {
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "subsample_variant_id": "full",
        "dataset_source": "synthetic",
        "family_id": "F01",
        "profile_id": "P1_base_d4",
        "n_features_target": 4,
        "n_features_raw": 4,
        "external_origin_type": "synthetic",
        "config_id": config_id,
        "fold_id": fold_id,
        "init_seed": init_seed,
        "status": status,
        "error_message": "boom" if status == "failed" else None,
        "roc_auc_test": roc_auc_test if status == "ok" else float("nan"),
        "roc_auc_train": 0.90 if status == "ok" else float("nan"),
        "balanced_acc_test": 0.80 if status == "ok" else float("nan"),
        "f1_macro_test": 0.80 if status == "ok" else float("nan"),
        "best_inner_params_json": "{}",
        "fit_time_sec": 0.5 if status == "ok" else float("nan"),
        "eval_time_sec": 0.05 if status == "ok" else float("nan"),
        "peak_rss_mb": 200.0,
        "diagnostics_json": "{}",
        "pipeline_version": "1.0.1",
        "config_hash": "h",
        "predictions": None,
    }


def test_partial_vqc_seed_failure_blocks_summary_target(tmp_path: Path) -> None:
    """Negative test (P1-2): 1 failed VQC seed invalidates the entire summary target."""
    run_dir = tmp_path / "partial_vqc"
    orch = BenchmarkOrchestrator(run_dir, kernel_workers=1, vqc_workers=1, classical_workers=1)
    ckpt_dir = run_dir / "checkpoints"

    specs = []
    for seed, status in ((0, "ok"), (1, "failed")):
        fname = checkpoint_filename("exp_a", "ds1", "full", "vqc_std_amp_he", 0, seed)
        ckpt = _make_dummy_ckpt(
            experiment_id="exp_a",
            dataset_id="ds1",
            config_id="vqc_std_amp_he",
            fold_id=0,
            init_seed=seed,
            status=status,
        )
        atomic_write_json(ckpt, ckpt_dir / fname)
        specs.append(
            {
                "experiment_id": "exp_a",
                "dataset_id": "ds1",
                "subsample_variant_id": "full",
                "config_id": "vqc_std_amp_he",
                "fold_id": 0,
                "init_seed": seed,
                "filename": fname,
                "job_key": f"exp_a|ds1|full|vqc_std_amp_he|f0|s{seed}",
                "config_hash": "h",
            }
        )

    _, _, summary_df = orch.consolidate(expected_specs=specs)
    row = summary_df.iloc[0]
    assert bool(row["is_complete"]) is False
    assert int(row["n_runs_expected"]) == 2
    assert int(row["n_runs_ok"]) == 1
    assert int(row["n_runs_failed"]) == 1
    for col in (
        "roc_auc_mean",
        "roc_auc_std_folds",
        "roc_auc_std_seeds",
        "roc_auc_std_total",
        "seed_variance_share",
        "balanced_acc_mean",
        "f1_macro_mean",
    ):
        assert np.isnan(row[col])


def test_consolidate_ignores_stale_foreign_checkpoints(tmp_path: Path) -> None:
    """Negative test (P1-4): consolidate ignores foreign experiment/config JSONs."""
    run_dir = tmp_path / "shared_dir"
    orch = BenchmarkOrchestrator(run_dir, kernel_workers=1, vqc_workers=1, classical_workers=1)
    ckpt_dir = run_dir / "checkpoints"

    cur_fname = checkpoint_filename("exp_new", "ds1", "full", "classical_logreg", 0, 0)
    atomic_write_json(
        _make_dummy_ckpt(
            experiment_id="exp_new",
            dataset_id="ds1",
            config_id="classical_logreg",
            fold_id=0,
            init_seed=0,
            roc_auc_test=0.91,
        ),
        ckpt_dir / cur_fname,
    )
    # Foreign checkpoint from an older experiment_id + unscheduled config_id.
    stale_fname = checkpoint_filename("exp_old", "ds1", "full", "classical_rf", 0, 0)
    atomic_write_json(
        _make_dummy_ckpt(
            experiment_id="exp_old",
            dataset_id="ds1",
            config_id="classical_rf",
            fold_id=0,
            init_seed=0,
            roc_auc_test=0.42,
        ),
        ckpt_dir / stale_fname,
    )
    # Legacy unprefixed JSON file sitting in checkpoints/.
    atomic_write_json(
        _make_dummy_ckpt(
            experiment_id="legacy",
            dataset_id="ds1",
            config_id="classical_rbf_svm",
            fold_id=0,
            init_seed=0,
            roc_auc_test=0.33,
        ),
        ckpt_dir / "ds1__full__classical_rbf_svm__f0__s0.json",
    )

    specs = [
        {
            "experiment_id": "exp_new",
            "dataset_id": "ds1",
            "subsample_variant_id": "full",
            "config_id": "classical_logreg",
            "fold_id": 0,
            "init_seed": 0,
            "filename": cur_fname,
            "job_key": "exp_new|ds1|full|classical_logreg|f0|s0",
            "config_hash": "h",
        }
    ]
    fold_df, _, summary_df = orch.consolidate(expected_specs=specs)
    assert len(fold_df) == 1
    assert fold_df.iloc[0]["experiment_id"] == "exp_new"
    assert fold_df.iloc[0]["config_id"] == "classical_logreg"
    assert len(summary_df) == 1
    assert bool(summary_df.iloc[0]["is_complete"]) is True


def test_config_hash_invalidates_on_dirty_worktree_diff_and_master_seed() -> None:
    """Negative test (P1-5 + P2-1): dirty worktree content and master_seed affect config_hash."""
    env_a = {
        "pipeline_version": "1.0.1",
        "git_commit_sha": "abc123",
        "git_is_dirty": True,
        "git_worktree_sha256": "diff_hash_version_1",
        "uv_lock_sha256": "lock1",
    }
    env_b = {**env_a, "git_worktree_sha256": "diff_hash_version_2"}

    h_a = compute_execution_config_hash(
        env_manifest=env_a,
        dataset_sha256="ds_sha",
        subsample_variant_id="full",
        split_id="s0",
        config_spec={"k": 1},
        master_seed=111,
        init_seed=0,
    )
    h_b = compute_execution_config_hash(
        env_manifest=env_b,
        dataset_sha256="ds_sha",
        subsample_variant_id="full",
        split_id="s0",
        config_spec={"k": 1},
        master_seed=111,
        init_seed=0,
    )
    h_seed = compute_execution_config_hash(
        env_manifest=env_a,
        dataset_sha256="ds_sha",
        subsample_variant_id="full",
        split_id="s0",
        config_spec={"k": 1},
        master_seed=222,
        init_seed=0,
    )
    assert h_a != h_b
    assert h_a != h_seed


def test_dataset_and_splits_sha256_tampering_rejected(tmp_path: Path) -> None:
    """Negative test (P1-6): tampered .npz or splits_manifest SHA-256 fails explicitly."""
    cfg = load_synthetic_config(ROOT / "configs" / "datasets" / "synthetic_v1.yaml")
    ccat = load_classical_catalog(ROOT / "configs" / "models" / "classical_v1.yaml")
    ds = generate_synthetic_dataset(
        cfg.families[0],
        cfg.profiles[0],
        n_samples=cfg.n_samples,
        seed_root=cfg.master_seed,
    )
    valid_sha = ds.metadata["dataset_sha256"]

    # Case 1: Tampered .npz (1 float altered) against expected manifest SHA-256.
    bad_npz = tmp_path / "tampered.npz"
    x_bad = ds.X.copy()
    x_bad[0, 0] += 1e-3
    np.savez_compressed(bad_npz, X=x_bad, y=ds.y, y_clean=ds.y_clean)

    splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256=valid_sha,
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    splits_path = tmp_path / "splits_ok.json"
    splits_key = f"{ds.dataset_id}__full"
    save_splits_manifest({splits_key: splits}, splits_path)

    run_dir = tmp_path / "tamper_run"
    orch = BenchmarkOrchestrator(run_dir, kernel_workers=1, vqc_workers=1, classical_workers=1)
    ref_npz_bad = DatasetBundleRef(
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_source="synthetic",
        family_id=ds.family_id,
        profile_id=ds.profile_id,
        n_features_target=4,
        n_features_raw=4,
        external_origin_type="synthetic",
        dataset_sha256=valid_sha,
        npz_path=str(bad_npz),
        splits_path=str(splits_path),
        splits_key=splits_key,
    )
    job1 = ClassicalJob(
        experiment_id="tamper_exp",
        dataset_ref=ref_npz_bad,
        config_dict=ccat.models[0].model_dump(),
        fold_id=0,
        master_seed=cfg.master_seed,
        config_hash="h1",
    )
    st1 = orch.run_jobs(classical_jobs=[job1])
    assert st1["failed"] == 1
    ckpt1 = read_json(
        run_dir
        / "checkpoints"
        / checkpoint_filename("tamper_exp", ds.dataset_id, "full", ccat.models[0].config_id, 0, 0)
    )
    assert "Dataset SHA-256 mismatch" in ckpt1["error_message"]

    # Case 2: Valid .npz, mismatched splits_manifest SHA-256.
    good_npz = tmp_path / "good.npz"
    np.savez_compressed(good_npz, X=ds.X, y=ds.y, y_clean=ds.y_clean)
    bad_splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="full",
        dataset_sha256="0" * 64,
        master_seed=cfg.master_seed,
        n_outer_folds=cfg.n_outer_folds,
        n_inner_folds=cfg.n_inner_folds,
    )
    bad_splits_path = tmp_path / "splits_bad.json"
    save_splits_manifest({splits_key: bad_splits}, bad_splits_path)

    ref_split_bad = DatasetBundleRef(
        **{
            **ref_npz_bad.__dict__,
            "npz_path": str(good_npz),
            "splits_path": str(bad_splits_path),
        }
    )
    job2 = ClassicalJob(
        experiment_id="tamper_exp_split",
        dataset_ref=ref_split_bad,
        config_dict=ccat.models[0].model_dump(),
        fold_id=0,
        master_seed=cfg.master_seed,
        config_hash="h2",
    )
    st2 = orch.run_jobs(classical_jobs=[job2])
    assert st2["failed"] == 1
    ckpt2 = read_json(
        run_dir
        / "checkpoints"
        / checkpoint_filename(
            "tamper_exp_split", ds.dataset_id, "full", ccat.models[0].config_id, 0, 0
        )
    )
    assert "Splits manifest SHA-256 mismatch" in ckpt2["error_message"]
