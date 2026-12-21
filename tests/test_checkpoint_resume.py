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
)
from qml_model_selection.runner.manifest import (
    collect_environment_manifest,
    compute_execution_config_hash,
)
from qml_model_selection.runner.orchestrator import BenchmarkOrchestrator
from qml_model_selection.storage.io import read_json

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
                    init_seed=0,
                ),
                pqk_config_hash=compute_execution_config_hash(
                    env_manifest=env,
                    dataset_sha256=ref.dataset_sha256,
                    subsample_variant_id="full",
                    split_id=sid,
                    config_spec=pqk_cfg,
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

    # Verify distinct filenames include subsample_variant_id and init_seed.
    ckpts = sorted(p.name for p in (run_dir / "checkpoints").glob("*.json"))
    assert len(ckpts) == 14
    assert any("__full__vqc_std_amp_he__f0__s0.json" in name for name in ckpts)
    assert any("__full__vqc_std_amp_he__f0__s1.json" in name for name in ckpts)

    # Re-run skips 100% of completed checkpoints.
    stats2 = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs, vqc_jobs=vqc_jobs, classical_jobs=classical_jobs
    )
    assert stats2 == {"executed": 0, "ok": 0, "failed": 0, "skipped": 14}

    # Delete exactly 1 VQC seed checkpoint and resume -> executes only that 1 job.
    del_path = run_dir / "checkpoints" / checkpoint_filename(
        ref.dataset_id, "full", "vqc_std_amp_he", 1, 1
    )
    del_path.unlink()
    stats3 = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs, vqc_jobs=vqc_jobs, classical_jobs=classical_jobs
    )
    assert stats3 == {"executed": 1, "ok": 1, "failed": 0, "skipped": 13}

    fold_df, pred_df, summary_df = orch.consolidate(
        quantum_configs={**qmap, "vqc_std_amp_he": amp_vqc_fast}
    )
    assert len(fold_df) == 14
    assert (fold_df["status"] == "ok").all()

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

    # Verify explicit failure logging (status='failed' + non-empty error_message).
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
        bad_ref.dataset_id, "full", ccat.models[0].config_id, 4, 0
    )
    bad_ckpt = read_json(bad_ckpt_path)
    assert bad_ckpt["status"] == "failed"
    assert isinstance(bad_ckpt["error_message"], str) and len(bad_ckpt["error_message"]) > 0

    fold_df_after, _, _ = orch.consolidate(
        quantum_configs={**qmap, "vqc_std_amp_he": amp_vqc_fast}
    )
    failed_rows = fold_df_after[fold_df_after["status"] == "failed"]
    assert len(failed_rows) == 1
