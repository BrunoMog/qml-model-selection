"""Command-line interface for QML Model Selection Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from qml_model_selection.benchmark.splits import (
    DatasetSplits,
    build_nested_splits,
    load_splits_manifest,
    save_splits_manifest,
)
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import (
    load_classical_catalog,
    load_experiment_config,
    load_quantum_catalog,
    load_synthetic_config,
)
from qml_model_selection.features import (
    build_extractors,
    compute_feature_audit,
    extract_meta_features_on_folds,
)
from qml_model_selection.runner.audit import audit_benchmark_run
from qml_model_selection.runner.calibration import run_isolated_calibration
from qml_model_selection.runner.jobs import (
    ClassicalJob,
    DatasetBundleRef,
    KernelPairJob,
    VQCJob,
    expected_checkpoint_specs,
)
from qml_model_selection.runner.manifest import (
    collect_environment_manifest,
    compute_execution_config_hash,
)
from qml_model_selection.runner.orchestrator import BenchmarkOrchestrator
from qml_model_selection.storage.io import atomic_write_json, atomic_write_parquet, read_json
from qml_model_selection.version import PIPELINE_VERSION, SPEC_VERSION

app = typer.Typer(
    name="qml-msl",
    help="QML Model Selection Lab — benchmarking and meta-learning CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def info() -> None:
    """Display package and specification version information."""
    table = Table(title="QML Model Selection Lab")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("PIPELINE_VERSION", PIPELINE_VERSION)
    table.add_row("SPEC_VERSION", SPEC_VERSION)
    console.print(table)


@app.command("prepare-synthetic")
def prepare_synthetic(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            help="Path to the synthetic benchmark YAML configuration.",
        ),
    ] = Path("configs/datasets/synthetic_v1.yaml"),
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory where generated .npz datasets and manifests will be saved.",
        ),
    ] = Path("artifacts/datasets_cache/synthetic_v1"),
) -> None:
    """Generate all synthetic benchmark datasets plus synthetic and splits manifests."""
    cfg = load_synthetic_config(config)
    data_dir = output_dir / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: dict[str, dict[str, object]] = {}
    splits_map: dict[str, DatasetSplits] = {}

    for fam in cfg.families:
        for prof in cfg.profiles:
            ds = generate_synthetic_dataset(
                fam,
                prof,
                n_samples=cfg.n_samples,
                seed_root=cfg.master_seed,
            )
            npz_path = data_dir / f"{ds.dataset_id}.npz"
            tmp_path = data_dir / f".{ds.dataset_id}.npz.tmp"
            with tmp_path.open("wb") as fh:
                np.savez_compressed(fh, X=ds.X, y=ds.y, y_clean=ds.y_clean)
            tmp_path.replace(npz_path)

            entry = dict(ds.metadata)
            entry["subsample_variant_id"] = "full"
            entry["path"] = str(npz_path.relative_to(output_dir))
            manifest_entries[ds.dataset_id] = entry

            ds_splits = build_nested_splits(
                ds.y,
                dataset_id=ds.dataset_id,
                subsample_variant_id="full",
                dataset_sha256=ds.metadata["dataset_sha256"],
                master_seed=cfg.master_seed,
                n_outer_folds=cfg.n_outer_folds,
                n_inner_folds=cfg.n_inner_folds,
            )
            splits_map[f"{ds.dataset_id}__full"] = ds_splits

    synthetic_manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "spec_version": cfg.spec_version,
        "master_seed": cfg.master_seed,
        "calibration_seed": cfg.calibration_seed,
        "n_samples": cfg.n_samples,
        "n_families": len(cfg.families),
        "n_profiles": len(cfg.profiles),
        "n_datasets": len(manifest_entries),
        "datasets": manifest_entries,
    }
    manifest_path = atomic_write_json(synthetic_manifest, output_dir / "synthetic_manifest.json")
    splits_path = save_splits_manifest(splits_map, output_dir / "splits_manifest.json")

    console.print(
        f"[green]Prepared {len(manifest_entries)} synthetic datasets[/green] "
        f"in [bold]{output_dir}[/bold]\n"
        f"  - manifest: {manifest_path}\n"
        f"  - splits:   {splits_path}"
    )


@app.command("extract-features")
def extract_features(
    datasets_dir: Annotated[
        Path,
        typer.Option(
            "--datasets-dir",
            help="Directory containing synthetic_manifest.json, splits_manifest.json, and .npz.",
        ),
    ] = Path("artifacts/datasets_cache/synthetic_v1"),
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory where extracted Parquet tables and audit JSON will be written.",
        ),
    ] = Path("artifacts/runs/smoke_features"),
    feature_sets: Annotated[
        str,
        typer.Option(
            "--feature-sets",
            help="Comma-separated list of feature sets to extract.",
        ),
    ] = "set_a,set_b,set_c,set_d",
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help="Optional maximum number of datasets to process (useful for smoke runs).",
        ),
    ] = None,
) -> None:
    """Extract meta-features (pre-PCA) strictly on outer training folds."""
    manifest = read_json(datasets_dir / "synthetic_manifest.json")
    splits_map = load_splits_manifest(datasets_dir / "splits_manifest.json")
    master_seed = int(manifest["master_seed"])

    set_names = [s.strip() for s in feature_sets.split(",") if s.strip()]
    extractors = build_extractors(set_names)

    items = sorted(manifest["datasets"].items())
    if limit is not None:
        if limit <= 0:
            raise typer.BadParameter("--limit must be a positive integer.")
        items = items[:limit]

    per_fold_frames: list[pd.DataFrame] = []
    agg_frames: list[pd.DataFrame] = []

    for ds_id, entry in items:
        variant_id = str(entry["subsample_variant_id"])
        splits_key = f"{ds_id}__{variant_id}"
        ds_splits = splits_map[splits_key]
        npz_path = datasets_dir / str(entry["path"])
        with np.load(npz_path) as data:
            X = data["X"]
            y = data["y"]

        pf_df, agg_df = extract_meta_features_on_folds(
            X,
            y,
            ds_splits,
            extractors,
            d_model=int(entry["d_total"]),
            master_seed=master_seed,
        )
        per_fold_frames.append(pf_df)
        agg_frames.append(agg_df)

    full_pf = pd.concat(per_fold_frames, ignore_index=True) if per_fold_frames else pd.DataFrame()
    full_agg = pd.concat(agg_frames, ignore_index=True) if agg_frames else pd.DataFrame()
    audit = compute_feature_audit(full_pf)

    pf_path = atomic_write_parquet(full_pf, output_dir / "meta_features_per_fold.parquet")
    agg_path = atomic_write_parquet(full_agg, output_dir / "meta_features_agg.parquet")
    audit_path = atomic_write_json(audit, output_dir / "meta_features_audit.json")

    console.print(
        f"[green]Extracted {set_names} for {len(items)} datasets[/green]\n"
        f"  - per-fold: {pf_path} ({len(full_pf)} rows)\n"
        f"  - agg:      {agg_path} ({len(full_agg)} rows)\n"
        f"  - audit:    {audit_path}"
    )


@app.command("calibrate-synthetic")
def calibrate_synthetic(
    config: Annotated[
        Path,
        typer.Option("--config", help="Path to synthetic benchmark YAML config."),
    ] = Path("configs/datasets/synthetic_v1.yaml"),
    classical_catalog: Annotated[
        Path,
        typer.Option("--classical-catalog", help="Path to classical baselines YAML catalog."),
    ] = Path("configs/models/classical_v1.yaml"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Output directory for calibration_report.json."),
    ] = Path("artifacts/calibration"),
    workers: Annotated[
        int,
        typer.Option("--workers", help="Parallel worker processes for calibration."),
    ] = 8,
) -> None:
    """Calibrate synthetic noise levels strictly on calibration_seed != master_seed."""
    syn_cfg = load_synthetic_config(config)
    c_cat = load_classical_catalog(classical_catalog)
    report = run_isolated_calibration(syn_cfg, c_cat, workers=workers)
    out_path = atomic_write_json(report, output_dir / "calibration_report.json")

    table = Table(
        title=f"Isolated Calibration (calibration_seed={syn_cfg.calibration_seed})"
    )
    table.add_column("Family", style="cyan")
    table.add_column("P1 (d=4)", justify="right")
    table.add_column("P3 (high noise)", justify="right")
    table.add_column("P7 (hard d=8)", justify="right")
    table.add_column("dP3", justify="right")
    table.add_column("dP7", justify="right")
    table.add_column("Status")

    for fam in report["families"]:
        st_color = "green" if fam["status"] == "PASS" else "red"
        table.add_row(
            f"{fam['family_id']} {fam['family_name']}",
            f"{fam['best_p1']:.4f}",
            f"{fam['best_p3']:.4f}",
            f"{fam['best_p7']:.4f}",
            f"{fam['delta_p3']:+.4f}",
            f"{fam['delta_p7']:+.4f}",
            f"[{st_color}]{fam['status']}[/{st_color}]",
        )
    console.print(table)
    console.print(
        f"Summary: {report['n_pass']}/{report['n_families']} PASS | "
        f"report saved to {out_path}"
    )


@app.command("run-benchmark")
def run_benchmark(
    config: Annotated[
        Path,
        typer.Option("--config", help="Path to experiment YAML configuration."),
    ] = Path("configs/experiments/pilot_v1.yaml"),
    kernel_workers: Annotated[
        int,
        typer.Option("--kernel-workers", help="Parallel worker processes for KernelPairJobs."),
    ] = 8,
    vqc_workers: Annotated[
        int,
        typer.Option("--vqc-workers", help="Parallel worker processes for VQCJobs."),
    ] = 4,
    classical_workers: Annotated[
        int,
        typer.Option("--classical-workers", help="Parallel worker processes for ClassicalJobs."),
    ] = 4,
    allow_dirty: Annotated[
        bool,
        typer.Option(
            "--allow-dirty",
            help="Allow running with uncommitted Git changes (fingerprinted via SHA-256).",
        ),
    ] = False,
) -> None:
    """Execute a benchmark experiment with atomic checkpoints and consolidation."""
    exp_cfg = load_experiment_config(config)
    if exp_cfg.dataset_source != "synthetic":
        raise typer.BadParameter(
            f"dataset_source='{exp_cfg.dataset_source}' is not yet supported by run-benchmark "
            "(external real dataset runner is scheduled for Stage 5)."
        )

    datasets_dir = Path(exp_cfg.datasets_dir)
    manifest_file = datasets_dir / "synthetic_manifest.json"
    splits_file = datasets_dir / "splits_manifest.json"
    if not manifest_file.exists() or not splits_file.exists():
        raise typer.BadParameter(
            f"Prepared dataset manifests not found in '{datasets_dir}'. "
            f"Run 'qml-msl prepare-synthetic' first."
        )

    env_manifest = collect_environment_manifest(Path.cwd())
    if env_manifest["git_is_dirty"] and not allow_dirty:
        raise typer.BadParameter(
            "Git working tree is dirty. Commit changes for scientific runs or pass --allow-dirty."
        )

    ds_manifest = read_json(manifest_file)
    splits_map = load_splits_manifest(splits_file)
    q_cat = load_quantum_catalog(exp_cfg.quantum_catalog_path)
    c_cat = load_classical_catalog(exp_cfg.classical_catalog_path)
    master_seed = int(ds_manifest["master_seed"])

    known_q_ids = {m.config_id for m in q_cat.models}
    q_models = q_cat.models
    if exp_cfg.quantum_config_ids is not None:
        unknown_q = sorted(set(exp_cfg.quantum_config_ids) - known_q_ids)
        if unknown_q:
            raise typer.BadParameter(f"Unknown quantum_config_ids: {unknown_q}.")
        wanted_q = set(exp_cfg.quantum_config_ids)
        q_models = [m for m in q_models if m.config_id in wanted_q]

    known_c_ids = {m.config_id for m in c_cat.models}
    c_models = c_cat.models
    if exp_cfg.classical_config_ids is not None:
        unknown_c = sorted(set(exp_cfg.classical_config_ids) - known_c_ids)
        if unknown_c:
            raise typer.BadParameter(f"Unknown classical_config_ids: {unknown_c}.")
        wanted_c = set(exp_cfg.classical_config_ids)
        c_models = [m for m in c_models if m.config_id in wanted_c]

    if not q_models and not c_models:
        raise typer.BadParameter("Experiment selects zero quantum and zero classical models.")

    q_map = {m.config_id: m for m in q_models}
    vqc_models = [m for m in q_models if m.paradigm in {"vqc_std", "vqc_reup"}]
    if vqc_models and not exp_cfg.vqc_init_seeds:
        raise typer.BadParameter("vqc_init_seeds must be non-empty when VQC models are selected.")

    # Pair FQK & PQK models by encoding_family for shared statevector execution.
    kernel_pairs_by_enc: dict[str, dict[str, Any]] = {}
    for m in q_models:
        if m.paradigm in {"fqk", "pqk"}:
            bucket = kernel_pairs_by_enc.setdefault(m.encoding_family, {})
            bucket[m.paradigm] = m

    known_family_ids = {str(e["family_id"]) for e in ds_manifest["datasets"].values()}
    known_profile_ids = {str(e["profile_id"]) for e in ds_manifest["datasets"].values()}
    if exp_cfg.family_ids is not None:
        unknown_f = sorted(set(exp_cfg.family_ids) - known_family_ids)
        if unknown_f:
            raise typer.BadParameter(f"Unknown family_ids: {unknown_f}.")
    if exp_cfg.profile_ids is not None:
        unknown_p = sorted(set(exp_cfg.profile_ids) - known_profile_ids)
        if unknown_p:
            raise typer.BadParameter(f"Unknown profile_ids: {unknown_p}.")

    selected_entries = []
    for ds_id, entry in sorted(ds_manifest["datasets"].items()):
        if exp_cfg.family_ids is not None and entry["family_id"] not in exp_cfg.family_ids:
            continue
        if exp_cfg.profile_ids is not None and entry["profile_id"] not in exp_cfg.profile_ids:
            continue
        selected_entries.append((ds_id, entry))

    if not selected_entries:
        raise typer.BadParameter("Experiment selects zero datasets.")

    run_dir = Path(exp_cfg.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    kernel_jobs: list[KernelPairJob] = []
    vqc_jobs: list[VQCJob] = []
    classical_jobs: list[ClassicalJob] = []

    for ds_id, entry in selected_entries:
        variant_id = str(entry["subsample_variant_id"])
        splits_key = f"{ds_id}__{variant_id}"
        ds_splits = splits_map[splits_key]
        ref = DatasetBundleRef(
            dataset_id=ds_id,
            subsample_variant_id=variant_id,
            dataset_source=str(entry["dataset_source"]),
            family_id=str(entry["family_id"]),
            profile_id=str(entry["profile_id"]),
            n_features_target=int(entry["d_total"]),
            n_features_raw=int(entry["d_total"]),
            external_origin_type=str(entry["dataset_source"]),
            dataset_sha256=str(entry["dataset_sha256"]),
            npz_path=str(datasets_dir / str(entry["path"])),
            splits_path=str(splits_file),
            splits_key=splits_key,
        )

        for fold in ds_splits.outer_folds:
            sid = ds_splits.split_id(fold.fold_id)

            for enc_family, pair in sorted(kernel_pairs_by_enc.items()):
                fqk_m = pair.get("fqk")
                pqk_m = pair.get("pqk")
                fqk_spec = fqk_m.model_dump() if fqk_m is not None else {}
                pqk_spec = pqk_m.model_dump() if pqk_m is not None else {}
                fqk_hash = (
                    compute_execution_config_hash(
                        env_manifest=env_manifest,
                        dataset_sha256=ref.dataset_sha256,
                        subsample_variant_id=variant_id,
                        split_id=sid,
                        config_spec=fqk_spec,
                        master_seed=master_seed,
                        init_seed=0,
                    )
                    if fqk_m is not None
                    else ""
                )
                pqk_hash = (
                    compute_execution_config_hash(
                        env_manifest=env_manifest,
                        dataset_sha256=ref.dataset_sha256,
                        subsample_variant_id=variant_id,
                        split_id=sid,
                        config_spec=pqk_spec,
                        master_seed=master_seed,
                        init_seed=0,
                    )
                    if pqk_m is not None
                    else ""
                )
                kernel_jobs.append(
                    KernelPairJob(
                        experiment_id=exp_cfg.experiment_id,
                        dataset_ref=ref,
                        encoding_family=enc_family,
                        fold_id=fold.fold_id,
                        fqk_config_id=fqk_m.config_id if fqk_m is not None else "",
                        pqk_config_id=pqk_m.config_id if pqk_m is not None else "",
                        fqk_spec=fqk_spec,
                        pqk_spec=pqk_spec,
                        fqk_config_hash=fqk_hash,
                        pqk_config_hash=pqk_hash,
                        run_fqk=fqk_m is not None,
                        run_pqk=pqk_m is not None,
                    )
                )

            for v_cfg in vqc_models:
                v_dict = v_cfg.model_dump()
                for init_seed in exp_cfg.vqc_init_seeds:
                    vqc_jobs.append(
                        VQCJob(
                            experiment_id=exp_cfg.experiment_id,
                            dataset_ref=ref,
                            config_dict=v_dict,
                            fold_id=fold.fold_id,
                            init_seed=int(init_seed),
                            master_seed=master_seed,
                            config_hash=compute_execution_config_hash(
                                env_manifest=env_manifest,
                                dataset_sha256=ref.dataset_sha256,
                                subsample_variant_id=variant_id,
                                split_id=sid,
                                config_spec=v_dict,
                                master_seed=master_seed,
                                init_seed=int(init_seed),
                            ),
                        )
                    )

            for c_cfg in c_models:
                c_dict = c_cfg.model_dump()
                classical_jobs.append(
                    ClassicalJob(
                        experiment_id=exp_cfg.experiment_id,
                        dataset_ref=ref,
                        config_dict=c_dict,
                        fold_id=fold.fold_id,
                        master_seed=master_seed,
                        config_hash=compute_execution_config_hash(
                            env_manifest=env_manifest,
                            dataset_sha256=ref.dataset_sha256,
                            subsample_variant_id=variant_id,
                            split_id=sid,
                            config_spec=c_dict,
                            master_seed=master_seed,
                            init_seed=0,
                        ),
                    )
                )

    expected_specs = expected_checkpoint_specs(kernel_jobs, vqc_jobs, classical_jobs)
    run_manifest = {
        "experiment_id": exp_cfg.experiment_id,
        "experiment_config": exp_cfg.model_dump(),
        "environment": env_manifest,
        "n_datasets": len(selected_entries),
        "n_quantum_models": len(q_models),
        "n_classical_models": len(c_models),
        "vqc_init_seeds": exp_cfg.vqc_init_seeds,
        "expected_runs": len(expected_specs),
        "expected_job_keys": [str(s["job_key"]) for s in expected_specs],
    }
    atomic_write_json(run_manifest, run_dir / "manifest.json")

    orch = BenchmarkOrchestrator(
        run_dir,
        kernel_workers=kernel_workers,
        vqc_workers=vqc_workers,
        classical_workers=classical_workers,
    )
    stats = orch.run_jobs(
        kernel_pair_jobs=kernel_jobs,
        vqc_jobs=vqc_jobs,
        classical_jobs=classical_jobs,
    )
    fold_df, pred_df, summary_df = orch.consolidate(
        quantum_configs=q_map, expected_specs=expected_specs
    )

    console.print(
        f"[green]Benchmark '{exp_cfg.experiment_id}' completed[/green] "
        f"(ok={stats['ok']}, failed={stats['failed']}, skipped={stats['skipped']})\n"
        f"  - fold_results:    {len(fold_df)} rows\n"
        f"  - predictions:     {len(pred_df)} rows\n"
        f"  - summary_results: {len(summary_df)} rows\n"
        f"  - output_dir:      {run_dir}"
    )


@app.command("audit-run")
def audit_run(
    run_dir: Annotated[
        Path,
        typer.Option("--run-dir", help="Path to a consolidated benchmark run directory."),
    ],
    expected_runs: Annotated[
        int | None,
        typer.Option("--expected-runs", help="Optional exact expected row count in fold_results."),
    ] = None,
) -> None:
    """Audit run integrity, ROC-AUC reproducibility, profiling, and Phase 1 projection."""
    report = audit_benchmark_run(run_dir, expected_runs=expected_runs)
    out_path = atomic_write_json(report, run_dir / "audit_report.json")
    integ = report["integrity"]
    proj = report["phase1_projection"]

    table = Table(title=f"Audit Profiling — {report['experiment_id']}")
    table.add_column("Config", style="cyan")
    table.add_column("d", justify="right")
    table.add_column("n", justify="right")
    table.add_column("AUC", justify="right")
    table.add_column("fit(s)", justify="right")
    table.add_column("RSS(MB)", justify="right")
    table.add_column("T*", justify="right")
    table.add_column("||grad||", justify="right")
    table.add_column("K_var", justify="right")

    for r in report["profiling"]:
        table.add_row(
            r["config_id"],
            str(r["n_features_target"]),
            str(r["n_runs"]),
            f"{r['roc_auc_mean']:.4f}",
            f"{r['fit_time_mean_sec']:.3f}",
            f"{r['peak_rss_max_mb']:.1f}",
            "-" if r["vqc_best_epoch_mean"] is None else f"{r['vqc_best_epoch_mean']:.1f}",
            (
                "-"
                if r["vqc_init_grad_norm_mean"] is None
                else f"{r['vqc_init_grad_norm_mean']:.4f}"
            ),
            (
                "-"
                if r["kernel_offdiag_var_mean"] is None
                else f"{r['kernel_offdiag_var_mean']:.5f}"
            ),
        )
    console.print(table)
    st = "[green]PASS[/green]" if integ["all_checks_pass"] else "[red]FAIL[/red]"
    console.print(
        f"Integrity: {st} | ok={integ['n_ok']}/{integ['n_total_runs']} | "
        f"failed={integ['n_failed']} | missing={integ['n_missing_keys']} | "
        f"unexpected={integ['n_unexpected_keys']} | dup={integ['n_duplicate_keys']} | "
        f"max_auc_err={integ['max_roc_auc_recompute_err']}\n"
        f"Phase 1 Projection (mean): peak_rss={proj['peak_rss_max_mb']:.1f} MB | "
        f"safe_workers(75% RAM)={proj['safe_max_workers_75pct_ram']} | "
        f"CPU={proj['total_cpu_hours']:.2f} h | "
        f"8w={proj['est_wall_hours_8_workers']:.2f} h | "
        f"16w={proj['est_wall_hours_16_workers']:.2f} h\n"
        f"Phase 1 Projection (conservative max): CPU={proj['conservative_max_cpu_hours']:.2f} h | "
        f"8w={proj['conservative_est_wall_hours_8_workers']:.2f} h | "
        f"16w={proj['conservative_est_wall_hours_16_workers']:.2f} h\n"
        f"Saved: {out_path}"
    )


if __name__ == "__main__":
    app()
