"""Command-line interface for QML Model Selection Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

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
from qml_model_selection.config import load_synthetic_config
from qml_model_selection.features import (
    build_extractors,
    compute_feature_audit,
    extract_meta_features_on_folds,
)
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


if __name__ == "__main__":
    app()
