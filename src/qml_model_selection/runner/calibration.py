"""Isolated synthetic noise calibration using calibration_seed != master_seed."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from qml_model_selection.benchmark.splits import build_nested_splits
from qml_model_selection.benchmark.synthetic import generate_synthetic_dataset
from qml_model_selection.config import (
    ClassicalCatalogConfig,
    ClassicalModelConfig,
    SyntheticBenchmarkConfig,
    SyntheticFamilyConfig,
    SyntheticProfileConfig,
)
from qml_model_selection.models.classical import evaluate_classical_fold
from qml_model_selection.runner.orchestrator import _worker_init

CALIBRATION_PROFILES = ("P1_base_d4", "P3_feat_noise_d4", "P7_hard_d8")


def _eval_calibration_dataset(
    args: tuple[
        dict[str, Any],
        dict[str, Any],
        int,
        int,
        int,
        int,
        list[dict[str, Any]],
    ],
) -> dict[str, Any]:
    fam_dict, prof_dict, n_samples, cal_seed, n_outer, n_inner, classical_dicts = args
    fam_cfg = SyntheticFamilyConfig.model_validate(fam_dict)
    prof_cfg = SyntheticProfileConfig.model_validate(prof_dict)

    ds = generate_synthetic_dataset(
        fam_cfg,
        prof_cfg,
        n_samples=n_samples,
        seed_root=cal_seed,
    )
    splits = build_nested_splits(
        ds.y,
        dataset_id=ds.dataset_id,
        subsample_variant_id="calibration",
        dataset_sha256=ds.metadata["dataset_sha256"],
        master_seed=cal_seed,
        n_outer_folds=n_outer,
        n_inner_folds=n_inner,
    )

    model_scores: dict[str, float] = {}
    for c_dict in classical_dicts:
        c_cfg = ClassicalModelConfig.model_validate(c_dict)
        aucs = []
        for outer in splits.outer_folds:
            out = evaluate_classical_fold(
                c_cfg,
                ds.X,
                ds.y,
                outer,
                d_target=int(prof_cfg.n_features),
                master_seed=cal_seed,
                dataset_id=ds.dataset_id,
                subsample_variant_id="calibration",
            )
            aucs.append(out.roc_auc_test)
        model_scores[c_cfg.config_id] = float(np.mean(aucs))

    best_model = max(model_scores, key=lambda k: model_scores[k])
    return {
        "family_id": fam_cfg.family_id,
        "family_name": fam_cfg.name,
        "profile_id": prof_cfg.profile_id,
        "sigma_f": float(getattr(fam_cfg.noise_levels, prof_cfg.feature_noise_level)),
        "model_scores": model_scores,
        "best_model": best_model,
        "best_roc_auc": float(model_scores[best_model]),
    }


def run_isolated_calibration(
    syn_cfg: SyntheticBenchmarkConfig,
    classical_catalog: ClassicalCatalogConfig,
    *,
    workers: int = 8,
    p1_min: float = 0.85,
    p1_max: float = 0.99,
    min_drop: float = 0.01,
) -> dict[str, Any]:
    """Run classical-baseline calibration strictly on syn_cfg.calibration_seed."""
    prof_map = {p.profile_id: p for p in syn_cfg.profiles}
    missing = [pid for pid in CALIBRATION_PROFILES if pid not in prof_map]
    if missing:
        raise ValueError(f"Missing calibration profiles in synthetic config: {missing}.")

    c_dicts = [m.model_dump() for m in classical_catalog.models]
    tasks = [
        (
            fam.model_dump(),
            prof_map[pid].model_dump(),
            syn_cfg.n_samples,
            syn_cfg.calibration_seed,
            syn_cfg.n_outer_folds,
            syn_cfg.n_inner_folds,
            c_dicts,
        )
        for fam in syn_cfg.families
        for pid in CALIBRATION_PROFILES
    ]

    if workers <= 1 or len(tasks) == 1:
        raw_results = [_eval_calibration_dataset(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            raw_results = list(pool.map(_eval_calibration_dataset, tasks))

    by_family: dict[str, dict[str, dict[str, Any]]] = {}
    for res in raw_results:
        by_family.setdefault(res["family_id"], {})[res["profile_id"]] = res

    family_reports: list[dict[str, Any]] = []
    n_pass = 0
    for fam in syn_cfg.families:
        f_res = by_family[fam.family_id]
        r1 = f_res["P1_base_d4"]
        r3 = f_res["P3_feat_noise_d4"]
        r7 = f_res["P7_hard_d8"]

        best_p1 = float(r1["best_roc_auc"])
        best_p3 = float(r3["best_roc_auc"])
        best_p7 = float(r7["best_roc_auc"])

        p1_in_band = bool(p1_min <= best_p1 <= p1_max)
        p3_drops = bool(best_p3 < best_p1 - min_drop)
        p7_drops = bool(best_p7 < best_p1 - min_drop)
        status = "PASS" if (p1_in_band and p3_drops and p7_drops) else "ADJUST"
        if status == "PASS":
            n_pass += 1

        family_reports.append(
            {
                "family_id": fam.family_id,
                "family_name": fam.name,
                "noise_levels": fam.noise_levels.model_dump(),
                "best_p1": round(best_p1, 4),
                "best_p1_model": r1["best_model"],
                "best_p3": round(best_p3, 4),
                "best_p3_model": r3["best_model"],
                "best_p7": round(best_p7, 4),
                "best_p7_model": r7["best_model"],
                "delta_p3": round(best_p3 - best_p1, 4),
                "delta_p7": round(best_p7 - best_p1, 4),
                "p1_in_band": p1_in_band,
                "p3_drops": p3_drops,
                "p7_drops": p7_drops,
                "status": status,
                "per_profile": f_res,
            }
        )

    return {
        "spec_version": syn_cfg.spec_version,
        "calibration_seed": syn_cfg.calibration_seed,
        "master_seed_disjoint": syn_cfg.calibration_seed != syn_cfg.master_seed,
        "criteria": {
            "p1_min": p1_min,
            "p1_max": p1_max,
            "min_drop": min_drop,
        },
        "n_families": len(family_reports),
        "n_pass": n_pass,
        "n_adjust": len(family_reports) - n_pass,
        "all_pass": n_pass == len(family_reports),
        "families": family_reports,
    }
