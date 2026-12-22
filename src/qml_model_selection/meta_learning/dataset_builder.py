"""Meta-table assembly and fold-safe design matrices for ablations 1-3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from qml_model_selection.features.base import ID_COLUMNS, MetaFeatureSanitizer

AblationName = Literal["ablation_0", "ablation_1", "ablation_2", "ablation_3"]

C_CAT_STRING_COLS: tuple[str, ...] = (
    "paradigm",
    "encoding_family",
    "encoding_entanglement_topology",
    "ansatz_entanglement_topology",
)

C_CAT_FLAG_COLS: tuple[str, ...] = (
    "is_kernel",
    "is_projected_kernel",
    "uses_reuploading",
    "has_entanglement",
)

C_NUM_COLS: tuple[str, ...] = (
    "n_qubits",
    "qubits_per_feature",
    "n_data_layers",
    "n_ansatz_params",
    "n_encoding_params",
    "n_classical_readout_params",
    "n_trainable_params_total",
    "encoding_depth",
    "encoding_1q_gates",
    "encoding_2q_gates",
    "ansatz_depth",
    "ansatz_1q_gates",
    "ansatz_2q_gates",
    "total_depth",
    "total_1q_gates",
    "total_2q_gates",
    "two_qubit_gate_ratio",
)

# Deterministic category vocabularies matching v1.0.0 quantum catalog specification.
_FIXED_CAT_VALUES: dict[str, tuple[str, ...]] = {
    "paradigm": ("fqk", "pqk", "vqc_reup", "vqc_std"),
    "encoding_family": ("amplitude", "angle_ry", "zz_iqp"),
    "encoding_entanglement_topology": ("generic_state_prep", "none", "ring"),
    "ansatz_entanglement_topology": ("linear", "none", "ring"),
}


@dataclass(frozen=True)
class MetaDatasetBundle:
    """Quantum performance rows joined with mean pre-PCA meta-features."""

    df: pd.DataFrame
    meta_feature_cols: list[str]
    quantum_config_ids: list[str]
    classical_df: pd.DataFrame


def load_meta_table(
    run_dir: Path | str,
    *,
    feature_set: str,
    include_variants: tuple[str, ...] = ("full", "primary"),
) -> MetaDatasetBundle:
    """Load summary_results + aggregated mean meta-features for one feature_set."""
    rdir = Path(run_dir)
    summary_df = pd.read_parquet(rdir / "summary_results.parquet")
    mf_agg = pd.read_parquet(rdir / "meta_features_agg.parquet")

    if summary_df.empty:
        raise ValueError(f"Empty summary_results.parquet in '{rdir}'.")
    if "is_complete" in summary_df.columns and not bool(summary_df["is_complete"].all()):
        n_inc = int((~summary_df["is_complete"]).sum())
        raise ValueError(
            f"Cannot build meta-table from incomplete summary in '{rdir}' "
            f"({n_inc} incomplete rows)."
        )

    summary_sub = summary_df[
        summary_df["subsample_variant_id"].isin(include_variants)
    ].copy()
    is_classical = summary_sub["config_id"].astype(str).str.startswith("classical_")
    classical_df = summary_sub[is_classical].reset_index(drop=True)
    q_df = summary_sub[~is_classical].reset_index(drop=True)

    mf_sub = mf_agg[
        (mf_agg["feature_set"] == feature_set)
        & (mf_agg["subsample_variant_id"].isin(include_variants))
    ].copy()
    if mf_sub.empty:
        raise ValueError(
            f"No meta-features found for feature_set='{feature_set}' in '{rdir}'."
        )

    # Keep ONLY mean meta-feature columns (never fold_std or ID columns).
    candidate_cols = sorted(
        c
        for c in mf_sub.columns
        if c not in ID_COLUMNS and not c.endswith("__fold_std")
    )
    meta_cols = [c for c in candidate_cols if not mf_sub[c].isna().all()]
    if not meta_cols:
        raise ValueError(f"All meta-features are NaN for feature_set='{feature_set}'.")

    mf_join = mf_sub[["dataset_id", "subsample_variant_id", *meta_cols]].copy()
    if mf_join.duplicated(subset=["dataset_id", "subsample_variant_id"]).any():
        raise ValueError("Duplicate (dataset_id, subsample_variant_id) rows in meta_features_agg.")

    # Avoid column name collision between summary and meta-features.
    overlap = sorted(set(q_df.columns) & set(meta_cols))
    if overlap:
        raise ValueError(f"Unexpected column overlap between summary and meta-features: {overlap}.")

    merged = q_df.merge(
        mf_join,
        on=["dataset_id", "subsample_variant_id"],
        how="inner",
        validate="many_to_one",
    )
    if len(merged) != len(q_df):
        raise ValueError(
            f"Meta-feature join lost rows for '{feature_set}' in '{rdir}': "
            f"{len(merged)} vs expected {len(q_df)}."
        )

    q_ids = sorted(merged["config_id"].astype(str).unique().tolist())
    merged = merged.sort_values(
        ["family_id", "dataset_id", "subsample_variant_id", "config_id"]
    ).reset_index(drop=True)
    return MetaDatasetBundle(
        df=merged,
        meta_feature_cols=meta_cols,
        quantum_config_ids=q_ids,
        classical_df=classical_df,
    )


def _encode_circuit_descriptors(
    df: pd.DataFrame,
    *,
    ablation: str,
    all_config_ids: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return (c_df, c_cat_cols, c_num_cols) with deterministic sorted columns."""
    data: dict[str, np.ndarray] = {}
    c_cat_cols: list[str] = []
    c_num_cols: list[str] = []

    if ablation == "ablation_1":
        cfg_vals = df["config_id"].astype(str).to_numpy()
        for cid in sorted(all_config_ids):
            col_name = f"cfg__{cid}"
            data[col_name] = (cfg_vals == cid).astype(np.float64)
            c_cat_cols.append(col_name)
    elif ablation in {"ablation_2", "ablation_3"}:
        for col in C_CAT_STRING_COLS:
            vals = df[col].astype(str).to_numpy()
            vocab = _FIXED_CAT_VALUES[col]
            for v in vocab:
                col_name = f"c__{col}__{v}"
                data[col_name] = (vals == v).astype(np.float64)
                c_cat_cols.append(col_name)
        for col in C_CAT_FLAG_COLS:
            col_name = f"c__{col}"
            data[col_name] = df[col].to_numpy(dtype=np.float64)
            c_cat_cols.append(col_name)
        if ablation == "ablation_3":
            for col in C_NUM_COLS:
                col_name = f"c__{col}"
                data[col_name] = df[col].to_numpy(dtype=np.float64)
                c_num_cols.append(col_name)
    else:
        raise ValueError(f"Unsupported joint ablation '{ablation}'.")

    return pd.DataFrame(data, index=df.index), c_cat_cols, c_num_cols


def sanitize_meta_features_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    max_nan_frac: float = 0.20,
    var_threshold: float = 1e-12,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Fit MetaFeatureSanitizer on unique training datasets and transform train/test."""
    unique_train = train_df.drop_duplicates(
        subset=["dataset_id", "subsample_variant_id"]
    )
    sanitizer = MetaFeatureSanitizer(
        max_nan_frac=max_nan_frac,
        var_threshold=var_threshold,
    )
    sanitizer.fit(unique_train, meta_feature_cols)
    m_tr = sanitizer.transform(train_df)
    m_te = sanitizer.transform(test_df)
    return m_tr, m_te, list(sanitizer.kept_columns_)


def build_design_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_feature_cols: list[str],
    *,
    ablation: str,
    all_config_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str]]:
    """Build sanitized fold-safe design matrices [m_D, c_cat, c_num] for ablations 1-3."""
    m_tr, m_te, m_cols = sanitize_meta_features_train_test(
        train_df, test_df, meta_feature_cols
    )
    c_tr, c_cat_cols, c_num_cols = _encode_circuit_descriptors(
        train_df, ablation=ablation, all_config_ids=all_config_ids
    )
    c_te, _, _ = _encode_circuit_descriptors(
        test_df, ablation=ablation, all_config_ids=all_config_ids
    )

    x_tr = pd.concat([m_tr, c_tr], axis=1)
    x_te = pd.concat([m_te, c_te], axis=1)
    return x_tr, x_te, m_cols, c_cat_cols, c_num_cols
