"""Pydantic v2 configuration schemas and YAML loaders."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class NoiseLevelsConfig(BaseModel):
    """Per-family noise standard deviation levels."""

    model_config = ConfigDict(extra="forbid")

    low: float = Field(gt=0.0)
    med: float = Field(gt=0.0)
    high: float = Field(gt=0.0)


class SyntheticFamilyConfig(BaseModel):
    """Configuration for a single synthetic geometric family."""

    model_config = ConfigDict(extra="forbid")

    family_id: str
    name: str
    noise_levels: NoiseLevelsConfig
    params: dict[str, Any] = Field(default_factory=dict)


class SyntheticProfileConfig(BaseModel):
    """Configuration for a controlled perturbation profile (P1..P7)."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str
    n_features: Literal[4, 8]
    feature_noise_level: Literal["low", "med", "high"]
    label_noise: float = Field(ge=0.0, lt=0.5)
    clean_minority_ratio: float = Field(gt=0.0, le=0.5)
    d_irrel: int = Field(ge=0)
    d_red: int = Field(ge=0)
    separability: Literal["medium", "low"]

    @property
    def d_block(self) -> int:
        return self.n_features - self.d_irrel - self.d_red

    @model_validator(mode="after")
    def _validate_d_block(self) -> SyntheticProfileConfig:
        if self.d_block < 4:
            raise ValueError(
                f"Profile '{self.profile_id}' yields d_block={self.d_block} < 4 "
                f"(n_features={self.n_features}, d_irrel={self.d_irrel}, d_red={self.d_red})."
            )
        return self


class SyntheticBenchmarkConfig(BaseModel):
    """Top-level configuration for the synthetic benchmark."""

    model_config = ConfigDict(extra="forbid")

    spec_version: str
    master_seed: int = Field(ge=0)
    calibration_seed: int = Field(ge=0)
    n_samples: int = Field(gt=0)
    n_outer_folds: int = Field(ge=2)
    n_inner_folds: int = Field(ge=2)
    families: list[SyntheticFamilyConfig] = Field(min_length=1)
    profiles: list[SyntheticProfileConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_and_disjoint(self) -> SyntheticBenchmarkConfig:
        if self.calibration_seed == self.master_seed:
            raise ValueError("calibration_seed must be strictly different from master_seed.")
        family_ids = [f.family_id for f in self.families]
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("Duplicate family_id detected in synthetic config.")
        profile_ids = [p.profile_id for p in self.profiles]
        if len(profile_ids) != len(set(profile_ids)):
            raise ValueError("Duplicate profile_id detected in synthetic config.")
        return self


def load_synthetic_config(path: Path | str) -> SyntheticBenchmarkConfig:
    """Load and strictly validate a synthetic benchmark YAML configuration."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SyntheticBenchmarkConfig.model_validate(raw)


class QuantumModelConfig(BaseModel):
    """Configuration for a single quantum model (FQK, PQK, VQC std, or VQC re-uploading)."""

    model_config = ConfigDict(extra="forbid")

    config_id: str
    paradigm: Literal["fqk", "pqk", "vqc_std", "vqc_reup"]
    encoding_family: Literal["angle_ry", "zz_iqp", "amplitude"]
    ansatz: Literal["none", "product", "he_linear", "strongly_entangling"] = "none"
    n_layers: int = Field(default=0, ge=0)
    vqc_epochs: int = Field(default=80, gt=0)
    vqc_lr: float = Field(default=0.05, gt=0.0)
    vqc_lr_min: float = Field(default=0.005, gt=0.0)
    vqc_batch_size: int = Field(default=32, gt=0)
    vqc_patience: int = Field(default=15, gt=0)
    vqc_min_epochs: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def _validate_model_spec(self) -> QuantumModelConfig:
        if self.paradigm in {"fqk", "pqk"}:
            if self.ansatz != "none" or self.n_layers != 0:
                raise ValueError(
                    f"Kernel model '{self.config_id}' must have ansatz='none' and n_layers=0."
                )
        else:
            if self.ansatz == "none" or self.n_layers <= 0:
                raise ValueError(
                    f"VQC model '{self.config_id}' requires ansatz!='none' and n_layers>0."
                )
            if self.paradigm == "vqc_reup" and self.encoding_family != "angle_ry":
                raise ValueError(
                    f"Re-uploading VQC '{self.config_id}' requires encoding_family='angle_ry'."
                )
        if self.vqc_lr_min > self.vqc_lr:
            raise ValueError("vqc_lr_min must be <= vqc_lr.")
        if self.vqc_min_epochs > self.vqc_epochs:
            raise ValueError("vqc_min_epochs must be <= vqc_epochs.")
        return self


class ClassicalModelConfig(BaseModel):
    """Configuration for a classical baseline model."""

    model_config = ConfigDict(extra="forbid")

    config_id: str
    model_type: Literal["logreg", "rbf_svm", "rf"]


class QuantumCatalogConfig(BaseModel):
    """Catalog of quantum model configurations."""

    model_config = ConfigDict(extra="forbid")

    spec_version: str
    models: list[QuantumModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> QuantumCatalogConfig:
        ids = [m.config_id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate config_id detected in quantum catalog.")
        return self


class ClassicalCatalogConfig(BaseModel):
    """Catalog of classical baseline configurations."""

    model_config = ConfigDict(extra="forbid")

    spec_version: str
    models: list[ClassicalModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> ClassicalCatalogConfig:
        ids = [m.config_id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate config_id detected in classical catalog.")
        return self


def load_quantum_catalog(path: Path | str) -> QuantumCatalogConfig:
    """Load and validate a quantum model catalog YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return QuantumCatalogConfig.model_validate(raw)


def load_classical_catalog(path: Path | str) -> ClassicalCatalogConfig:
    """Load and validate a classical model catalog YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ClassicalCatalogConfig.model_validate(raw)


class RealDatasetSpec(BaseModel):
    """Specification and pinned provenance for one external real dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    source: Literal["openml", "sklearn", "uci"]
    source_id: str | int
    version: str
    license: str
    external_origin_type: Literal["observational", "monte_carlo_sim"]
    domain: str
    n_samples_raw: int = Field(gt=0)
    n_features_raw: int = Field(ge=4)
    n_features_target: Literal[4, 8]
    positive_label: str
    zero_to_nan_cols: list[str] = Field(default_factory=list)
    subsample_variants: list[Literal["full", "primary", "sens_1", "sens_2"]] = Field(min_length=1)
    url: str | None = None
    raw_sha256: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_real_spec(self) -> RealDatasetSpec:
        if self.n_features_raw < self.n_features_target:
            raise ValueError(
                f"Dataset '{self.dataset_id}' has n_features_raw={self.n_features_raw} "
                f"< n_features_target={self.n_features_target} (artificial padding forbidden)."
            )
        if len(self.subsample_variants) != len(set(self.subsample_variants)):
            raise ValueError(
                f"Duplicate subsample_variants in dataset '{self.dataset_id}'."
            )
        if self.source == "uci" and not (self.url and self.url.strip()):
            raise ValueError(
                f"UCI dataset '{self.dataset_id}' must specify a non-empty url."
            )
        if self.raw_sha256 is not None and not _SHA256_RE.match(self.raw_sha256):
            raise ValueError(
                f"Dataset '{self.dataset_id}' raw_sha256 must be 64 lowercase hex characters."
            )
        return self


class RealBenchmarkConfig(BaseModel):
    """Top-level configuration for the external real dataset benchmark."""

    model_config = ConfigDict(extra="forbid")

    spec_version: str
    master_seed: int = Field(ge=0)
    subsample_n: int = Field(default=300, gt=0)
    n_outer_folds: int = Field(default=5, ge=2)
    n_inner_folds: int = Field(default=3, ge=2)
    datasets: list[RealDatasetSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_dataset_ids(self) -> RealBenchmarkConfig:
        ids = [d.dataset_id for d in self.datasets]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate dataset_id detected in real benchmark config.")
        return self


def load_real_config(path: Path | str) -> RealBenchmarkConfig:
    """Load and strictly validate a real benchmark YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return RealBenchmarkConfig.model_validate(raw)


class ExperimentConfig(BaseModel):
    """Configuration for a benchmark execution (pilot, full synthetic, or external real)."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    spec_version: str
    dataset_source: Literal["synthetic", "real"] = "synthetic"
    datasets_dir: str
    synthetic_config_path: str | None = "configs/datasets/synthetic_v1.yaml"
    real_config_path: str | None = None
    quantum_catalog_path: str = "configs/models/quantum_catalog_v1.yaml"
    classical_catalog_path: str = "configs/models/classical_v1.yaml"
    family_ids: list[str] | None = None
    profile_ids: list[str] | None = None
    dataset_ids: list[str] | None = None
    subsample_variant_ids: list[str] | None = None
    quantum_config_ids: list[str] | None = None
    classical_config_ids: list[str] | None = None
    vqc_init_seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], min_length=1)
    output_dir: str

    @model_validator(mode="after")
    def _validate_unique_seeds(self) -> ExperimentConfig:
        if len(self.vqc_init_seeds) != len(set(self.vqc_init_seeds)):
            raise ValueError("Duplicate seeds in vqc_init_seeds.")
        return self


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load and validate an experiment YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)


FeatureSetName = Literal["set_a", "set_b", "set_c", "set_d"]


class MetaLearningConfig(BaseModel):
    """Configuration for Phase 3 meta-learning, ablations, diagnostics, and figures."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    spec_version: str
    master_seed: int = Field(default=20261220, ge=0)
    synthetic_run_dir: str = "artifacts/runs/full_synthetic_v1"
    external_run_dir: str = "artifacts/runs/external_real_v1"
    output_dir: str = "artifacts/runs/meta_learning_v1"
    figures_dir: str = "docs/figures"
    feature_sets: list[FeatureSetName] = Field(
        default_factory=lambda: ["set_a", "set_b", "set_c", "set_d"], min_length=1
    )
    ablation_feature_sets: list[FeatureSetName] = Field(
        default_factory=lambda: ["set_a", "set_b"], min_length=1
    )
    hit_epsilon: float = Field(default=0.01, ge=0.0)
    bootstrap_resamples: int = Field(default=10000, ge=100)
    n_inner_splits: int = Field(default=5, ge=2)


def load_meta_learning_config(path: Path | str) -> MetaLearningConfig:
    """Load and validate a meta-learning YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return MetaLearningConfig.model_validate(raw)
