"""Pydantic v2 configuration schemas and YAML loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class ExperimentConfig(BaseModel):
    """Configuration for a benchmark execution (pilot, full synthetic, or external real)."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    spec_version: str
    dataset_source: Literal["synthetic", "real"] = "synthetic"
    datasets_dir: str
    synthetic_config_path: str | None = "configs/datasets/synthetic_v1.yaml"
    quantum_catalog_path: str = "configs/models/quantum_catalog_v1.yaml"
    classical_catalog_path: str = "configs/models/classical_v1.yaml"
    family_ids: list[str] | None = None
    profile_ids: list[str] | None = None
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
