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
