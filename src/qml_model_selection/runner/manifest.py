"""Environment manifest collection and canonical execution config hashing."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import psutil
import scipy
import sklearn
import torch

from qml_model_selection.version import PIPELINE_VERSION, SPEC_VERSION


def _git_info(repo_root: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return sha, bool(status)
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown", True


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_environment_manifest(repo_root: Path | None = None) -> dict[str, Any]:
    """Collect reproducible software, git, lockfile, and hardware metadata."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    git_sha, git_dirty = _git_info(root)
    vm = psutil.virtual_memory()
    return {
        "pipeline_version": PIPELINE_VERSION,
        "spec_version": SPEC_VERSION,
        "git_commit_sha": git_sha,
        "git_is_dirty": git_dirty,
        "uv_lock_sha256": _file_sha256(root / "uv.lock"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "pennylane": qml.__version__,
            "torch": torch.__version__,
        },
    }


def compute_execution_config_hash(
    *,
    env_manifest: dict[str, Any],
    dataset_sha256: str,
    subsample_variant_id: str,
    split_id: str,
    config_spec: dict[str, Any],
    init_seed: int,
) -> str:
    """Compute canonical SHA-256 execution hash per v1.0.0 architecture spec."""
    payload = {
        "pipeline_version": env_manifest["pipeline_version"],
        "git_commit_sha": env_manifest["git_commit_sha"],
        "git_is_dirty": env_manifest["git_is_dirty"],
        "uv_lock_sha256": env_manifest["uv_lock_sha256"],
        "dataset_sha256": dataset_sha256,
        "subsample_variant_id": subsample_variant_id,
        "split_id": split_id,
        "config_spec": config_spec,
        "init_seed": int(init_seed),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
