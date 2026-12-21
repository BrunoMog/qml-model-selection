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


def _git_info(repo_root: Path) -> tuple[str, bool, str]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status_bytes = subprocess.check_output(
            ["git", "status", "--porcelain", "-uall"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
        )
        status_text = status_bytes.decode("utf-8", errors="replace").strip()
        if not status_text:
            return sha, False, "clean"

        diff_bytes = subprocess.check_output(
            ["git", "diff", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
        )
        hasher = hashlib.sha256()
        hasher.update(b"STATUS\0")
        hasher.update(status_bytes)
        hasher.update(b"\0DIFF\0")
        hasher.update(diff_bytes)

        untracked_paths = sorted(
            line[3:].strip()
            for line in status_text.splitlines()
            if line.startswith("?? ")
        )
        for rel_str in untracked_paths:
            # Strip optional quotes returned by git for paths with special chars.
            clean_rel = (
                rel_str[1:-1] if rel_str.startswith('"') and rel_str.endswith('"') else rel_str
            )
            fpath = repo_root / clean_rel
            hasher.update(b"\0UNTRACKED\0")
            hasher.update(clean_rel.encode("utf-8", errors="replace"))
            hasher.update(b"\0")
            if fpath.is_file():
                with fpath.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        hasher.update(chunk)

        return sha, True, hasher.hexdigest()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown", True, "unknown"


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
    git_sha, git_dirty, git_worktree_sha256 = _git_info(root)
    vm = psutil.virtual_memory()
    return {
        "pipeline_version": PIPELINE_VERSION,
        "spec_version": SPEC_VERSION,
        "git_commit_sha": git_sha,
        "git_is_dirty": git_dirty,
        "git_worktree_sha256": git_worktree_sha256,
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
    master_seed: int,
    init_seed: int,
) -> str:
    """Compute canonical SHA-256 execution hash covering code, worktree, data, and seeds."""
    payload = {
        "pipeline_version": env_manifest["pipeline_version"],
        "git_commit_sha": env_manifest["git_commit_sha"],
        "git_is_dirty": env_manifest["git_is_dirty"],
        "git_worktree_sha256": env_manifest["git_worktree_sha256"],
        "uv_lock_sha256": env_manifest["uv_lock_sha256"],
        "dataset_sha256": dataset_sha256,
        "subsample_variant_id": subsample_variant_id,
        "split_id": split_id,
        "config_spec": config_spec,
        "master_seed": int(master_seed),
        "init_seed": int(init_seed),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
