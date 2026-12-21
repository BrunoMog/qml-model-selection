"""Deterministic seeding derived from SHA-256 and numpy.random.SeedSequence."""

from __future__ import annotations

import hashlib

import numpy as np


def _canonical_entropy_128(master_seed: int, keys: tuple[str | int, ...]) -> int:
    """Hash master_seed and canonical string keys into a deterministic 128-bit integer."""
    hasher = hashlib.sha256()
    payload = "|".join([str(int(master_seed)), *(str(k) for k in keys)])
    hasher.update(payload.encode("utf-8"))
    return int.from_bytes(hasher.digest()[:16], byteorder="big", signed=False)


def derive_seed_sequence(master_seed: int, *keys: str | int) -> np.random.SeedSequence:
    """Derive a reproducible SeedSequence from a root seed and canonical keys."""
    entropy = _canonical_entropy_128(master_seed, keys)
    return np.random.SeedSequence(entropy)


def derive_rng(master_seed: int, *keys: str | int) -> np.random.Generator:
    """Derive a reproducible numpy Generator (PCG64) from a root seed and keys."""
    return np.random.default_rng(derive_seed_sequence(master_seed, *keys))


def derive_int_seed(master_seed: int, *keys: str | int) -> int:
    """Derive a reproducible non-negative 31-bit integer seed compatible with scikit-learn."""
    ss = derive_seed_sequence(master_seed, *keys)
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
