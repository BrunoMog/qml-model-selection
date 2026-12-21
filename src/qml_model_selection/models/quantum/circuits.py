"""PennyLane quantum feature maps, variational ansätze, statevectors, and 1-RDM extraction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from qml_model_selection.preprocessing.transforms import (
    amplitude_norm_preserving_transform,
    angle_tanh_transform,
)


def n_qubits_for_encoding(encoding_family: str, d_model: int) -> int:
    """Return the exact qubit count required by an encoding family for d_model features."""
    if encoding_family in {"angle_ry", "zz_iqp"}:
        return int(d_model)
    if encoding_family == "amplitude":
        return int(np.ceil(np.log2(d_model + 1)))
    raise ValueError(f"Unknown encoding_family: '{encoding_family}'.")


def prepare_quantum_input(encoding_family: str, Z: np.ndarray) -> tuple[np.ndarray, int]:
    """Transform standardized model features Z into quantum encoding inputs."""
    if encoding_family in {"angle_ry", "zz_iqp"}:
        phi = angle_tanh_transform(Z)
        return phi, int(phi.shape[1])
    if encoding_family == "amplitude":
        return amplitude_norm_preserving_transform(Z)
    raise ValueError(f"Unknown encoding_family: '{encoding_family}'.")


def apply_feature_map(
    encoding_family: str,
    x: object,
    wires: Sequence[int],
    *,
    use_mottonen: bool = False,
) -> None:
    """Apply a quantum feature map to `wires` (supports 1D single or 2D batched inputs)."""
    n_q = len(wires)
    is_batched = hasattr(x, "ndim") and x.ndim == 2  # type: ignore[union-attr]

    if encoding_family == "angle_ry":
        for j, w in enumerate(wires):
            feat = x[:, j] if is_batched else x[j]  # type: ignore[index]
            qml.RY(feat, wires=w)
        return

    if encoding_family == "zz_iqp":
        ring_edges = [(wires[j], wires[(j + 1) % n_q]) for j in range(n_q)]
        for _ in range(2):
            for w in wires:
                qml.Hadamard(wires=w)
            for j, w in enumerate(wires):
                feat = x[:, j] if is_batched else x[j]  # type: ignore[index]
                qml.RZ(2.0 * feat, wires=w)
            for j, (wj, wk) in enumerate(ring_edges):
                k = (j + 1) % n_q
                fj = x[:, j] if is_batched else x[j]  # type: ignore[index]
                fk = x[:, k] if is_batched else x[k]  # type: ignore[index]
                qml.CNOT(wires=[wj, wk])
                qml.RZ(2.0 * fj * fk, wires=wk)
                qml.CNOT(wires=[wj, wk])
        return

    if encoding_family == "amplitude":
        if use_mottonen:
            qml.MottonenStatePreparation(x, wires=wires)
        else:
            qml.StatePrep(x, wires=wires)
        return

    raise ValueError(f"Unknown encoding_family: '{encoding_family}'.")


def n_params_per_qubit(ansatz: str) -> int:
    """Return trainable rotation parameters per qubit per ansatz layer."""
    if ansatz in {"product", "he_linear"}:
        return 2
    if ansatz == "strongly_entangling":
        return 3
    if ansatz == "none":
        return 0
    raise ValueError(f"Unknown ansatz: '{ansatz}'.")


def apply_ansatz_layer(
    ansatz: str,
    theta_layer: object,
    wires: Sequence[int],
    layer_idx: int,
) -> None:
    """Apply a single variational ansatz layer on `wires`."""
    n_q = len(wires)
    if ansatz == "product":
        for q, w in enumerate(wires):
            qml.RY(theta_layer[q, 0], wires=w)  # type: ignore[index]
            qml.RZ(theta_layer[q, 1], wires=w)  # type: ignore[index]
        return

    if ansatz == "he_linear":
        for q, w in enumerate(wires):
            qml.RY(theta_layer[q, 0], wires=w)  # type: ignore[index]
            qml.RZ(theta_layer[q, 1], wires=w)  # type: ignore[index]
        for q in range(n_q - 1):
            qml.CNOT(wires=[wires[q], wires[q + 1]])
        return

    if ansatz == "strongly_entangling":
        for q, w in enumerate(wires):
            qml.Rot(
                theta_layer[q, 0],  # type: ignore[index]
                theta_layer[q, 1],  # type: ignore[index]
                theta_layer[q, 2],  # type: ignore[index]
                wires=w,
            )
        if n_q >= 2:
            # 1-indexed layer l = layer_idx + 1 -> r = l mod (n_q - 1) + 1
            step = ((layer_idx + 1) % (n_q - 1)) + 1
            for q in range(n_q):
                qml.CNOT(wires=[wires[q], wires[(q + step) % n_q]])
        return

    raise ValueError(f"Unknown ansatz: '{ansatz}'.")


def evaluate_feature_map_states(
    encoding_family: str,
    X_q: np.ndarray,
    n_qubits: int,
) -> np.ndarray:
    """Compute exact statevectors (N, 2**n_qubits) using vectorized default.qubit."""
    x_arr = np.asarray(X_q, dtype=np.float64)
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def _state_circuit(x_batch: np.ndarray) -> np.ndarray:
        apply_feature_map(encoding_family, x_batch, range(n_qubits), use_mottonen=False)
        return qml.state()

    states = np.asarray(_state_circuit(x_arr), dtype=np.complex128)
    if states.ndim == 1:
        states = states[np.newaxis, :]
    return states


def extract_1rdm_pauli_vectors(states: np.ndarray, n_qubits: int) -> np.ndarray:
    """Extract local Pauli expectations [<X_0>, <Y_0>, <Z_0>, ..., <Z_{n-1}>] from statevectors.

    Follows PennyLane big-endian qubit ordering (qubit 0 is the most significant bit).
    """
    psi = np.asarray(states, dtype=np.complex128)
    if psi.ndim != 2 or psi.shape[1] != (1 << n_qubits):
        raise ValueError(
            f"Expected states shape (N, {1 << n_qubits}), got {psi.shape}."
        )
    n_samples = psi.shape[0]
    out = np.empty((n_samples, 3 * n_qubits), dtype=np.float64)
    for q in range(n_qubits):
        left = 1 << q
        right = 1 << (n_qubits - q - 1)
        reshaped = psi.reshape(n_samples, left, 2, right)
        a = reshaped[:, :, 0, :]
        b = reshaped[:, :, 1, :]
        prob0 = np.sum(np.abs(a) ** 2, axis=(1, 2))
        prob1 = np.sum(np.abs(b) ** 2, axis=(1, 2))
        coh = np.sum(np.conj(a) * b, axis=(1, 2))
        out[:, 3 * q] = 2.0 * np.real(coh)  # <X_q>
        out[:, 3 * q + 1] = 2.0 * np.imag(coh)  # <Y_q>
        out[:, 3 * q + 2] = prob0 - prob1  # <Z_q>
    return out
