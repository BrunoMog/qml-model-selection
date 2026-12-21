"""Structural circuit descriptors c_i compiled to {RX, RY, RZ, H, CNOT}."""

from __future__ import annotations

from typing import Any

import numpy as np
import pennylane as qml

from qml_model_selection.config import QuantumModelConfig
from qml_model_selection.models.quantum.circuits import (
    apply_ansatz_layer,
    apply_feature_map,
    n_params_per_qubit,
    n_qubits_for_encoding,
)

BASIS_GATE_SET = {"RX", "RY", "RZ", "H", "CNOT"}


def _encoding_entanglement_topology(encoding_family: str) -> str:
    if encoding_family == "angle_ry":
        return "none"
    if encoding_family == "zz_iqp":
        return "ring"
    if encoding_family == "amplitude":
        return "generic_state_prep"
    raise ValueError(f"Unknown encoding_family: '{encoding_family}'.")


def _ansatz_entanglement_topology(ansatz: str) -> str:
    if ansatz in {"none", "product"}:
        return "none"
    if ansatz == "he_linear":
        return "linear"
    if ansatz == "strongly_entangling":
        return "ring"
    raise ValueError(f"Unknown ansatz: '{ansatz}'.")


def _compile_and_measure_tape(qfunc: object, n_qubits: int, *args: object) -> tuple[int, int, int]:
    """Decompose circuit tape into BASIS_GATE_SET and return (depth, n_1q, n_2q)."""
    dev = qml.device("default.qubit", wires=n_qubits)
    qnode = qml.QNode(qfunc, dev)  # type: ignore[arg-type]
    tape = qml.workflow.construct_tape(qnode)(*args)
    decomposed_tapes, _ = qml.transforms.decompose(tape, gate_set=BASIS_GATE_SET)
    comp = decomposed_tapes[0]

    n_1q = 0
    n_2q = 0
    for op in comp.operations:
        n_wires = len(op.wires)
        if n_wires == 1:
            n_1q += 1
        elif n_wires == 2:
            n_2q += 1
        else:
            raise RuntimeError(
                f"Unexpected {n_wires}-qubit gate '{op.name}' after decomposition "
                f"into {sorted(BASIS_GATE_SET)}."
            )
    depth = int(comp.graph.get_depth())
    return depth, n_1q, n_2q


def _dummy_input(encoding_family: str, n_qubits: int) -> np.ndarray:
    if encoding_family == "amplitude":
        vec = np.linspace(0.2, 0.9, num=1 << n_qubits, dtype=np.float64)
        return vec / np.linalg.norm(vec)
    return np.linspace(-0.7, 0.7, num=n_qubits, dtype=np.float64)


def extract_circuit_descriptors(cfg: QuantumModelConfig, d_model: int) -> dict[str, Any]:
    """Extract deterministic structural descriptors c_i for a quantum model configuration."""
    n_qubits = n_qubits_for_encoding(cfg.encoding_family, d_model)
    wires = list(range(n_qubits))
    x_dummy = _dummy_input(cfg.encoding_family, n_qubits)
    p_per_q = n_params_per_qubit(cfg.ansatz)

    def _encoding_only(x: np.ndarray) -> object:
        apply_feature_map(cfg.encoding_family, x, wires, use_mottonen=True)
        return qml.expval(qml.PauliZ(0))

    enc_depth_single, enc_1q_single, enc_2q_single = _compile_and_measure_tape(
        _encoding_only, n_qubits, x_dummy
    )

    if cfg.paradigm in {"fqk", "pqk"}:
        n_data_layers = 1
        encoding_depth = enc_depth_single
        encoding_1q = enc_1q_single
        encoding_2q = enc_2q_single
        ansatz_depth = 0
        ansatz_1q = 0
        ansatz_2q = 0
        total_depth = enc_depth_single
        total_1q = enc_1q_single
        total_2q = enc_2q_single
        n_ansatz_params = 0
        n_encoding_params = 0
        n_classical_readout_params = 0
    elif cfg.paradigm == "vqc_std":
        n_data_layers = 1
        theta_dummy = np.linspace(-0.3, 0.3, num=cfg.n_layers * n_qubits * p_per_q).reshape(
            cfg.n_layers, n_qubits, p_per_q
        )

        def _ansatz_only(th: np.ndarray) -> object:
            for layer_idx in range(cfg.n_layers):
                apply_ansatz_layer(cfg.ansatz, th[layer_idx], wires, layer_idx)
            return qml.expval(qml.PauliZ(0))

        def _full_std(x: np.ndarray, th: np.ndarray) -> object:
            apply_feature_map(cfg.encoding_family, x, wires, use_mottonen=True)
            for layer_idx in range(cfg.n_layers):
                apply_ansatz_layer(cfg.ansatz, th[layer_idx], wires, layer_idx)
            return qml.expval(qml.PauliZ(0))

        encoding_depth = enc_depth_single
        encoding_1q = enc_1q_single
        encoding_2q = enc_2q_single
        ansatz_depth, ansatz_1q, ansatz_2q = _compile_and_measure_tape(
            _ansatz_only, n_qubits, theta_dummy
        )
        total_depth, total_1q, total_2q = _compile_and_measure_tape(
            _full_std, n_qubits, x_dummy, theta_dummy
        )
        n_ansatz_params = int(cfg.n_layers * n_qubits * p_per_q)
        n_encoding_params = 0
        n_classical_readout_params = 2  # a, b
    elif cfg.paradigm == "vqc_reup":
        n_data_layers = int(cfg.n_layers)
        theta_dummy = np.linspace(-0.3, 0.3, num=cfg.n_layers * n_qubits * p_per_q).reshape(
            cfg.n_layers, n_qubits, p_per_q
        )
        w_dummy = np.ones((cfg.n_layers, n_qubits), dtype=np.float64)

        def _ansatz_only_reup(th: np.ndarray) -> object:
            for layer_idx in range(cfg.n_layers):
                apply_ansatz_layer(cfg.ansatz, th[layer_idx], wires, layer_idx)
            return qml.expval(qml.PauliZ(0))

        def _full_reup(x: np.ndarray, w: np.ndarray, th: np.ndarray) -> object:
            for layer_idx in range(cfg.n_layers):
                apply_feature_map(
                    cfg.encoding_family, w[layer_idx] * x, wires, use_mottonen=True
                )
                apply_ansatz_layer(cfg.ansatz, th[layer_idx], wires, layer_idx)
            return qml.expval(qml.PauliZ(0))

        encoding_depth = enc_depth_single * n_data_layers
        encoding_1q = enc_1q_single * n_data_layers
        encoding_2q = enc_2q_single * n_data_layers
        ansatz_depth, ansatz_1q, ansatz_2q = _compile_and_measure_tape(
            _ansatz_only_reup, n_qubits, theta_dummy
        )
        total_depth, total_1q, total_2q = _compile_and_measure_tape(
            _full_reup, n_qubits, x_dummy, w_dummy, theta_dummy
        )
        n_ansatz_params = int(cfg.n_layers * n_qubits * p_per_q)
        n_encoding_params = int(cfg.n_layers * n_qubits)
        n_classical_readout_params = 2  # a, b
    else:
        raise ValueError(f"Unknown paradigm: '{cfg.paradigm}'.")

    enc_topo = _encoding_entanglement_topology(cfg.encoding_family)
    ans_topo = _ansatz_entanglement_topology(cfg.ansatz)
    total_gates = total_1q + total_2q
    two_q_ratio = float(total_2q / total_gates) if total_gates > 0 else 0.0
    n_total_params = n_ansatz_params + n_encoding_params + n_classical_readout_params

    return {
        "config_id": cfg.config_id,
        "paradigm": cfg.paradigm,
        "encoding_family": cfg.encoding_family,
        "encoding_entanglement_topology": enc_topo,
        "ansatz_entanglement_topology": ans_topo,
        "is_kernel": int(cfg.paradigm in {"fqk", "pqk"}),
        "is_projected_kernel": int(cfg.paradigm == "pqk"),
        "uses_reuploading": int(cfg.paradigm == "vqc_reup"),
        "has_entanglement": int(total_2q > 0),
        "n_qubits": int(n_qubits),
        "qubits_per_feature": float(n_qubits / float(d_model)),
        "n_data_layers": int(n_data_layers),
        "n_ansatz_params": int(n_ansatz_params),
        "n_encoding_params": int(n_encoding_params),
        "n_classical_readout_params": int(n_classical_readout_params),
        "n_trainable_params_total": int(n_total_params),
        "encoding_depth": int(encoding_depth),
        "encoding_1q_gates": int(encoding_1q),
        "encoding_2q_gates": int(encoding_2q),
        "ansatz_depth": int(ansatz_depth),
        "ansatz_1q_gates": int(ansatz_1q),
        "ansatz_2q_gates": int(ansatz_2q),
        "total_depth": int(total_depth),
        "total_1q_gates": int(total_1q),
        "total_2q_gates": int(total_2q),
        "two_qubit_gate_ratio": two_q_ratio,
    }
