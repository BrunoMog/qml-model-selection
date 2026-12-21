"""Tests for quantum circuits, 1-RDM, kernel diagnostics, descriptors, and amp-VQC gradients."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

from qml_model_selection.config import load_quantum_catalog
from qml_model_selection.features.circuit_descriptors import extract_circuit_descriptors
from qml_model_selection.models.quantum.circuits import (
    apply_feature_map,
    evaluate_feature_map_states,
    extract_1rdm_pauli_vectors,
    prepare_quantum_input,
)
from qml_model_selection.models.quantum.kernels import (
    _fidelity_kernel_matrix,
    compute_centered_kta,
    compute_gram_effective_rank,
    compute_kta,
    compute_offdiag_stats,
)
from qml_model_selection.models.quantum.vqc import build_vqc_qnode

QCATALOG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "models" / "quantum_catalog_v1.yaml"
)


@pytest.mark.parametrize("encoding_family", ["angle_ry", "zz_iqp", "amplitude"])
def test_statevectors_1rdm_and_fqk_match_pennylane_reference(encoding_family: str) -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(size=(6, 4))
    x_q, n_q = prepare_quantum_input(encoding_family, z)
    states = evaluate_feature_map_states(encoding_family, x_q, n_q)

    # Unit norm for every sample.
    assert states.shape == (6, 1 << n_q)
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-12)

    # Compare 1-RDM Pauli expectations directly against PennyLane expval.
    v_fast = extract_1rdm_pauli_vectors(states, n_q)
    dev = qml.device("default.qubit", wires=n_q)

    @qml.qnode(dev)
    def _ref_paulis(x: np.ndarray):
        apply_feature_map(encoding_family, x, range(n_q), use_mottonen=True)
        obs = []
        for q in range(n_q):
            obs.extend([qml.expval(qml.PauliX(q)), qml.expval(qml.PauliY(q))])
            obs.append(qml.expval(qml.PauliZ(q)))
        return obs

    for i in range(6):
        ref_vec = np.asarray(_ref_paulis(x_q[i]), dtype=np.float64)
        np.testing.assert_allclose(v_fast[i], ref_vec, atol=1e-12, rtol=1e-12)

    # FQK is symmetric, unit diagonal, and PSD.
    k_mat = _fidelity_kernel_matrix(states, states)
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(k_mat), 1.0, atol=1e-12)
    min_eig = float(np.min(np.linalg.eigvalsh(k_mat)))
    assert min_eig >= -1e-10


def test_kernel_diagnostics_analytical_cases() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    ys = np.array([-1.0, -1.0, 1.0, 1.0])
    y_mat = np.outer(ys, ys)

    # Perfect alignment with Y = y y^T (shifted to positive semi-definite rank-1 matrix).
    k_perf = 0.5 * (y_mat + 1.0)
    assert np.isclose(compute_centered_kta(k_perf, y), 1.0, atol=1e-12)
    assert compute_kta(k_perf, y) > 0.70

    # Identity matrix: off-diagonal strictly 0, erank = n.
    k_id = np.eye(4, dtype=np.float64)
    off_mean, off_var = compute_offdiag_stats(k_id)
    assert off_mean == 0.0
    assert off_var == 0.0
    erank_id, ratio_id = compute_gram_effective_rank(k_id)
    assert np.isclose(erank_id, 4.0, atol=1e-12)
    assert np.isclose(ratio_id, 1.0, atol=1e-12)

    # All-ones matrix: rank 1 -> erank = 1.
    k_one = np.ones((4, 4), dtype=np.float64)
    erank_one, ratio_one = compute_gram_effective_rank(k_one)
    assert np.isclose(erank_one, 1.0, atol=1e-12)
    assert np.isclose(ratio_one, 0.25, atol=1e-12)
    assert np.isclose(compute_centered_kta(k_one, y), 0.0, atol=1e-12)


@pytest.mark.parametrize("d_model", [4, 8])
def test_circuit_descriptors_cover_all_12_models_and_separate_topologies(d_model: int) -> None:
    cat = load_quantum_catalog(QCATALOG_PATH)
    assert len(cat.models) == 12

    descs = {m.config_id: extract_circuit_descriptors(m, d_model) for m in cat.models}
    for cid, d in descs.items():
        # Exact parameter decomposition sum.
        assert (
            d["n_trainable_params_total"]
            == d["n_ansatz_params"] + d["n_encoding_params"] + d["n_classical_readout_params"]
        ), cid
        assert d["total_depth"] > 0
        assert 0.0 <= d["two_qubit_gate_ratio"] <= 1.0

    # Product/angle_ry ablation models must have strictly 0 two-qubit gates.
    for cid in ("fqk_angle_ry", "pqk_angle_ry", "vqc_std_angle_prod", "vqc_reup_ry_prod"):
        assert descs[cid]["total_2q_gates"] == 0
        assert descs[cid]["has_entanglement"] == 0

    # MottonenStatePreparation MUST produce non-zero encoding 2Q gates.
    for cid in ("fqk_amplitude", "pqk_amplitude", "vqc_std_amp_he"):
        assert descs[cid]["encoding_2q_gates"] > 0
        assert descs[cid]["encoding_entanglement_topology"] == "generic_state_prep"

    # vqc_std_amp_he must separate generic_state_prep (encoding) vs linear (ansatz).
    amp_vqc = descs["vqc_std_amp_he"]
    assert amp_vqc["encoding_entanglement_topology"] == "generic_state_prep"
    assert amp_vqc["ansatz_entanglement_topology"] == "linear"
    assert amp_vqc["ansatz_2q_gates"] > 0
    assert amp_vqc["n_classical_readout_params"] == 2
    assert amp_vqc["n_encoding_params"] == 0

    # Re-uploading VQCs have trainable encoding parameters equal to n_layers * n_qubits.
    reup = descs["vqc_reup_ry_strong"]
    assert reup["uses_reuploading"] == 1
    assert reup["n_encoding_params"] == 3 * d_model
    assert reup["ansatz_entanglement_topology"] == "ring"


@pytest.mark.parametrize("use_mottonen", [False, True])
def test_vqc_std_amp_he_gradients_match_finite_differences(use_mottonen: bool) -> None:
    """Explicit integration test verifying vqc_std_amp_he gradients in default.qubit+torch."""
    cat = load_quantum_catalog(QCATALOG_PATH)
    cfg = next(m for m in cat.models if m.config_id == "vqc_std_amp_he")
    n_qubits = 3  # d_model = 4
    qnode = build_vqc_qnode(cfg, n_qubits, use_mottonen=use_mottonen)

    x_np = np.array([0.3, -0.4, 0.2, 0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x_np = x_np / np.linalg.norm(x_np)
    x_t = torch.tensor(x_np, dtype=torch.float64)
    th_base = np.linspace(-0.35, 0.35, num=2 * 3 * 2, dtype=np.float64).reshape(2, 3, 2)
    theta_t = torch.tensor(th_base, dtype=torch.float64, requires_grad=True)

    val = qnode(x_t, theta_t)
    val.backward()
    grad_auto = theta_t.grad.detach().numpy().copy()

    eps = 1e-6
    grad_fd = np.zeros_like(grad_auto)
    for idx in np.ndindex(th_base.shape):
        tp = th_base.copy()
        tp[idx] += eps
        tm = th_base.copy()
        tm[idx] -= eps
        vp = float(qnode(x_t, torch.tensor(tp, dtype=torch.float64)).item())
        vm = float(qnode(x_t, torch.tensor(tm, dtype=torch.float64)).item())
        grad_fd[idx] = (vp - vm) / (2.0 * eps)

    assert np.all(np.isfinite(grad_auto))
    assert float(np.linalg.norm(grad_auto)) > 1e-3
    np.testing.assert_allclose(grad_auto, grad_fd, atol=1e-7, rtol=1e-7)
