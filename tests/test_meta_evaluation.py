"""Offline unit and smoke tests for Phase 3 meta-learning and ranking evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qml_model_selection.meta_learning.baselines import (
    evaluate_oracle,
    evaluate_random_analytical,
    predict_single_best_solver,
)
from qml_model_selection.meta_learning.dataset_builder import (
    build_design_matrices,
)
from qml_model_selection.meta_learning.evaluation import (
    compute_dataset_ranking_metrics,
    holm_bonferroni_adjust,
    rank_configurations,
)
from qml_model_selection.meta_learning.recommenders import (
    build_ridge_interaction_matrix,
    run_nested_group_cv,
)


def _toy_quantum_df() -> pd.DataFrame:
    configs = [
        (
            "cfg_b", "fqk", "angle_ry", "none", "none", 1, 0, 0, 0,
            4, 1.0, 1, 0, 0, 0, 0, 1, 4, 0, 0, 0, 0, 1, 4, 0, 0.0,
        ),
        (
            "cfg_a", "pqk", "angle_ry", "none", "none", 1, 1, 0, 0,
            4, 1.0, 1, 0, 0, 0, 0, 1, 4, 0, 0, 0, 0, 1, 4, 0, 0.0,
        ),
        (
            "cfg_c", "fqk", "zz_iqp", "ring", "none", 1, 0, 0, 1,
            4, 1.0, 1, 0, 0, 0, 0, 6, 12, 8, 0, 0, 0, 6, 12, 8, 0.4,
        ),
        (
            "cfg_d", "vqc_std", "angle_ry", "none", "linear", 0, 0, 0, 1,
            4, 1.0, 1, 16, 0, 2, 18, 1, 4, 0, 8, 16, 6, 9, 20, 6, 0.23,
        ),
    ]
    cols = [
        "config_id",
        "paradigm",
        "encoding_family",
        "encoding_entanglement_topology",
        "ansatz_entanglement_topology",
        "is_kernel",
        "is_projected_kernel",
        "uses_reuploading",
        "has_entanglement",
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
    ]
    rng = np.random.default_rng(123)
    rows = []
    for fam_idx in range(6):
        fam_id = f"F{fam_idx + 1:02d}"
        m1 = float(fam_idx) * 0.5
        m2 = float(rng.normal())
        for ds_sub in range(2):
            ds_id = f"{fam_id}__P{ds_sub}"
            for c_idx, tup in enumerate(configs):
                # Predictable signal linking m1 to cfg_a/cfg_c.
                auc = 0.70 + 0.04 * (fam_idx if c_idx in {0, 1} else (5 - fam_idx))
                row = dict(zip(cols, tup, strict=True))
                row.update(
                    {
                        "dataset_id": ds_id,
                        "subsample_variant_id": "full",
                        "family_id": fam_id,
                        "external_origin_type": "synthetic",
                        "n_features_target": 4,
                        "roc_auc_mean": float(auc),
                        "m1": m1 + 0.05 * ds_sub,
                        "m2": m2 + 0.1 * ds_sub,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def test_physical_tie_breaker_order() -> None:
    df = _toy_quantum_df().iloc[:4].copy()
    # Exact tie on all 4 configs -> order by (total_2q_gates, total_depth, config_id).
    ranked = rank_configurations(df, np.array([0.8, 0.8, 0.8, 0.8]))
    assert ranked["config_id"].tolist() == ["cfg_a", "cfg_b", "cfg_d", "cfg_c"]


def test_regret_norm_regret_and_hit_at_k_formulas() -> None:
    df = _toy_quantum_df().iloc[:4].copy()
    df["roc_auc_mean"] = [0.90, 0.895, 0.80, 0.70]
    # Recommend cfg_c (0.80) first; cfg_a (0.895) is within eps=0.01 of oracle (0.90).
    m = compute_dataset_ranking_metrics(df, np.array([0.1, 0.2, 0.9, 0.3]), hit_epsilon=0.01)
    assert abs(m["regret"] - 0.10) < 1e-12
    assert abs(m["norm_regret"] - 0.50) < 1e-12
    assert m["hit_at_1_eps"] == 0.0
    assert m["hit_at_3_eps"] == 1.0

    # Degenerate constant target -> NormRegret == 0.0.
    df_flat = df.copy()
    df_flat["roc_auc_mean"] = 0.75
    m_flat = compute_dataset_ranking_metrics(df_flat, np.array([0.1, 0.2, 0.3, 0.4]))
    assert m_flat["norm_regret"] == 0.0
    assert m_flat["regret"] == 0.0


def test_random_baseline_analytical_expectation() -> None:
    df = _toy_quantum_df().iloc[:4].copy()
    df["roc_auc_mean"] = [0.90, 0.895, 0.80, 0.605]  # mean = 0.80, h=2 within eps=0.01
    rnd = evaluate_random_analytical(df, hit_epsilon=0.01)
    assert abs(float(rnd["regret"].iloc[0]) - 0.10) < 1e-12
    assert abs(float(rnd["hit_at_1_eps"].iloc[0]) - 0.50) < 1e-12
    # M=4, h=2 -> C(M-h, 3) = C(2, 3) = 0 -> Hit@3 = 1.0
    assert float(rnd["hit_at_3_eps"].iloc[0]) == 1.0
    assert float(rnd["kendall_tau"].iloc[0]) == 0.0
    orc = evaluate_oracle(df, hit_epsilon=0.01)
    assert float(orc["regret"].iloc[0]) == 0.0


def test_holm_bonferroni_adjustment() -> None:
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    # sorted: (0.01 * 4 = 0.04), (0.03 * 3 = 0.09), (0.04 * 2 = 0.08 -> 0.09), (0.20 * 1 = 0.20)
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_ablation_feature_dimensions_and_ridge_interactions() -> None:
    df = _toy_quantum_df()
    tr = df[df["family_id"] != "F06"].reset_index(drop=True)
    te = df[df["family_id"] == "F06"].reset_index(drop=True)
    all_cids = sorted(df["config_id"].unique().tolist())

    x1_tr, x1_te, m1, c1_cat, c1_num = build_design_matrices(
        tr, te, ["m1", "m2"], ablation="ablation_1", all_config_ids=all_cids
    )
    assert len(m1) == 2 and len(c1_cat) == 4 and len(c1_num) == 0
    assert x1_tr.shape[1] == 6 and x1_te.shape[1] == 6

    x2_tr, _, m2, c2_cat, c2_num = build_design_matrices(
        tr, te, ["m1", "m2"], ablation="ablation_2", all_config_ids=all_cids
    )
    assert len(m2) == 2 and len(c2_cat) == 17 and len(c2_num) == 0
    assert x2_tr.shape[1] == 19

    x3_tr, x3_te, m3, c3_cat, c3_num = build_design_matrices(
        tr, te, ["m1", "m2"], ablation="ablation_3", all_config_ids=all_cids
    )
    assert len(m3) == 2 and len(c3_cat) == 17 and len(c3_num) == 17
    assert x3_tr.shape[1] == 36

    r_tr, r_te = build_ridge_interaction_matrix(x3_tr, x3_te, m3, c3_cat, c3_num)
    # m(2) + c(34) + m*c(68) = 104
    assert r_tr.shape[1] == 104 and r_te.shape[1] == 104
    assert np.all(np.isfinite(r_tr)) and np.all(np.isfinite(r_te))


def test_group_lofo_integrity_and_meta_pipeline_smoke() -> None:
    df = _toy_quantum_df()
    all_cids = sorted(df["config_id"].unique().tolist())

    # SingleBestSolver smoke
    tr = df[df["family_id"] != "F06"].reset_index(drop=True)
    te = df[df["family_id"] == "F06"].reset_index(drop=True)
    sbs_preds = predict_single_best_solver(tr, te)
    assert len(sbs_preds) == len(te)

    # Ridge LOFO-CV smoke (6 families, zero leakage across families)
    ds_df, params_by_fam = run_nested_group_cv(
        df,
        ["m1", "m2"],
        regressor_name="ridge",
        ablation="ablation_3",
        all_config_ids=all_cids,
        n_inner_splits=3,
        hit_epsilon=0.01,
        master_seed=42,
        workers=1,
        tag="lofo_test",
    )
    assert len(ds_df) == 12
    assert set(params_by_fam.keys()) == {f"F{i:02d}" for i in range(1, 7)}
    assert np.all(np.isfinite(ds_df["regret"].to_numpy()))
    assert (ds_df["regret"] >= 0.0).all()


def test_ridge_svd_matches_sklearn_ridge() -> None:
    from sklearn.linear_model import Ridge

    from qml_model_selection.meta_learning.recommenders import (
        RIDGE_ALPHAS,
        _ridge_svd_predict_alphas,
    )

    rng = np.random.default_rng(9)
    for n, p in ((80, 12), (20, 60)):
        x_tr = rng.normal(size=(n, p))
        y_tr = rng.normal(size=n)
        x_te = rng.normal(size=(10, p))
        svd_preds = _ridge_svd_predict_alphas(x_tr, y_tr, x_te, RIDGE_ALPHAS)
        for alpha in RIDGE_ALPHAS:
            sk_pred = Ridge(alpha=float(alpha)).fit(x_tr, y_tr).predict(x_te)
            assert np.allclose(svd_preds[float(alpha)], sk_pred, atol=1e-10, rtol=1e-10)


def test_hist_gbr_staged_predict_matches_max_iter_100() -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(11)
    x_tr = rng.normal(size=(120, 8))
    y_tr = x_tr[:, 0] - 0.5 * x_tr[:, 1] + rng.normal(scale=0.1, size=120)
    x_te = rng.normal(size=(20, 8))

    kw = dict(
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    m200 = HistGradientBoostingRegressor(max_iter=200, **kw).fit(x_tr, y_tr)
    m100 = HistGradientBoostingRegressor(max_iter=100, **kw).fit(x_tr, y_tr)
    staged_100 = next(
        p for i, p in enumerate(m200.staged_predict(x_te)) if i == 99
    )
    assert np.allclose(staged_100, m100.predict(x_te), atol=1e-12, rtol=1e-12)
