"""Clean, publication-ready Portuguese figures for docs/figures/ (200 DPI PNG)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qml_msl_mpl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from qml_model_selection.meta_learning.evaluation import family_bootstrap_ci  # noqa: E402

# Colorblind-safe Okabe-Ito inspired palette.
PARADIGM_COLORS = {
    "fqk": "#0072B2",
    "pqk": "#009E73",
    "vqc_std": "#E69F00",
    "vqc_reup": "#D55E00",
    "classical": "#5A6577",
}
PARADIGM_LABELS = {
    "fqk": "Kernel FQK",
    "pqk": "Kernel PQK (1-RDM)",
    "vqc_std": "VQC Padrão",
    "vqc_reup": "VQC Re-uploading",
    "classical": "Baseline Clássico",
}
FAMILY_SHORT = {
    "F01": "F01 Linear",
    "F02": "F02 Blobs",
    "F03": "F03 Moons",
    "F04": "F04 Shells",
    "F05": "F05 Spirals",
    "F06": "F06 XOR",
    "F07": "F07 Checker",
    "F08": "F08 Parity",
    "F09": "F09 Sinusoid",
    "F10": "F10 Low-Rank",
    "F11": "F11 Aniso.",
    "F12": "F12 Sparse",
}


def _paradigm_of(config_id: str) -> str:
    if config_id.startswith("fqk_"):
        return "fqk"
    if config_id.startswith("pqk_"):
        return "pqk"
    if config_id.startswith("vqc_std_"):
        return "vqc_std"
    if config_id.startswith("vqc_reup_"):
        return "vqc_reup"
    return "classical"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#EAEAEA",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
        }
    )


def _fig1_model_comparison(
    syn_summary: pd.DataFrame, ext_prim: pd.DataFrame, out_path: Path
) -> None:
    syn_m = syn_summary.groupby("config_id")["roc_auc_mean"].mean()
    ext_m = ext_prim.groupby("config_id")["roc_auc_mean"].mean()
    order = syn_m.sort_values(ascending=True).index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)
    y_pos = np.arange(len(order))
    colors = [PARADIGM_COLORS[_paradigm_of(c)] for c in order]

    for ax, series, title, xlim in (
        (axes[0], syn_m, "Sintéticos (84 datasets)", (0.65, 0.96)),
        (axes[1], ext_m, "Externos Reais (12 datasets)", (0.75, 0.96)),
    ):
        vals = [float(series[c]) for c in order]
        bars = ax.barh(y_pos, vals, color=colors, height=0.70, edgecolor="white", linewidth=0.5)
        ax.set_title(title, pad=8)
        ax.set_xlabel("ROC-AUC médio")
        ax.set_xlim(*xlim)
        ax.grid(axis="y", visible=False)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                v + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}",
                va="center",
                fontsize=8,
            )

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(order, fontsize=8.8)

    handles = [
        Patch(facecolor=PARADIGM_COLORS[k], label=PARADIGM_LABELS[k])
        for k in ("pqk", "fqk", "vqc_reup", "vqc_std", "classical")
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=8.5,
    )
    fig.suptitle(
        "Desempenho Médio por Modelo (ROC-AUC) — Sintéticos vs. Externos Reais",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fig2_family_heatmap(syn_summary: pd.DataFrame, out_path: Path) -> None:
    q_df = syn_summary[~syn_summary["config_id"].str.startswith("classical_")].copy()
    piv = q_df.pivot_table(
        index="family_id", columns="config_id", values="roc_auc_mean", aggfunc="mean"
    )
    col_order = [
        "pqk_angle_ry",
        "fqk_angle_ry",
        "fqk_amplitude",
        "pqk_amplitude",
        "fqk_zz_iqp",
        "pqk_zz_iqp",
        "vqc_reup_ry_strong",
        "vqc_reup_ry_he",
        "vqc_reup_ry_prod",
        "vqc_std_angle_he",
        "vqc_std_amp_he",
        "vqc_std_angle_prod",
    ]
    piv = piv.reindex(sorted(piv.index))[col_order]

    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    data = piv.to_numpy(dtype=np.float64)
    im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0.52, vmax=0.97)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if val < 0.77 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.6, color=txt_color)

    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_order, rotation=32, ha="right", fontsize=8.3)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([FAMILY_SHORT.get(f, f) for f in piv.index], fontsize=8.8)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.9)
    cbar.set_label("ROC-AUC médio (7 perfis)")
    ax.set_title(
        "Especialização por Geometria: 12 Famílias Sintéticas × 12 Configurações QML",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fig3_meta_regret_lofo(lofo_df: pd.DataFrame, out_path: Path) -> None:
    sub = lofo_df[lofo_df["ablation"] == "ablation_3"].copy()
    specs = [
        ("hist_gbr", "set_b", "HistGBR (Set B)*", "#0072B2"),
        ("hist_gbr", "set_a", "HistGBR (Set A)", "#2B8CBE"),
        ("hist_gbr", "set_c", "HistGBR (Set C)", "#56A5D6"),
        ("hist_gbr", "set_d", "HistGBR (Set D)", "#7FBEE5"),
        ("rf", "set_b", "RandomForest (Set B)", "#009E73"),
        ("extra_trees", "set_b", "ExtraTrees (Set B)", "#4DB896"),
        ("ridge", "set_b", "Ridge Interações (Set B)", "#E69F00"),
        ("meta_knn", "set_b", "MetaKNN (Set B)", "#CC79A7"),
        ("single_best_solver", "set_b", "SingleBestSolver", "#5A6577"),
        ("random", "set_b", "Random (esperado)", "#999999"),
    ]
    labels, means, err_lo, err_hi, colors = [], [], [], [], []
    for idx, (mname, fs, lbl, col) in enumerate(specs):
        grp = sub[(sub["model_name"] == mname) & (sub["feature_set"] == fs)]
        if grp.empty:
            continue
        fam_vals = grp.groupby("family_id")["regret"].mean().to_numpy(dtype=np.float64)
        mu = float(np.mean(fam_vals))
        lo, hi = family_bootstrap_ci(fam_vals, n_resamples=5000, seed=100 + idx)
        labels.append(lbl)
        means.append(mu)
        err_lo.append(max(0.0, mu - lo))
        err_hi.append(max(0.0, hi - mu))
        colors.append(col)

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, means, color=colors, height=0.66, edgecolor="white", linewidth=0.5)
    ax.errorbar(
        means,
        y,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.2,
        capsize=3,
    )
    sbs_val = means[labels.index("SingleBestSolver")] if "SingleBestSolver" in labels else None
    if sbs_val is not None:
        ax.axvline(sbs_val, color="#5A6577", linestyle="--", linewidth=1.1, alpha=0.8)

    for yi, m, eh in zip(y, means, err_hi, strict=True):
        ax.text(m + eh + 0.002, yi, f"{m:.4f}", va="center", fontsize=8.3)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.9)
    ax.set_xlabel("Recommendation Regret médio em ROC-AUC (menor é melhor; IC 95% por família)")
    ax.set_xlim(0, max(m + eh for m, eh in zip(means, err_hi, strict=True)) * 1.18)
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Validação Fora da Família (LOFO-CV, 12 famílias) — Recomendadores vs. Baselines",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    fig.text(
        0.015,
        0.01,
        "*Modelo primário pré-especificado (H1). "
        "Barras indicam IC 95% por bootstrap de família (n=12).",
        fontsize=7.7,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fig4_ablations_and_zeroshot(
    lofo_df: pd.DataFrame, zs_df: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))

    # Left panel: c_i ablation 0..3 on LOFO-CV (Set B).
    ax = axes[0]
    abls = ["ablation_0", "ablation_1", "ablation_2", "ablation_3"]
    abl_labels = [
        "Abl. 0\n(Multi-Out)",
        "Abl. 1\n(ID one-hot)",
        "Abl. 2\n(c_i cat.)",
        "Abl. 3\n(c_i full)",
    ]
    x = np.arange(len(abls))
    width = 0.34
    for offset, mname, lbl, col in (
        (-width / 2, "hist_gbr", "HistGBR (Set B)", "#0072B2"),
        (width / 2, "ridge", "Ridge Interações (Set B)", "#E69F00"),
    ):
        vals = []
        for abl in abls:
            g = lofo_df[
                (lofo_df["feature_set"] == "set_b")
                & (lofo_df["ablation"] == abl)
                & (lofo_df["model_name"] == mname)
            ]
            vals.append(float(g["regret"].mean()) if not g.empty else 0.0)
        bars = ax.bar(x + offset, vals, width=width, color=col, label=lbl, edgecolor="white")
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.001,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(abl_labels, fontsize=8.3)
    ax.set_ylabel("Recommendation Regret médio (LOFO-CV)")
    ax.set_title("Ablação dos Descritores de Circuito (c_i)", pad=8)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)

    # Right panel: Zero-shot external regret (all 12 vs 11 observational).
    ax2 = axes[1]
    zs_models = [
        ("hist_gbr", "HistGBR"),
        ("ridge", "Ridge"),
        ("rf", "RF"),
        ("meta_knn", "MetaKNN"),
        ("single_best_solver", "SingleBest"),
        ("random", "Random"),
    ]
    x2 = np.arange(len(zs_models))
    vals_12, vals_11 = [], []
    for mname, _ in zs_models:
        g = zs_df[
            (zs_df["feature_set"] == "set_b")
            & (zs_df["ablation"] == "ablation_3")
            & (zs_df["model_name"] == mname)
        ]
        vals_12.append(float(g["regret"].mean()) if not g.empty else 0.0)
        g_obs = g[g["external_origin_type"] == "observational"]
        vals_11.append(float(g_obs["regret"].mean()) if not g_obs.empty else 0.0)

    b1 = ax2.bar(x2 - width / 2, vals_12, width=width, color="#009E73", label="12 externos")
    b2 = ax2.bar(x2 + width / 2, vals_11, width=width, color="#56B4E9", label="11 observacionais")
    for bars, dx in ((b1, -0.02), (b2, 0.02)):
        for b in bars:
            v = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2 + dx,
                v + 0.0012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in zs_models], fontsize=8.3, rotation=15)
    ax2.set_ylabel("Recommendation Regret médio (Zero-Shot)")
    ax2.set_title("Transferência Zero-Shot (Sintético → Externo)", pad=8)
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=8.2)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.18)

    fig.suptitle(
        "Ablação Estrutural (H2) e Generalização Externa Zero-Shot (H5)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fig5_quantum_diagnostics(diag: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Left panel: Kernel off-diagonal variance d=4 vs d=8 (P1 vs P2).
    ax = axes[0]
    krows = diag["h4a_concentration"]["by_kernel"]
    knames = [r["config_id"] for r in krows]
    v4 = [r["var_p1_d4"] for r in krows]
    v8 = [r["var_p2_d8"] for r in krows]
    x = np.arange(len(knames))
    w = 0.35
    b4 = ax.bar(x - w / 2, v4, width=w, color="#0072B2", label="P1 (d = 4)")
    b8 = ax.bar(x + w / 2, v8, width=w, color="#D55E00", label="P2 (d = 8)")
    for i, r in enumerate(krows):
        ratio = r["var_drop_ratio"]
        top = max(v4[i], v8[i])
        ax.text(
            i,
            top + 0.0025,
            f"{ratio:.1f}×",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(knames, rotation=24, ha="right", fontsize=8.1)
    ax.set_ylabel("Variância off-diagonal de K_train")
    ax.set_title("Concentração de Kernel: d = 4 → d = 8", pad=8)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.3)
    ax.set_ylim(0, max(v4 + v8) * 1.22)
    _ = (b4, b8)

    # Right panel: VQC seed variance share (%).
    ax2 = axes[1]
    syn_s = diag["h4b_vqc"]["synthetic_seed_variance_share"]
    ext_s = diag["h4b_vqc"]["external_seed_variance_share"]
    vnames = sorted(syn_s.keys())
    yv = np.arange(len(vnames))
    s_vals = [100.0 * float(syn_s[k]) for k in vnames]
    e_vals = [100.0 * float(ext_s.get(k, 0.0)) for k in vnames]
    h = 0.36
    ax2.barh(yv + h / 2, s_vals, height=h, color="#E69F00", label="Sintéticos (84)")
    ax2.barh(yv - h / 2, e_vals, height=h, color="#009E73", label="Externos (12)")
    for yi, sv, ev in zip(yv, s_vals, e_vals, strict=True):
        ax2.text(sv + 0.8, yi + h / 2, f"{sv:.1f}%", va="center", fontsize=7.4)
        ax2.text(ev + 0.8, yi - h / 2, f"{ev:.1f}%", va="center", fontsize=7.4)
    ax2.set_yticks(yv)
    ax2.set_yticklabels(vnames, fontsize=8.2)
    ax2.set_xlabel("Fração da variância total devida à semente (%)")
    ax2.set_title("Instabilidade de Inicialização em VQCs", pad=8)
    ax2.set_xlim(0, 68)
    ax2.grid(axis="y", visible=False)
    ax2.legend(
        fontsize=8.2,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.18),
    )

    fig.suptitle(
        "Diagnósticos Quânticos: Concentração de Kernels (H4a) e Variância de Sementes (H4b)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fig6_pareto_frontier(
    syn_summary: pd.DataFrame, ext_prim: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))

    for ax, df, title in (
        (axes[0], syn_summary, "Sintéticos (84 datasets)"),
        (axes[1], ext_prim, "Externos Reais (12 datasets)"),
    ):
        q_df = df[~df["config_id"].str.startswith("classical_")].copy()
        agg = (
            q_df.groupby("config_id")
            .agg(
                auc=("roc_auc_mean", "mean"),
                cnot=("total_2q_gates", "mean"),
                paradigm=("paradigm", "first"),
            )
            .reset_index()
        )
        # Pareto frontier (min cnot, max auc).
        s_agg = agg.sort_values(["cnot", "auc"], ascending=[True, False])
        p_cnot, p_auc, best = [], [], -np.inf
        for _, r in s_agg.iterrows():
            if float(r["auc"]) > best + 1e-12:
                best = float(r["auc"])
                p_cnot.append(float(r["cnot"]))
                p_auc.append(float(r["auc"]))
        if len(p_cnot) >= 2:
            ax.plot(
                p_cnot,
                p_auc,
                linestyle="--",
                color="#222222",
                linewidth=1.3,
                alpha=0.8,
                label="Fronteira de Pareto",
            )
        ax.scatter(
            p_cnot,
            p_auc,
            s=190,
            marker="*",
            facecolor="#FFD700",
            edgecolor="#222222",
            linewidth=0.9,
            zorder=6,
        )

        for _, r in agg.iterrows():
            p = str(r["paradigm"])
            ax.scatter(
                float(r["cnot"]),
                float(r["auc"]),
                s=75,
                color=PARADIGM_COLORS[p],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
        # Annotate key models with clean non-overlapping offsets.
        offsets = {
            "pqk_angle_ry": (8, 4),
            "fqk_angle_ry": (7, -9),
            "fqk_amplitude": (6, 4),
            "vqc_reup_ry_strong": (-6, 7),
            "vqc_std_amp_he": (-6, -10),
            "fqk_zz_iqp": (-8, 6),
            "pqk_zz_iqp": (-8, -10),
            "vqc_reup_ry_prod": (7, -3),
        }
        for _, r in agg.iterrows():
            cid = str(r["config_id"])
            if cid in offsets:
                dx, dy = offsets[cid]
                ha = "left" if dx >= 0 else "right"
                ax.annotate(
                    cid,
                    (float(r["cnot"]), float(r["auc"])),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.3,
                    ha=ha,
                    color="#222222",
                )
        ax.set_xlabel("Portas de 2 qubits médias (CNOT)")
        ax.set_ylabel("ROC-AUC médio")
        ax.set_title(title, pad=8)

    handles = [
        Patch(facecolor=PARADIGM_COLORS[k], label=PARADIGM_LABELS[k])
        for k in ("pqk", "fqk", "vqc_reup", "vqc_std")
    ]
    from matplotlib.lines import Line2D

    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#FFD700",
            markeredgecolor="#222222",
            markersize=10,
            label="Ótimo de Pareto",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=8.3,
    )
    fig.suptitle(
        "Fronteira de Pareto: Desempenho (ROC-AUC) vs. Custo de Emaranhamento (CNOTs)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_figures(
    *,
    synthetic_run_dir: Path | str,
    external_run_dir: Path | str,
    meta_results: dict[str, Any],
    meta_output_dir: Path | str,
    figures_dir: Path | str,
) -> list[Path]:
    """Generate all 6 PNG figures in figures_dir and return their paths."""
    _apply_style()
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    syn_summary = pd.read_parquet(Path(synthetic_run_dir) / "summary_results.parquet")
    ext_summary = pd.read_parquet(Path(external_run_dir) / "summary_results.parquet")
    ext_prim = ext_summary[ext_summary["subsample_variant_id"].isin(["full", "primary"])]
    lofo_df = pd.read_parquet(Path(meta_output_dir) / "lofo_per_dataset.parquet")
    zs_df = pd.read_parquet(Path(meta_output_dir) / "zeroshot_per_dataset.parquet")

    outputs = [
        fig_dir / "fig1_model_comparison.png",
        fig_dir / "fig2_family_heatmap.png",
        fig_dir / "fig3_meta_regret_lofo.png",
        fig_dir / "fig4_ablations_and_zeroshot.png",
        fig_dir / "fig5_quantum_diagnostics.png",
        fig_dir / "fig6_pareto_frontier.png",
    ]
    _fig1_model_comparison(syn_summary, ext_prim, outputs[0])
    _fig2_family_heatmap(syn_summary, outputs[1])
    _fig3_meta_regret_lofo(lofo_df, outputs[2])
    _fig4_ablations_and_zeroshot(lofo_df, zs_df, outputs[3])
    _fig5_quantum_diagnostics(meta_results["diagnostics"], outputs[4])
    _fig6_pareto_frontier(syn_summary, ext_prim, outputs[5])
    return outputs
