"""
plot_separated_error_distribution_figures.py
============================================
Separates the oversized combined fig06 into two standalone, publication-grade figures:
1. figures/manuscript/fig06a_latin_square_error_cdf.png
   - Empirical Cumulative Error Distribution (CDF) across all 85 monomer pairs (N=680 evaluations)
2. figures/manuscript/fig06b_latin_square_regime_boxplots.png
   - Regime-Specific Absolute Error Boxplots (Median & Interquartile Range across R1, R2, R3, R4)

Both figures use the cleaned model roster (no tree rescues, includes BigSMILES LM)
from the canonical latin_square_4x4_full_predictions.csv.
"""

import os
import shutil
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_copolymers")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13.5,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": ":",
})

def main():
    base_dir = Path("C:/Projects/copolymers")
    strat_dir = base_dir / "stratified_data"
    fig_dir = base_dir / "figures/manuscript"
    artifact_dir = Path("C:/Users/Suhani  Sharma/.gemini/antigravity/brain/0aaa58ee-b8b7-4d1e-8c73-49057c7aa822")
    fig_dir.mkdir(parents=True, exist_ok=True)

    preds_file = strat_dir / "latin_square_4x4_full_predictions.csv"
    df_preds = pd.read_csv(preds_file)

    # Color palette and styling for the 9 canonical paradigms
    model_styles = {
        "Thermodynamic Hybrid (S1)": {"color": "#1D3557", "ls": "-", "lw": 2.2, "label": "Thermodynamic Hybrid (S1)"},
        "LatentConvex (S2 Geodesic)": {"color": "#457B9D", "ls": "-", "lw": 2.0, "label": "LatentConvex (S2 Geodesic)"},
        "Gordon-Taylor (1-param/pair)": {"color": "#E63946", "ls": "--", "lw": 2.0, "label": "Gordon-Taylor (1-param/pair)"},
        "Fox (0-param)": {"color": "#D4A373", "ls": ":", "lw": 1.8, "label": "Fox (0-param)"},
        "Linear (0-param)": {"color": "#8D99AE", "ls": ":", "lw": 1.8, "label": "Linear (0-param)"},
        "XGBoost (Tuned)": {"color": "#9B5DE5", "ls": "-.", "lw": 2.0, "label": "XGBoost (Tuned)"},
        "Random Forest (Tuned)": {"color": "#F15BB5", "ls": "-.", "lw": 2.0, "label": "Random Forest (Tuned)"},
        "Concatenation MLP": {"color": "#D00000", "ls": "-", "lw": 2.0, "label": "Concatenation MLP"},
        "BigSMILES LM (ChemBERTa)": {"color": "#FB5607", "ls": "--", "lw": 1.8, "label": "BigSMILES LM (ChemBERTa)"},
    }

    # =========================================================================
    # FIGURE 1: EMPIRICAL CUMULATIVE ERROR DISTRIBUTION (CDF)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(9.2, 7.2), dpi=300)
    fig1.subplots_adjust(left=0.10, right=0.96, top=0.90, bottom=0.11)

    max_err_display = 25.0
    eval_grid = np.linspace(0, max_err_display, 500)

    for m_name, style in model_styles.items():
        col = f"pred_{m_name}"
        if col in df_preds.columns:
            abs_err = np.abs(df_preds[col] - df_preds["Tg_actual"]).values
            cdf = np.array([np.mean(abs_err <= th) * 100.0 for th in eval_grid])
            ax1.plot(eval_grid, cdf, color=style["color"], linestyle=style["ls"], linewidth=style["lw"], label=style["label"])

    # Reference threshold lines
    ax1.axvline(3.0, color="gray", linestyle=":", linewidth=1.3, alpha=0.85)
    ax1.text(3.1, 12, "3 K (Instrument Repeatability)", fontsize=8.5, color="#555", rotation=90, va="bottom")

    ax1.axvline(5.0, color="black", linestyle="--", linewidth=1.4, alpha=0.9)
    ax1.text(5.1, 12, "5 K (DSC Experimental Error)", fontsize=9.0, fontweight="bold", color="black", rotation=90, va="bottom")

    ax1.axvline(10.0, color="gray", linestyle=":", linewidth=1.3, alpha=0.85)
    ax1.text(10.1, 12, "10 K (Screening Limit)", fontsize=8.5, color="#555", rotation=90, va="bottom")

    ax1.set_xlim(0, max_err_display)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel(r"Absolute Error $|T_{g,\mathrm{pred}} - T_{g,\mathrm{actual}}|$ (K)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Cumulative Percentage of Predictions (%)", fontsize=11.5, fontweight="bold")
    ax1.set_title(
        "Empirical Cumulative Error Distribution (Full 85-Pair Latin Square, N=680 Evaluations)\n"
        "Thermodynamic Hybrid Achieves Highest Accuracy Density Below the 5 K DSC Error Threshold",
        fontsize=11.5, fontweight="bold", pad=12
    )
    ax1.legend(loc="lower right", framealpha=0.95, fontsize=9.2)
    ax1.grid(True, linestyle=":", alpha=0.5)

    fig1_file = fig_dir / "fig06a_latin_square_error_cdf.png"
    plt.savefig(fig1_file, dpi=300)
    plt.close(fig1)
    shutil.copy(fig1_file, artifact_dir / "fig06a_latin_square_error_cdf.png")
    print(f"Saved: {fig1_file}")

    # =========================================================================
    # FIGURE 2: REGIME-SPECIFIC ERROR BOXPLOTS
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    fig2.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.12)

    regimes = ["R1", "R2", "R3", "R4"]
    regime_labels = [
        "R1: IID Random\n(N=170)",
        "R2: Core-to-Tail Extrap\n(N=170)",
        "R3: One-Sided Extrap\n(N=170)",
        "R4: Equimolar Gap Interp\n(N=170)"
    ]

    # Select representative paradigms spanning physics, inductive bias, trees, and unconstrained DL
    box_paradigms = [
        "Thermodynamic Hybrid (S1)",
        "Gordon-Taylor (1-param/pair)",
        "LatentConvex (S2 Geodesic)",
        "XGBoost (Tuned)",
        "Random Forest (Tuned)",
        "Concatenation MLP",
        "BigSMILES LM (ChemBERTa)",
    ]

    box_colors = [
        "#1D3557",  # Thermo
        "#E63946",  # Gordon-Taylor
        "#457B9D",  # LatentConvex
        "#9B5DE5",  # XGBoost
        "#F15BB5",  # Random Forest
        "#D00000",  # Concatenation MLP
        "#FB5607",  # BigSMILES LM
    ]

    n_models = len(box_paradigms)
    width = 0.11
    offsets = np.linspace(- (n_models - 1) * width / 2.0, (n_models - 1) * width / 2.0, n_models)

    for m_idx, m_name in enumerate(box_paradigms):
        col = f"pred_{m_name}"
        data_by_regime = []
        for r in regimes:
            sub = df_preds[df_preds["regime"] == r]
            abs_err = np.abs(sub[col] - sub["Tg_actual"]).values
            data_by_regime.append(abs_err)

        positions = np.arange(len(regimes)) + offsets[m_idx]
        bp = ax2.boxplot(
            data_by_regime,
            positions=positions,
            widths=width * 0.88,
            patch_artist=True,
            showfliers=False,  # Clean presentation focusing on IQR and whiskers
            whis=(5, 95),      # 5th to 95th percentiles
            boxprops=dict(facecolor=box_colors[m_idx], color="black", alpha=0.82, lw=0.9),
            medianprops=dict(color="black", lw=1.6),
            whiskerprops=dict(color="black", lw=1.0),
            capprops=dict(color="black", lw=1.0),
        )
        # Dummy plot for legend
        ax2.plot([], [], color=box_colors[m_idx], lw=7, label=m_name)

    # Adjust plot limits and clean annotation placements
    ax2.set_xticks(np.arange(len(regimes)))
    ax2.set_xticklabels(regime_labels, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel(r"Absolute Error $|T_{g,\mathrm{pred}} - T_{g,\mathrm{actual}}|$ (K)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, 40)
    ax2.set_title(
        "Regime-Specific Absolute Error Distributions (Median & 5th–95th Percentile Range)\n"
        "Demonstrating Catastrophic Tail Risk in Empirical Models vs. Thermodynamic Regularization Immunity",
        fontsize=11.5, fontweight="bold", pad=12
    )

    # Clean annotation for R3 Blowout placed in the clear upper right
    ax2.annotate(
        "Extrapolation Failure on R3:\nTree models & Concatenation MLP\nIQR & 95th percentile spike severely",
        xy=(2.0 + offsets[3], 22.5),
        xytext=(2.55, 34.0),
        arrowprops=dict(facecolor="darkred", arrowstyle="->", lw=1.2),
        fontsize=9.0, fontweight="bold", color="darkred",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff2f2", edgecolor="darkred", lw=0.9)
    )

    # Clean annotation for Thermodynamic Invariance placed in the clear middle region
    ax2.annotate(
        "Thermodynamic Invariance:\nPhysics models maintain tight IQR (<4 K)\nacross all regimes without degradation",
        xy=(2.0 + offsets[0], 4.2),
        xytext=(0.75, 12.0),
        arrowprops=dict(facecolor="#1D3557", arrowstyle="->", lw=1.2),
        fontsize=9.0, fontweight="bold", color="#1D3557",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f4ff", edgecolor="#1D3557", lw=0.9)
    )

    ax2.legend(loc="upper left", framealpha=0.95, ncol=3, fontsize=8.8)
    ax2.grid(True, linestyle=":", alpha=0.5, axis="y")

    fig2_file = fig_dir / "fig06b_latin_square_regime_boxplots.png"
    plt.savefig(fig2_file, dpi=300)
    plt.close(fig2)
    shutil.copy(fig2_file, artifact_dir / "fig06b_latin_square_regime_boxplots.png")
    print(f"Saved: {fig2_file}")

if __name__ == "__main__":
    main()
