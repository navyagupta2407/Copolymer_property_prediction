"""
plot_latin_square_separate_figures.py
=====================================
Generates publication-quality separate figures for:
1. figures/fig_latin_square_geometric_stress.png
   - 4-Fold Latin Square Rotation under Geometric Stress (S1 IID, S2 Core-to-Tail, S3 One-Sided, S4 Equimolar Gap)
2. figures/fig_latin_square_random_split.png
   - 4-Fold Latin Square Rotation under Pure Random Splitting (C1, C2, C3, C4 Control Suites)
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
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": ":",
})

def main():
    base_dir = Path("C:/Projects/copolymers")
    strat_dir = base_dir / "stratified_data"
    fig_dir = base_dir / "figures"
    artifact_dir = Path("C:/Users/Suhani  Sharma/.gemini/antigravity/brain/0aaa58ee-b8b7-4d1e-8c73-49057c7aa822")
    fig_dir.mkdir(parents=True, exist_ok=True)

    geom_df = pd.read_csv(strat_dir / "latin_square_4x4_master_results.csv")
    rand_df = pd.read_csv(strat_dir / "latin_square_4x4_random_results.csv")

    # Order models by Random Mean RMSE
    ordered_models = rand_df["Paradigm"].tolist()
    x = np.arange(len(ordered_models))
    w = 0.18
    x_labels = [m.replace(" (", "\n(").replace(" + ", "\n+ ") for m in ordered_models]

    # =========================================================================
    # FIGURE 1: GEOMETRIC STRESS LATIN SQUARE
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(14.5, 6.8), dpi=300)
    fig1.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18)

    c_s1, c_s2, c_s3, c_s4 = "#264653", "#2A9D8F", "#E76F51", "#E9C46A"
    geom_map = geom_df.set_index("Paradigm")
    g_r1 = [geom_map.loc[m, "R1_RMSE (K)"] for m in ordered_models]
    g_r2 = [geom_map.loc[m, "R2_RMSE (K)"] for m in ordered_models]
    g_r3 = [geom_map.loc[m, "R3_RMSE (K)"] for m in ordered_models]
    g_r4 = [geom_map.loc[m, "R4_RMSE (K)"] for m in ordered_models]

    ax1.bar(x - 1.5 * w, g_r1, w, label="S1: IID Random (All 85 Pairs)", color=c_s1, edgecolor="black", lw=0.8)
    ax1.bar(x - 0.5 * w, g_r2, w, label="S2: Core-to-Tail Extrap (All 85 Pairs)", color=c_s2, edgecolor="black", lw=0.8)
    ax1.bar(x + 0.5 * w, g_r3, w, label="S3: One-Sided Extrap f > 0.5 (All 85 Pairs)", color=c_s3, edgecolor="black", lw=0.8)
    ax1.bar(x + 1.5 * w, g_r4, w, label="S4: Equimolar Gap Interp (All 85 Pairs)", color=c_s4, edgecolor="black", lw=0.8)

    for i, m in enumerate(ordered_models):
        m_val = geom_map.loc[m, "Mean_RMSE (K)"]
        std_val = geom_map.loc[m, "Std_RMSE (K)"]
        max_b = max([g_r1[i], g_r2[i], g_r3[i], g_r4[i]])
        ax1.scatter(x[i], max_b + 1.2, marker="D", color="darkred", s=36, zorder=5)
        ax1.text(x[i], max_b + 1.8, f"{m_val:.1f}±{std_val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="darkred")

    xgb_idx = ordered_models.index("XGBoost (Tuned)")
    ax1.annotate(
        "Tree Extrapolation Spike on S3:\nXGBoost 20.2 K, RF 21.8 K\n(G-T degrades to 4.5 K)",
        xy=(xgb_idx + 0.5 * w, g_r3[xgb_idx]),
        xytext=(xgb_idx - 1.25, 23.8),
        arrowprops=dict(facecolor="darkred", arrowstyle="->", lw=1.2),
        fontsize=9.2, fontweight="bold", color="darkred",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff2f2", edgecolor="darkred", lw=0.9)
    )

    ax1.set_ylabel("Test RMSE (K)", fontsize=12, fontweight="bold")
    ax1.set_title(
        "Geometric Stress 4×4 Latin Square Rotational Benchmark across All 85 Monomer Pairs\n"
        "(Splits Constrained by Composition Geometry: Tails vs. Core vs. One-Sided | N=170 Points per Suite)",
        fontsize=12.5, fontweight="bold", pad=12
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=14, ha="right", fontsize=9.8, fontweight="medium")
    ax1.set_ylim(0, 36.5)
    ax1.legend(ncol=4, loc="upper left", framealpha=0.95, fontsize=9.2)
    ax1.grid(True, linestyle=":", alpha=0.5, axis="y")

    fig1_file = fig_dir / "fig_latin_square_geometric_stress.png"
    plt.savefig(fig1_file, dpi=300)
    plt.close(fig1)
    shutil.copy(fig1_file, artifact_dir / "fig_latin_square_geometric_stress.png")
    shutil.copy(fig1_file, fig_dir / "manuscript/fig04_latin_square_benchmark_master_summary.png")
    print(f"Saved: {fig1_file}")

    # =========================================================================
    # FIGURE 2: PURE RANDOM SPLITTING LATIN SQUARE
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(14.5, 6.8), dpi=300)
    fig2.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18)

    # Use the unified manuscript theme palette for consistency
    c_c1, c_c2, c_c3, c_c4 = "#264653", "#2A9D8F", "#E76F51", "#E9C46A"
    rand_map = rand_df.set_index("Paradigm")
    r_c1 = [rand_map.loc[m, "C1_RMSE (K)"] for m in ordered_models]
    r_c2 = [rand_map.loc[m, "C2_RMSE (K)"] for m in ordered_models]
    r_c3 = [rand_map.loc[m, "C3_RMSE (K)"] for m in ordered_models]
    r_c4 = [rand_map.loc[m, "C4_RMSE (K)"] for m in ordered_models]

    ax2.bar(x - 1.5 * w, r_c1, w, label="C1: Random Control Suite 1 (All 85 Pairs)", color=c_c1, edgecolor="black", lw=0.8)
    ax2.bar(x - 0.5 * w, r_c2, w, label="C2: Random Control Suite 2 (All 85 Pairs)", color=c_c2, edgecolor="black", lw=0.8)
    ax2.bar(x + 0.5 * w, r_c3, w, label="C3: Random Control Suite 3 (All 85 Pairs)", color=c_c3, edgecolor="black", lw=0.8)
    ax2.bar(x + 1.5 * w, r_c4, w, label="C4: Random Control Suite 4 (All 85 Pairs)", color=c_c4, edgecolor="black", lw=0.8)

    for i, m in enumerate(ordered_models):
        m_val = rand_map.loc[m, "Mean_RMSE (K)"]
        std_val = rand_map.loc[m, "Std_RMSE (K)"]
        max_b = max([r_c1[i], r_c2[i], r_c3[i], r_c4[i]])
        ax2.scatter(x[i], max_b + 1.2, marker="D", color="darkred", s=36, zorder=5)
        ax2.text(x[i], max_b + 1.8, f"{m_val:.1f}±{std_val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="darkred")

    # Clean annotation placed in the open space above Fox/Linear, avoiding Concatenation MLP
    ax2.annotate(
        "Pure Random Parity:\nTree models maintain flat error across all suites (~15-17 K);\nNo extrapolation collapse on Suite 3!",
        xy=(xgb_idx + 0.5 * w, r_c3[xgb_idx]),
        xytext=(xgb_idx - 2.8, 22.5),
        arrowprops=dict(facecolor="#264653", arrowstyle="->", lw=1.2),
        fontsize=9.2, fontweight="bold", color="#264653",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f4ff", edgecolor="#264653", lw=0.9)
    )

    ax2.set_ylabel("Test RMSE (K)", fontsize=12, fontweight="bold")
    ax2.set_title(
        "Pure Random Splitting 4×4 Latin Square Rotational Benchmark across All 85 Monomer Pairs\n"
        "(Uniform 2-Train : 2-Test per Pair, Counterfactual Control without Composition Stress | N=170 Points per Suite)",
        fontsize=12.5, fontweight="bold", pad=12
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, rotation=14, ha="right", fontsize=9.8, fontweight="medium")
    ax2.set_ylim(0, 36.5)
    ax2.legend(ncol=4, loc="upper left", framealpha=0.95, fontsize=9.2)
    ax2.grid(True, linestyle=":", alpha=0.5, axis="y")

    fig2_file = fig_dir / "fig_latin_square_random_split.png"
    plt.savefig(fig2_file, dpi=300)
    plt.close(fig2)
    shutil.copy(fig2_file, artifact_dir / "fig_latin_square_random_split.png")
    shutil.copy(fig2_file, fig_dir / "manuscript/fig04b_latin_square_random_split_control.png")
    print(f"Saved: {fig2_file}")

if __name__ == "__main__":
    main()
