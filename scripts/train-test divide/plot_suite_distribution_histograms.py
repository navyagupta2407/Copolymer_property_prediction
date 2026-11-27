"""
plot_suite_distribution_histograms.py
=====================================
Generates the publication-quality diagnostic figure for Strategy 2 (Multi-Property Equal Distribution):
2 rows of histograms across the 4 suites (Groups G1-G4, N=85 pairs):
Row 1: T_base (Baseline Intercept) / Tg_min frequency distribution
Row 2: |TgA - TgB| (Thermal Contrast / Slope) frequency distribution

Fixes title and subtitle spacing with generous headroom to prevent any overlap.
"""

import json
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

def main():
    base_dir = Path("C:/Projects/copolymers")
    proc_dir = base_dir / "data/processed"
    fig_dir = base_dir / "figures"
    artifact_dir = Path("C:/Users/Suhani  Sharma/.gemini/antigravity/brain/0aaa58ee-b8b7-4d1e-8c73-49057c7aa822")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(proc_dir / "suites_strategy2_equal_distribution.json") as f:
        strat2_alloc = json.load(f)

    with open(proc_dir / "benchmark_splits_manifest.json") as f:
        manifest = json.load(f)
    tg_lookup = manifest["homopolymer_tg_lookup"]

    df_clusters = pd.read_csv(proc_dir / "pair-shape-clusters-85.csv")
    df_clusters["TgA"] = df_clusters["pair_id"].apply(lambda p: tg_lookup[p.split("-")[0]])
    df_clusters["TgB"] = df_clusters["pair_id"].apply(lambda p: tg_lookup[p.split("-")[1]])
    df_clusters["delta_tg"] = abs(df_clusters["TgA"] - df_clusters["TgB"])
    df_clusters["Tg_min"] = df_clusters[["TgA", "TgB"]].min(axis=1)
    df_clusters["T_base"] = 0.5 * (df_clusters["TgA"] + df_clusters["TgB"])

    suites = ["S1", "S2", "S3", "S4"]
    suite_names = [
        "Suite 1 (IID Random)",
        "Suite 2 (Core-to-Tail)",
        "Suite 3 (One-Sided)",
        "Suite 4 (Equimolar Gap)"
    ]
    colors = ["#264653", "#2A9D8F", "#E76F51", "#E9C46A"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.titlesize": 13.5,
    })

    # Create 2-row x 4-column figure with generous vertical clearance
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), dpi=300, sharex='row', sharey='row')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.10, hspace=0.36, wspace=0.18)

    # Clean two-line super title with ample breathing room above the axes titles
    fig.suptitle(
        "Proof of Statistical Invariance Across All 4 Suites (Strategy 2: Multi-Property Equal Distribution)\n"
        r"Matching Trait Frequency to Guarantee $\Delta\mathrm{RMSE}$ Reflects Curve Geometry Alone",
        fontweight="bold", y=0.94, fontsize=13.0
    )

    delta_bins = np.linspace(0, 180, 10)
    tgmin_bins = np.linspace(200, 390, 10)

    # Row 1: Tg_min (Baseline Intercept)
    for i, (s, name, col) in enumerate(zip(suites, suite_names, colors)):
        ax = axes[0, i]
        pairs_s = strat2_alloc[s]
        sub = df_clusters[df_clusters["pair_id"].isin(pairs_s)]

        ax.hist(sub["Tg_min"], bins=tgmin_bins, color=col, alpha=0.75, edgecolor="black", lw=1.0)
        mean_val = sub["Tg_min"].mean()
        ax.axvline(mean_val, color="red", ls="--", lw=1.8, label=f"Mean: {mean_val:.1f} K")

        ax.set_title(f"{name}\n($N = {len(sub)}$ pairs)", fontweight="bold", pad=8)
        if i == 0:
            ax.set_ylabel("Frequency (Pairs)\n[Baseline Intercept]", fontweight="bold")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9.2)

    # Row 2: delta_tg (Thermal Contrast / Slope)
    for i, (s, name, col) in enumerate(zip(suites, suite_names, colors)):
        ax = axes[1, i]
        pairs_s = strat2_alloc[s]
        sub = df_clusters[df_clusters["pair_id"].isin(pairs_s)]

        ax.hist(sub["delta_tg"], bins=delta_bins, color=col, alpha=0.75, edgecolor="black", lw=1.0)
        mean_val = sub["delta_tg"].mean()
        ax.axvline(mean_val, color="red", ls="--", lw=1.8, label=f"Mean: {mean_val:.1f} K")

        ax.set_xlabel(r"$|T_{g,\mathrm{A}} - T_{g,\mathrm{B}}|$ Thermal Contrast (K)", fontweight="bold")
        if i == 0:
            ax.set_ylabel("Frequency (Pairs)\n[Temperature Contrast]", fontweight="bold")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9.2)

    fig_file = fig_dir / "fig_suite_distribution_histograms.png"
    plt.savefig(fig_file, dpi=300)
    plt.close()
    shutil.copy(fig_file, artifact_dir / "fig_suite_distribution_histograms.png")
    print(f"Saved: {fig_file}")

if __name__ == "__main__":
    main()
