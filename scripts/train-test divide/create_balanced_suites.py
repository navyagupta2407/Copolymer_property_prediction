"""
create_balanced_suites.py
=========================
Generates the suite assignments under the two strategies:
1. Strategy 1 (Random Partition):
   Unconstrained random assignment of 85 monomer pairs into 4 suites.
2. Strategy 2 (Equal Distribution Partition):
   Multi-objective constrained stratification balancing:
   - Dimension 1: Exact Shape Cluster Quota (Clusters 0, 1, 2, 3)
   - Dimension 2: Equal Slope / Thermal Contrast (Delta_Tg = |TgA - TgB|) across suites
   - Dimension 3: Equal Intercept / Absolute Temperature (T_base and Tg_min) across suites

Outputs:
  - data/processed/suites_strategy1_random.json
  - data/processed/suites_strategy2_equal_distribution.json
  - data/processed/suites_balance_summary.csv
"""

import json
import logging
from pathlib import Path
import random
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("suite_generation")

def main():
    base_dir = Path("C:/Projects/copolymers")
    cluster_csv = base_dir / "data/processed/pair-shape-clusters-85.csv"
    out_dir = base_dir / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading canonical clusters from {cluster_csv}")
    df = pd.read_csv(cluster_csv)

    # Compute Intercept and Slope for each pair
    df["delta_tg"] = abs(df["Tg_left_homo_f0"] - df["Tg_right_homo_f1"])
    df["T_base"] = 0.5 * (df["Tg_left_homo_f0"] + df["Tg_right_homo_f1"])
    df["Tg_min"] = df[["Tg_left_homo_f0", "Tg_right_homo_f1"]].min(axis=1)

    pid_to_delta = dict(zip(df["pair_id"], df["delta_tg"]))
    pid_to_base = dict(zip(df["pair_id"], df["T_base"]))
    pid_to_min = dict(zip(df["pair_id"], df["Tg_min"]))

    suites = ["S1", "S2", "S3", "S4"]
    
    # 85 pairs divided into 21, 21, 21, 22
    quotas = {
        "S1": {0: 5, 1: 4, 2: 8, 3: 4},  # 21
        "S2": {0: 5, 1: 4, 2: 8, 3: 4},  # 21
        "S3": {0: 5, 1: 4, 2: 9, 3: 3},  # 21
        "S4": {0: 4, 1: 5, 2: 9, 3: 4},  # 22
    }
    
    # =========================================================================
    # 1. STRATEGY 1: UNCONSTRAINED RANDOM SUITES
    # =========================================================================
    random.seed(42)
    all_pairs = df["pair_id"].tolist()
    random.shuffle(all_pairs)
    
    strat1_alloc = {
        "S1": all_pairs[0:21],
        "S2": all_pairs[21:42],
        "S3": all_pairs[42:63],
        "S4": all_pairs[63:85],
    }
    
    # =========================================================================
    # 2. STRATEGY 2: EQUAL DISTRIBUTION (SHAPE + INTERCEPT + SLOPE)
    # =========================================================================
    clusters = {c: df[df["cluster_blend"] == c]["pair_id"].tolist() for c in range(4)}
    std_delta = df["delta_tg"].std()
    std_base = df["T_base"].std()
    std_min = df["Tg_min"].std()

    best_loss = float("inf")
    best_alloc = None
    best_diffs = None

    random.seed(42)
    for it in range(100000):
        alloc = {s: [] for s in suites}
        for c in range(4):
            p_list = list(clusters[c])
            random.shuffle(p_list)
            idx = 0
            for s in suites:
                cnt = quotas[s][c]
                alloc[s].extend(p_list[idx : idx + cnt])
                idx += cnt

        # Disperse key outlier pairs (MA-MMA and MA-AN)
        if ("MA-MMA" in alloc["S1"] and "MA-AN" in alloc["S1"]) or \
           ("MA-MMA" in alloc["S2"] and "MA-AN" in alloc["S2"]) or \
           ("MA-MMA" in alloc["S3"] and "MA-AN" in alloc["S3"]) or \
           ("MA-MMA" in alloc["S4"] and "MA-AN" in alloc["S4"]):
            continue

        m_delta = [np.mean([pid_to_delta[p] for p in alloc[s]]) for s in suites]
        m_base  = [np.mean([pid_to_base[p] for p in alloc[s]]) for s in suites]
        m_min   = [np.mean([pid_to_min[p] for p in alloc[s]]) for s in suites]

        diff_delta = max(m_delta) - min(m_delta)
        diff_base  = max(m_base) - min(m_base)
        diff_min   = max(m_min) - min(m_min)

        loss = (diff_delta / std_delta) + (diff_base / std_base) + (diff_min / std_min)

        if loss < best_loss:
            best_loss = loss
            best_diffs = (diff_delta, diff_base, diff_min)
            best_alloc = alloc
            if diff_delta < 1.0 and diff_base < 1.0 and diff_min < 1.0:
                log.info(f"Target tolerance (<1.0 K across all dimensions) reached at iteration {it}!")
                break

    log.info(f"Optimal Strategy 2 Allocation: Delta_Tg diff = {best_diffs[0]:.2f} K, T_base diff = {best_diffs[1]:.2f} K, Tg_min diff = {best_diffs[2]:.2f} K")

    # =========================================================================
    # 3. SAVE MANIFESTS & GENERATE SUMMARY COMPARISON
    # =========================================================================
    strat1_path = out_dir / "suites_strategy1_random.json"
    strat2_path = out_dir / "suites_strategy2_equal_distribution.json"

    with open(strat1_path, "w") as f:
        json.dump(strat1_alloc, f, indent=2)

    with open(strat2_path, "w") as f:
        json.dump(best_alloc, f, indent=2)

    # Build summary comparison table
    summary_rows = []
    for strat_name, alloc in [("Strategy 1 (Random)", strat1_alloc), ("Strategy 2 (Equal Distribution)", best_alloc)]:
        for s in suites:
            sub = df[df["pair_id"].isin(alloc[s])]
            c_counts = sub["cluster_blend"].value_counts().to_dict()
            summary_rows.append({
                "Strategy": strat_name,
                "Suite": s,
                "N_pairs": len(sub),
                "Mean_Delta_Tg (Slope)": round(sub["delta_tg"].mean(), 2),
                "Std_Delta_Tg": round(sub["delta_tg"].std(), 2),
                "Mean_T_base (Intercept)": round(sub["T_base"].mean(), 2),
                "Mean_Tg_min": round(sub["Tg_min"].mean(), 2),
                "Cluster_0": c_counts.get(0, 0),
                "Cluster_1": c_counts.get(1, 0),
                "Cluster_2": c_counts.get(2, 0),
                "Cluster_3": c_counts.get(3, 0),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "suites_balance_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    log.info(f"Saved summary comparison to {summary_csv}")

    print("\n" + "="*80)
    print("SUITE BALANCE COMPARISON: STRATEGY 1 (RANDOM) vs STRATEGY 2 (EQUAL DISTRIBUTION)")
    print("="*80)
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
