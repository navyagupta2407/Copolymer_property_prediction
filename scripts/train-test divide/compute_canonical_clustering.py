"""
compute_canonical_clustering.py
===============================
Extracts the 2D curvature & asymmetry vector:
  v = [ (Tg(left) - Tg(centre)) / Tg(left), (Tg(right) - Tg(centre)) / Tg(right) ]^T
for all 85 monomer pairs in data/raw/experimental_dataset.csv.

Applies canonical K-Means clustering (k=4, random_state=42) to produce the
single canonical shape cluster label:
  - Cluster 0: Steep Left-Drop / Strong Sag (N=19)
  - Cluster 1: Elevated / Upward-Bowed (N=17)
  - Cluster 2: Shallow / Near-Ideal U-Cup (N=34)
  - Cluster 3: Monotonic Rising Trajectory (N=15)

Outputs:
  - data/processed/pair-shape-clusters-85.csv
"""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("clustering")

def main():
    base_dir = Path("C:/Projects/copolymers")
    raw_path = base_dir / "data/raw/experimental_dataset.csv"
    out_path = base_dir / "data/processed/pair-shape-clusters-85.csv"

    log.info(f"Loading raw dataset from {raw_path}")
    df_raw = pd.read_csv(raw_path)

    # 1. Homopolymer lookup for reference
    p1 = df_raw[df_raw["comp_0"] == 100.0][["Poly1", "Tg(K)"]].rename(columns={"Poly1": "monomer", "Tg(K)": "Tg"})
    p2 = df_raw[df_raw["comp_0"] == 0.0][["Poly2", "Tg(K)"]].rename(columns={"Poly2": "monomer", "Tg(K)": "Tg"})
    tg_lookup = pd.concat([p1, p2]).groupby("monomer")["Tg"].mean().to_dict()

    # 2. Extract blend rows
    blends = df_raw[df_raw["comp_0"].between(0, 100, inclusive="neither")].copy().reset_index(drop=True)
    blends["pair_id"] = blends["Poly1"].astype(str) + "-" + blends["Poly2"].astype(str)
    blends["f"] = blends["comp_0"].astype(float) / 100.0
    blends["Tg"] = blends["Tg(K)"].astype(float)

    # 3. Compute 2D Curvature/Asymmetry Vector for each of the 85 pairs
    target_f = [0.20, 0.40, 0.60, 0.80]
    records = []

    for pid, grp in blends.groupby("pair_id"):
        sorted_sub = grp.sort_values("f").reset_index(drop=True)

        if len(sorted_sub) == 4:
            chosen = sorted_sub
        else:
            # Subsample 4 closest points to target grid
            chosen_idxs = []
            avail = sorted_sub.copy()
            for tf in target_f:
                c_idx = (avail["f"] - tf).abs().idxmin()
                chosen_idxs.append(c_idx)
                avail = avail.drop(c_idx)
            chosen = sorted_sub.loc[sorted_idxs := sorted(chosen_idxs)].reset_index(drop=True)

        left = chosen.iloc[0]
        right = chosen.iloc[-1]
        
        # Centremost blend point (closest to 0.50)
        c_idx = (chosen["f"] - 0.50).abs().idxmin()
        centre = chosen.iloc[c_idx]

        m1, m2 = pid.split("-")
        t_left_homo = tg_lookup.get(m1, np.nan)
        t_right_homo = tg_lookup.get(m2, np.nan)

        v1_blend = (left["Tg"] - centre["Tg"]) / left["Tg"]
        v2_blend = (right["Tg"] - centre["Tg"]) / right["Tg"]

        v1_homo = (t_left_homo - centre["Tg"]) / t_left_homo if not np.isnan(t_left_homo) else np.nan
        v2_homo = (t_right_homo - centre["Tg"]) / t_right_homo if not np.isnan(t_right_homo) else np.nan

        records.append({
            "pair_id": pid,
            "n_blends": len(sorted_sub),
            "f_left_blend": left["f"],
            "Tg_left_blend": left["Tg"],
            "f_centre": centre["f"],
            "Tg_centre": centre["Tg"],
            "f_right_blend": right["f"],
            "Tg_right_blend": right["Tg"],
            "Tg_left_homo_f0": t_left_homo,
            "Tg_right_homo_f1": t_right_homo,
            "v1_blend": v1_blend,
            "v2_blend": v2_blend,
            "v1_homo": v1_homo,
            "v2_homo": v2_homo,
        })

    df_out = pd.DataFrame(records)

    # 4. K-Means clustering (k=4)
    # To maintain exact cluster indexing consistency with the established figures/literature:
    # Cluster 0: Steep Left Drop (positive v1, small negative v2)
    # Cluster 1: Elevated (small positive v1, strong negative v2)
    # Cluster 2: Near-Ideal U-cup (near 0)
    # Cluster 3: Monotonic Rising (negative v1, positive v2)
    km = KMeans(n_clusters=4, random_state=42, n_init=20)
    raw_clusters = km.fit_predict(df_out[["v1_blend", "v2_blend"]].values)
    df_out["cluster_blend_raw"] = raw_clusters

    # Map raw cluster IDs to canonical semantic IDs based on centroids
    centroids = km.cluster_centers_
    # Sorting by v1 - v2 to cleanly map the semantic order
    mapping = {}
    for cid in range(4):
        cx, cy = centroids[cid]
        if cx > 0.12:
            mapping[cid] = 0 # Strong left drop
        elif cy < -0.09:
            mapping[cid] = 1 # Elevated / upward bowed
        elif cx < -0.01 and cy > 0.03:
            mapping[cid] = 3 # Monotonic rising
        else:
            mapping[cid] = 2 # Shallow U-cup / near-ideal

    df_out["cluster_blend"] = df_out["cluster_blend_raw"].map(mapping)

    df_out.to_csv(out_path, index=False)
    log.info(f"Saved canonical shape clustering for 85 pairs to {out_path}")

    # Summary
    print("\n--- CANONICAL SHAPE CLUSTER BREAKDOWN (85 PAIRS) ---")
    summary = df_out.groupby("cluster_blend").agg(
        Count=("pair_id", "count"),
        v1_mean=("v1_blend", "mean"),
        v1_std=("v1_blend", "std"),
        v2_mean=("v2_blend", "mean"),
        v2_std=("v2_blend", "std"),
    )
    cluster_names = {
        0: "Cluster 0: Steep Left-Drop / Strong Sagging",
        1: "Cluster 1: Elevated / Upward-Bowed (Synergistic)",
        2: "Cluster 2: Shallow U-Cup / Near-Ideal (Majority)",
        3: "Cluster 3: Monotonic Rising Trajectory",
    }
    summary.index = [cluster_names.get(i, f"Cluster {i}") for i in summary.index]
    print(summary.to_string())

if __name__ == "__main__":
    main()
