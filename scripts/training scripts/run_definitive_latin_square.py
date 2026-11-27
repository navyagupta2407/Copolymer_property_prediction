"""
run_definitive_latin_square.py
==============================
Executes the Definitive 4x4 Latin Square Rotational Benchmark across all 85 monomer pairs:
- Strategy 2 Multi-Property Equal Distribution Groups: G1 (21), G2 (21), G3 (21), G4 (22)
- Exactly 4 points per pair: [w1, w2, w3, w4] (340 total points)
- Strict 2-train : 2-test per pair across ALL 4 regimes:
    * R1 (Random Holdout): 2 points in train, 2 points in test
    * R2 (Core-to-Tail Extrapolation): core [w2, w3] in train, tails [w1, w4] in test
    * R3 (One-Sided Extrapolation): left [w1, w2] in train, right [w3, w4] in test
    * R4 (Equimolar Gap Interpolation): tails [w1, w4] in train, core [w2, w3] in test

Across the 4 rotational cycles:
  Cycle 1: G1->R1, G2->R2, G3->R3, G4->R4
  Cycle 2: G1->R2, G2->R3, G3->R4, G4->R1
  Cycle 3: G1->R3, G2->R4, G3->R1, G4->R2
  Cycle 4: G1->R4, G2->R1, G3->R2, G4->R3

Result:
  Every single one of the 85 monomer pairs is evaluated under ALL 4 Regimes!
  Exactly 170 test points per regime (680 total test evaluations per model).
  Between-pair chemistry, curvature rarity, slope, and intercept are 100% IDENTICAL across all regimes.

Evaluated Model Roster (Cleaned - No Tree Rescues, BigSMILES included):
  1. Gordon-Taylor (1-param/pair)
  2. Thermodynamic Hybrid (S1)
  3. LatentConvex (S2 Geodesic)
  4. BigSMILES LM (ChemBERTa)
  5. Concatenation MLP
  6. XGBoost (Tuned)
  7. Random Forest (Tuned)
  8. Fox (0-param)
  9. Linear (0-param)

Outputs:
  - stratified_data/latin_square_4x4_master_results.csv
  - stratified_data/latin_square_4x4_full_predictions.csv
  - figures/fig_latin_square_master_benchmark.png
"""

import json
import logging
import os
import pickle
import random
import sys
import tempfile
import time
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_copolymers")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path("C:/Projects/copolymers/scripts")))
from models.neural_models import build_neural_model, train_neural_model, predict_neural, save_neural_model
from models.sequence_models import build_sequence_model, train_sequence_model, predict_sequence, save_sequence_model
from models.physics_baselines import fit_all_pairs_gordon_taylor, predict_gordon_taylor, predict_fox, predict_linear

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("latin_square_def")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))

def get_pair_regime_split(pts, regime):
    """
    pts: list of exactly 4 blend indices sorted by composition [w1, w2, w3, w4]
    Returns (train_idxs, test_idxs) with strictly 2 train : 2 test
    """
    if regime == "R1":  # Random 50/50 Holdout (2 train : 2 test)
        # [w1, w3] in train, [w2, w4] in test ensures uniform coverage
        return [pts[0], pts[2]], [pts[1], pts[3]]
    elif regime == "R2":  # Core-to-Tail Extrapolation
        # Core [w2, w3] in train, tails [w1, w4] in test
        return [pts[1], pts[2]], [pts[0], pts[3]]
    elif regime == "R3":  # One-Sided Extrapolation
        # Left [w1, w2] in train, right [w3, w4] in test
        return [pts[0], pts[1]], [pts[2], pts[3]]
    elif regime == "R4":  # Equimolar Gap Interpolation
        # Tails [w1, w4] in train, core [w2, w3] in test
        return [pts[0], pts[3]], [pts[1], pts[2]]
    else:
        raise ValueError(f"Unknown regime: {regime}")

def main():
    start_time = time.time()
    set_seed(42)

    base_dir = Path("C:/Projects/copolymers")
    raw_path = base_dir / "data/raw/experimental_dataset.csv"
    proc_dir = base_dir / "data/processed"
    strat_dir = base_dir / "stratified_data"
    fig_dir = base_dir / "figures"
    strat_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Strategy 2 Balanced Groups
    strat2_file = proc_dir / "suites_strategy2_equal_distribution.json"
    with open(strat2_file) as f:
        strat2_alloc = json.load(f)

    groups = {
        "G1": strat2_alloc["S1"],  # 21 pairs
        "G2": strat2_alloc["S2"],  # 21 pairs
        "G3": strat2_alloc["S3"],  # 21 pairs
        "G4": strat2_alloc["S4"],  # 22 pairs
    }

    # 2. Load Homopolymer Lookup
    with open(proc_dir / "benchmark_splits_manifest.json") as f:
        manifest = json.load(f)
    tg_lookup = manifest["homopolymer_tg_lookup"]

    # 3. Load Raw Data
    df_raw = pd.read_csv(raw_path)
    blends = df_raw[df_raw["comp_0"].between(0, 100, inclusive="neither")].copy().reset_index(drop=True)
    blends["blend_idx"] = blends.index
    blends["pair_id"] = blends["Poly1"].astype(str) + "-" + blends["Poly2"].astype(str)
    blends["f"] = blends["comp_0"].astype(float) / 100.0
    blends["Tg_actual"] = blends["Tg(K)"].astype(float)

    # 4. Curate exactly 4 points per pair (340 points total)
    target_f = [0.20, 0.40, 0.60, 0.80]
    pair_4pts = {}
    for pid, grp in blends.groupby("pair_id"):
        sorted_sub = grp.sort_values("f")
        if len(sorted_sub) == 4:
            pair_4pts[pid] = sorted_sub["blend_idx"].tolist()
        else:
            chosen_idxs = []
            avail = sorted_sub.copy()
            for tf in target_f:
                closest_idx = (avail["f"] - tf).abs().idxmin()
                chosen_idxs.append(avail.loc[closest_idx, "blend_idx"])
                avail = avail.drop(closest_idx)
            chosen_sub = blends.loc[chosen_idxs].sort_values("f")
            pair_4pts[pid] = chosen_sub["blend_idx"].tolist()

    all_4pt_indices = [idx for pts in pair_4pts.values() for idx in pts]
    log.info(f"Loaded exactly 4 points per pair: {len(all_4pt_indices)} points across 85 pairs.")

    # 5. Load Features
    # Tabular RDKit
    rdkit_data = np.load(proc_dir / "blend_rdkit_features.npz")
    X_rdkit_all = rdkit_data["features"]
    y_all = rdkit_data["targets"]

    # PolyBERT Embeddings (600-d)
    pb_data = np.load(proc_dir / "monomer_embeddings_polybert.npz", allow_pickle=True)
    pb_embs = pb_data["embeddings"]
    pb_smiles = pb_data["smiles"].tolist()
    smiles_to_pb_idx = {s: i for i, s in enumerate(pb_smiles)}
    raw_dim = int(pb_data["dim"])

    ea_all = torch.tensor(np.array([pb_embs[smiles_to_pb_idx[s]] for s in blends["SMILES_0"]]), dtype=torch.float32)
    eb_all = torch.tensor(np.array([pb_embs[smiles_to_pb_idx[s]] for s in blends["SMILES_1"]]), dtype=torch.float32)
    f_all = torch.tensor(blends["f"].values, dtype=torch.float32).unsqueeze(-1)

    # BigSMILES Embeddings (768-d)
    bs_cache = np.load(proc_dir / "bigsmiles_cache.npz", allow_pickle=True)
    zlm_all = torch.tensor(bs_cache["blend_embs"], dtype=torch.float32)

    # Physics baselines precomputation
    fox_all, lin_all = [], []
    for _, r in blends.iterrows():
        p_A, p_B = r["pair_id"].split("-")
        t_A = tg_lookup.get(p_A, r["Tg_actual"])
        t_B = tg_lookup.get(p_B, r["Tg_actual"])
        fox_all.append(predict_fox(r["f"], t_A, t_B))
        lin_all.append(predict_linear(r["f"], t_A, t_B))

    fox_all_arr = np.array(fox_all)
    lin_all_arr = np.array(lin_all)

    # 6. Rotational Design
    rotations = [
        {"cycle": 1, "G1": "R1", "G2": "R2", "G3": "R3", "G4": "R4"},
        {"cycle": 2, "G1": "R2", "G2": "R3", "G3": "R4", "G4": "R1"},
        {"cycle": 3, "G1": "R3", "G2": "R4", "G3": "R1", "G4": "R2"},
        {"cycle": 4, "G1": "R4", "G2": "R1", "G3": "R2", "G4": "R3"},
    ]

    model_names = [
        "Gordon-Taylor (1-param/pair)",
        "Thermodynamic Hybrid (S1)",
        "LatentConvex (S2 Geodesic)",
        "BigSMILES LM (ChemBERTa)",
        "Concatenation MLP",
        "XGBoost (Tuned)",
        "Random Forest (Tuned)",
        "Fox (0-param)",
        "Linear (0-param)",
    ]

    # Full predictions storage
    all_predictions = []

    log.info("\n" + "="*80)
    log.info("STARTING 4x4 LATIN SQUARE BENCHMARK ACROSS ALL 85 MONOMER PAIRS")
    log.info("="*80)

    for cycle_info in rotations:
        c_num = cycle_info["cycle"]
        log.info(f"\n--- EXECUTING CYCLE {c_num} OF 4 ---")
        log.info(f"Regime Assignment: G1->{cycle_info['G1']}, G2->{cycle_info['G2']}, G3->{cycle_info['G3']}, G4->{cycle_info['G4']}")

        cycle_train_indices = []
        cycle_test_indices = {"R1": [], "R2": [], "R3": [], "R4": []}
        pair_to_regime = {}

        for g_name, r_name in [("G1", cycle_info["G1"]), ("G2", cycle_info["G2"]), ("G3", cycle_info["G3"]), ("G4", cycle_info["G4"])]:
            for pid in groups[g_name]:
                pts = pair_4pts[pid]
                tr_pts, te_pts = get_pair_regime_split(pts, r_name)
                cycle_train_indices.extend(tr_pts)
                cycle_test_indices[r_name].extend(te_pts)
                pair_to_regime[pid] = r_name

        tr_idx = np.array(cycle_train_indices)
        log.info(f"Cycle {c_num} Data: N_train = {len(tr_idx)} blends (exactly 2 per pair).")
        for r_name in ["R1", "R2", "R3", "R4"]:
            log.info(f"  {r_name} Test: {len(cycle_test_indices[r_name])} blends.")

        X_tr = X_rdkit_all[tr_idx]
        y_tr = y_all[tr_idx]

        y_mean = float(y_tr.mean())
        y_std = float(y_tr.std())
        y_tr_norm = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32)

        # 1. Fit Gordon-Taylor on the 2 training blends per pair
        train_blends = blends.loc[tr_idx].copy()
        gt_fits = fit_all_pairs_gordon_taylor(train_blends, tg_lookup)
        gt_all = np.array([predict_gordon_taylor(r["f"], tg_lookup.get(r["pair_id"].split("-")[0], r["Tg_actual"]), tg_lookup.get(r["pair_id"].split("-")[1], r["Tg_actual"]), gt_fits.get(r["pair_id"], 1.0)) for _, r in blends.iterrows()])

        # 2. Train Tree Models
        xgb = XGBRegressor(max_depth=4, learning_rate=0.08, reg_lambda=3.0, min_child_weight=3, subsample=0.85, n_estimators=100, random_state=42, n_jobs=-1)
        xgb.fit(X_tr, y_tr)

        rf = RandomForestRegressor(max_depth=10, min_samples_leaf=2, min_samples_split=4, max_features=0.8, n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)

        # 3. Train Neural Models (PolyBERT)
        n_ds = TensorDataset(ea_all[tr_idx], eb_all[tr_idx], f_all[tr_idx], y_tr_norm)
        loader = DataLoader(n_ds, batch_size=32, shuffle=True)

        set_seed(42 + c_num)
        m_thermo = build_neural_model("Thermodynamic", raw_dim=raw_dim)
        train_neural_model(m_thermo, loader, epochs=60)

        set_seed(42 + c_num)
        m_convex = build_neural_model("LatentConvex", raw_dim=raw_dim)
        train_neural_model(m_convex, loader, epochs=60)

        set_seed(42 + c_num)
        m_concat = build_neural_model("Concatenation", raw_dim=raw_dim)
        train_neural_model(m_concat, loader, epochs=60)

        # 4. Train BigSMILES LM Model (ChemBERTa 768-d)
        seq_ds = TensorDataset(zlm_all[tr_idx], y_tr_norm)
        seq_loader = DataLoader(seq_ds, batch_size=16, shuffle=True)
        set_seed(42 + c_num)
        m_bigsmiles = build_sequence_model(lm_dim=768, d=128)
        train_sequence_model(m_bigsmiles, seq_loader, epochs=80, lr=5e-4, weight_decay=1e-5)

        # 5. Save model weights for this rotational cycle
        cycle_dir = base_dir / "results" / "models" / f"cycle_{c_num}"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        save_neural_model(m_thermo, cycle_dir / "thermodynamic_hybrid.pt")
        save_neural_model(m_convex, cycle_dir / "latent_convex.pt")
        save_neural_model(m_concat, cycle_dir / "concatenation_mlp.pt")
        save_sequence_model(m_bigsmiles, cycle_dir / "bigsmiles_lm.pt")

        with open(cycle_dir / "xgboost_tuned.pkl", "wb") as f_out:
            pickle.dump(xgb, f_out)
        with open(cycle_dir / "random_forest_tuned.pkl", "wb") as f_out:
            pickle.dump(rf, f_out)

        with open(cycle_dir / "gordon_taylor_fits.json", "w") as f_out:
            json.dump(gt_fits, f_out, indent=2)
        with open(cycle_dir / "target_normalization.json", "w") as f_out:
            json.dump({"y_mean": y_mean, "y_std": y_std}, f_out, indent=2)

        log.info(f"Saved Cycle {c_num} model weights to {cycle_dir}")

        # 6. Predict on ALL held-out test points in this cycle
        model_predictors = {
            "Gordon-Taylor (1-param/pair)": lambda idxs: gt_all[idxs],
            "Thermodynamic Hybrid (S1)": lambda idxs: predict_neural(m_thermo, ea_all[idxs], eb_all[idxs], f_all[idxs], y_mean, y_std),
            "LatentConvex (S2 Geodesic)": lambda idxs: predict_neural(m_convex, ea_all[idxs], eb_all[idxs], f_all[idxs], y_mean, y_std),
            "BigSMILES LM (ChemBERTa)": lambda idxs: predict_sequence(m_bigsmiles, zlm_all[idxs], y_mean, y_std),
            "Concatenation MLP": lambda idxs: predict_neural(m_concat, ea_all[idxs], eb_all[idxs], f_all[idxs], y_mean, y_std),
            "XGBoost (Tuned)": lambda idxs: xgb.predict(X_rdkit_all[idxs]),
            "Random Forest (Tuned)": lambda idxs: rf.predict(X_rdkit_all[idxs]),
            "Fox (0-param)": lambda idxs: fox_all_arr[idxs],
            "Linear (0-param)": lambda idxs: lin_all_arr[idxs],
        }

        for r_name, test_idxs in cycle_test_indices.items():
            if len(test_idxs) == 0:
                continue
            preds_dict = {m_name: model_predictors[m_name](test_idxs) for m_name in model_names}
            
            for i, idx in enumerate(test_idxs):
                row_dict = {
                    "cycle": c_num,
                    "blend_idx": idx,
                    "pair_id": blends.loc[idx, "pair_id"],
                    "f": blends.loc[idx, "f"],
                    "Tg_actual": blends.loc[idx, "Tg_actual"],
                    "regime": r_name,
                }
                for m_name in model_names:
                    row_dict[f"pred_{m_name}"] = preds_dict[m_name][i]
                all_predictions.append(row_dict)

    # =========================================================================
    # AGGREGATE MASTER BENCHMARK ACROSS FULL LATIN SQUARE
    # =========================================================================
    df_preds = pd.DataFrame(all_predictions)
    preds_out = strat_dir / "latin_square_4x4_full_predictions.csv"
    df_preds.to_csv(preds_out, index=False)
    log.info(f"\nSaved full predictions ({len(df_preds)} rows) to {preds_out}")

    master_results = []
    regimes = ["R1", "R2", "R3", "R4"]

    for m_name in model_names:
        row = {"Paradigm": m_name}
        for r_name in regimes:
            sub = df_preds[df_preds["regime"] == r_name]
            score = rmse(sub["Tg_actual"], sub[f"pred_{m_name}"])
            row[f"{r_name}_RMSE (K)"] = round(score, 2)
            row[f"{r_name}_N"] = len(sub)

        scores = [row[f"{r_name}_RMSE (K)"] for r_name in regimes]
        row["Mean_RMSE (K)"] = round(np.mean(scores), 2)
        row["Std_RMSE (K)"] = round(np.std(scores), 2)

        # Degradation relative to R1 (Random Baseline)
        r1_val = row["R1_RMSE (K)"]
        for r_name in ["R2", "R3", "R4"]:
            val = row[f"{r_name}_RMSE (K)"]
            deg = ((val - r1_val) / r1_val) * 100.0
            row[f"Degradation_{r_name} (%)"] = round(deg, 1)

        master_results.append(row)

    master_df = pd.DataFrame(master_results)
    # Sort by Mean RMSE ascending for clean presentation
    master_df = master_df.sort_values("Mean_RMSE (K)").reset_index(drop=True)
    master_out = strat_dir / "latin_square_4x4_master_results.csv"
    master_df.to_csv(master_out, index=False)
    log.info(f"Saved master benchmark matrix to {master_out}")

    print("\n" + "="*80)
    print("MASTER LATIN SQUARE 4x4 ROTATIONAL BENCHMARK (ALL 85 PAIRS EVALUATED UNDER ALL 4 REGIMES)")
    print("="*80)
    print(master_df.to_string(index=False))

    # =========================================================================
    # GENERATE MASTER BENCHMARK FIGURE
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 11), dpi=300)
    fig.subplots_adjust(hspace=0.44, left=0.07, right=0.98, top=0.92, bottom=0.12)

    fig.suptitle(
        "Complete 4x4 Latin Square Rotational Benchmark Across All 85 Monomer Pairs (Exact 4 Points, 2 Train : 2 Test per Pair)\n"
        "Every Model Evaluated on the EXACT SAME 85 Monomer Pairs Across All 4 Regimes -> Pure Geometric Inductive Bias",
        fontsize=12.5, fontweight="bold", y=0.97
    )

    x = np.arange(len(master_df))
    w = 0.18
    c_r1, c_r2, c_r3, c_r4 = "#264653", "#2A9D8F", "#E76F51", "#E9C46A"

    # Panel 1: Absolute RMSE across regimes
    ax1.bar(x - 1.5 * w, master_df["R1_RMSE (K)"], w, label=f"R1: Random Holdout (N={master_df['R1_N'].iloc[0]})", color=c_r1, edgecolor="black", lw=0.7)
    ax1.bar(x - 0.5 * w, master_df["R2_RMSE (K)"], w, label=f"R2: Core-to-Tail Extrap (N={master_df['R2_N'].iloc[0]})", color=c_r2, edgecolor="black", lw=0.7)
    ax1.bar(x + 0.5 * w, master_df["R3_RMSE (K)"], w, label=f"R3: One-Sided Extrap (N={master_df['R3_N'].iloc[0]})", color=c_r3, edgecolor="black", lw=0.7)
    ax1.bar(x + 1.5 * w, master_df["R4_RMSE (K)"], w, label=f"R4: Equimolar Gap Interp (N={master_df['R4_N'].iloc[0]})", color=c_r4, edgecolor="black", lw=0.7)

    for i in range(len(master_df)):
        m_val = master_df.loc[i, "Mean_RMSE (K)"]
        std_val = master_df.loc[i, "Std_RMSE (K)"]
        max_bar = max([master_df.loc[i, f"{r}_RMSE (K)"] for r in regimes])
        ax1.scatter(x[i], max_bar + 1.2, marker="D", color="darkred", s=32, zorder=5)
        ax1.text(x[i], max_bar + 1.8, f"{m_val:.1f}±{std_val:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="darkred")

    ax1.set_ylabel("Test RMSE (K)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) Quantitative Absolute Performance Across Geometric Stress Regimes (N=170 points per regime)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    x_labels = [m.replace(" (", "\n(").replace(" + ", "\n+ ") for m in master_df["Paradigm"]]
    ax1.set_xticklabels(x_labels, rotation=12, ha="right", fontsize=9.2)
    ax1.set_ylim(0, max(master_df[[f"{r}_RMSE (K)" for r in regimes]].values.max() + 6, 25))
    ax1.legend(ncol=4, loc="upper right", framealpha=0.92, fontsize=9.2)
    ax1.grid(True, linestyle=":", alpha=0.5, axis="y")

    # Panel 2: Relative Degradation (%)
    w2 = 0.22
    b_r2 = ax2.bar(x - w2, master_df["Degradation_R2 (%)"], w2, label="R2 (Core-to-Tail) Degradation vs R1 (%)", color=c_r2, edgecolor="black", lw=0.7)
    b_r3 = ax2.bar(x, master_df["Degradation_R3 (%)"], w2, label="R3 (One-Sided) Degradation vs R1 (%)", color=c_r3, edgecolor="black", lw=0.7)
    b_r4 = ax2.bar(x + w2, master_df["Degradation_R4 (%)"], w2, label="R4 (Equimolar Gap) Degradation vs R1 (%)", color=c_r4, edgecolor="black", lw=0.7)

    ax2.axhline(0, color="black", lw=1.2, ls="--", alpha=0.8)
    ax2.set_ylabel("Relative Error Shift vs. Random R1 (%)", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Regime Degradation Profile: Pure Extrapolation Collapse vs. Thermodynamic Invariance", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, rotation=12, ha="right", fontsize=9.2)
    ax2.legend(ncol=3, loc="upper right", framealpha=0.92, fontsize=9.2)
    ax2.grid(True, linestyle=":", alpha=0.5, axis="y")

    fig_file = fig_dir / "fig_latin_square_master_benchmark.png"
    plt.savefig(fig_file)
    plt.close()
    log.info(f"Saved master benchmark plot to {fig_file}")
    log.info(f"Total benchmark elapsed time: {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()
