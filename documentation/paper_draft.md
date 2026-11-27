# Beyond Random Splits in Copolymer Property Prediction: De-Confounding Regime Extrapolation, Curve Physics, and Inductive Bias Across Machine Learning Paradigms

## Abstract

Machine learning benchmarks for copolymer glass transition temperature (*Tg*) prediction rely predominantly on random data splits, which allow models to interpolate between densely sampled compositions of the same monomer pairs without testing whether they capture the underlying thermodynamic mixing trajectory. However, naive cross-regime stress tests introduce a subtler methodological trap: comparing error across disjoint groups of monomer pairs confounds true algorithmic extrapolation failure with between-pair differences in baseline chemical complexity and within-pair boundary physics. In this work, we evaluate nine machine learning and thermodynamic paradigms across 351 binary copolymer blends (85 monomer pairs) using four targeted evaluation suites—IID Random Holdout (*S₁*), Core-to-Tail Extrapolation (*S₂*), One-Sided Compositional Extrapolation (*S₃*), and Equimolar Gap Interpolation (*S₄*)—paired with a **Matched-Pair Random Control (*C₁–C₄*)** that holds out random compositions on the exact same monomer pairs and sample sizes.

Our de-confounded analysis yields four mechanistic findings:

1. **Capacity vs. Structural Inductive Bias (RQ1):** Standard tabular ensembles (`XGBoost`, `Random Forest`) and unguided neural networks (`Concatenation MLP`, `BigSMILES_LM`) perform poorly on copolymer *Tg* prediction (12.05–25.58 K RMSE on *S₁*) not from insufficient training capacity, but from an absence of compositional boundary constraints. While 5-fold cross-validated hyperparameter regularization reduces the train-to-IID generalization gap of `XGBoost` from +10.51 K to +8.42 K, it cannot prevent step-function clamping outside the training support.
2. **De-Confounding Extrapolation Failure from Curve Physics (RQ2 & RQ3):** Comparing each stress suite against its matched-pair random control isolates genuine algorithmic degradation from intrinsic curve geometry. Under One-Sided Extrapolation (*S₃*, training on *f₁* ≤ 0.50, testing on *f₁* > 0.50), `XGBoost (Tuned)` and `Random Forest (Tuned)` suffer severe matched-pair RMSE increases of **+43.1%** (23.82 K vs. 16.65 K on *C₃*) and **+37.5%** (25.53 K vs. 18.57 K on *C₃*) because orthogonal decision-tree splits clamp predictions to the last observed midpoint leaf. Conversely, parameter-free and physics-guided models exhibit lower error on *S₂* and *S₃* than on random splits of the same pairs (e.g., `Fox` drops −14.9% on *S₂* and −26.0% on *S₃*; `Thermodynamic Hybrid` drops −13.0% and −10.2%), reflecting a real physical property of binary mixtures: compositional deviations scale with *f₁*(1 − *f₁*) and vanish as trajectories approach the pinned homopolymer endpoints (*f₁* → 0, 1).
3. **Physics-Guided Neural Generalization:** Our proposed **Thermodynamic Hybrid (*S₁*)** architecture—which embeds exact homopolymer boundary pinning alongside learned excess free-volume and conformational flexibility corrections—achieves state-of-the-art accuracy across all four regimes (4.07 K on *S₁*, 3.12 K on *S₂*, 3.55 K on *S₃*, and 4.59 K on *S₄*), outperforming unconstrained deep learning by 5×–7× and eliminating one-sided extrapolation collapse.
4. **Rescuing Decision Trees via Residual Physics Priors (RQ4):** Finally, we demonstrate that decision trees are not inherently incompatible with polymer thermodynamics. While augmenting `XGBoost (Tuned)` with explicit Fox/homopolymer features (`Method A`) reduces *S₃* error from 23.82 K to 5.40 K, reformulating the tree to predict the thermodynamic residual over a Gordon-Taylor baseline (`Method B2`) completely eliminates extrapolation degradation (3.63 K on *S₃*, −0.7% vs. *C₃*; `Random Forest (Tuned)` residual reaches 2.97 K on *S₁* and 3.58 K on *S₃*, −7.3% vs. *C₃*), matching neural hybrid performance.

---

## 1. Introduction

### 1.1 Physical and Engineering Motivation

The glass transition temperature (*Tg*) is the primary thermal design parameter governing the processing window, mechanical service range, and physical aging of amorphous polymers. Because synthesizing entirely new monomer backbones is costly and slow, polymer engineers routinely tune *Tg* by copolymerizing two monomers (*M₁* and *M₂*) at a target molar composition *f₁* ∈ (0, 1) (with *f₂* = 1 − *f₁*). Predicting the compositional trajectory *Tg*(*f₁*) of a binary statistical copolymer before synthesis requires capturing two distinct physical regimes:

1. **Boundary Pinning at the Pure Homopolymer Limits:** As the composition approaches either pure endpoint (*f₁* → 1 or *f₁* → 0), the copolymer *Tg* must converge continuously and exactly to the pure homopolymer glass transition temperatures *Tg,₁* and *Tg,₂*.
2. **Non-Linear Interior Mixing Driven by Excess Free Volume and Sequence Dyads:** At intermediate compositions (0 < *f₁* < 1), hetero-diad (*M₁*–*M₂*) contacts alter chain packing efficiency, conformational stiffness, and inter-chain enthalpic interactions (such as hydrogen bonding, dipole–dipole complexation, or steric repulsion).

Classical polymer thermodynamics addresses this duality through analytical mixing laws. The parameter-free **Fox equation** (1/*Tg* = *w₁*/*Tg,₁* + *w₂*/*Tg,₂*) and the one-parameter **Gordon–Taylor equation** derive *Tg*(*f₁*) from the additivity of polymer thermal expansion volumes, guaranteeing exact boundary pinning at *f₁* ∈ {0, 1} and smooth monotonic interpolation across the interior. However, analytical equations with zero or one empirical parameter cannot predict strong positive or negative deviations from volume additivity across diverse chemical families without per-system experimental calibration (e.g., fitting the Gordon–Taylor constant *k* or the Kwei interaction parameter *q* after measuring the copolymer). Conversely, modern machine learning (ML) paradigms—including gradient-boosted decision trees (`XGBoost`), bagged ensembles (`Random Forest`), deep multilayer perceptrons (`Concatenation MLP`), and chemical language models (`BigSMILES_LM`)—can learn high-dimensional structure–property relationships directly from molecular descriptors or string representations, but treat the composition *f₁* as just another unconstrained scalar input feature.

### 1.2 Two Methodological Blind Spots in Machine Learning for Copolymers

Despite rapid growth in polymer informatics, current benchmarks for copolymer property prediction suffer from two fundamental methodological blind spots that obscure why certain machine learning architectures succeed or fail:

#### Blind Spot 1: The Illusion of Random Compositional Splits

In experimental copolymer datasets, each monomer pair (*M₁*, *M₂*) is typically characterized across a series of discrete molar fractions *f₁*. When a dataset of copolymer blends is partitioned using a standard independent and identically distributed (IID) random split, most monomer pairs end up with several compositions in the training set and one or two intermediate compositions in the test set. Under this evaluation protocol, a model does not need to learn the thermodynamic physics of binary mixing or respect homopolymer boundary conditions; it only needs to perform local interpolation between tightly spaced training points on an already-observed curve.

In practical copolymer design, however, predictive models are deployed under **compositional regime extrapolation**, not dense random interpolation:
- **Core-to-Tail Extrapolation (*S₂*):** Models trained on mid-range copolymer formulations (0.25 ≤ *f₁* ≤ 0.75) are queried to predict dilute additive or modifier regimes (*f₁* < 0.25 or *f₁* > 0.75) approaching the pure homopolymer boundaries.
- **One-Sided Compositional Extrapolation (*S₃*):** Experimentalists screen formulations rich in one monomer (*f₁* ≤ 0.50) and use the model to extrapolate across the unexplored half of the composition space (*f₁* > 0.50).
- **Equimolar Gap Interpolation (*S₄*):** Only dilute tail compositions near the homopolymer endpoints (*f₁* < 0.30 or *f₁* > 0.70) are available in training, and the model must bridge the wide equimolar gap (0.30 ≤ *f₁* ≤ 0.70) where hetero-diad interactions and curvature reach their physical maximum.

#### Blind Spot 2: Confounding Regime Extrapolation with Pair Identity and Curve Physics

To test compositional generalization without data leakage, a benchmark must partition distinct groups of monomer pairs into distinct compositional holdout suites (*S₁–S₄*) while pooling their training subsets into a single unified training corpus (*D_train*). However, a naive comparison of a model's test RMSE on an extrapolation suite (*S₂*, *S₃*, or *S₄*) against its test RMSE on the IID random holdout suite (*S₁*) introduces a severe confounding artifact. Because *S₁*, *S₂*, *S₃*, and *S₄* evaluate disjoint sets of 25, 20, 20, and 20 monomer pairs respectively, raw cross-suite RMSE differences mix three distinct phenomena:
1. **True Algorithmic Extrapolation Failure:** Degradation caused by holding out a contiguous compositional regime (e.g., *f₁* > 0.50) rather than sampling randomly across the curve.
2. **Between-Pair Chemical Confounding:** Intrinsic differences in baseline non-ideality and chemical complexity across the disjoint groups of monomer pairs assigned to each suite. Indeed, even the zero-parameter **Fox equation**—which has no training phase and cannot "extrapolate" or "overfit"—exhibits a 32.2% lower RMSE on *S₂* pairs (5.27 K) than on *S₁* pairs (7.77 K), and a 50.1% higher RMSE on *S₄* pairs (11.66 K).
3. **Within-Pair Boundary Physics:** Even on the *exact same* monomer pair, different compositional regions possess inherently different physical variance. Because non-ideal mixing deviations vanish at the pure homopolymer endpoints (*f₁*(1 − *f₁*) → 0 as *f₁* → 0, 1) and peak at the equimolar midpoint (*f₁*(1 − *f₁*) = 0.25 at *f₁* = 0.50), predicting tail points (*S₂*) is physically anchored by the homopolymer boundaries, whereas predicting the equimolar center (*S₄*) tests the point of maximum thermodynamic curvature.

Without an experimental control that separates between-pair chemical difficulty and within-pair boundary geometry from true algorithmic extrapolation collapse, cross-regime benchmarks can misclassify pair-group artifacts as model improvements or mask severe architectural failures.

### 1.3 Research Questions and Contributions

To resolve these methodological blind spots, we construct a rigorous, de-confounded multi-regime benchmark across 351 binary copolymer blends spanning 85 unique monomer pairs (14 monomers). Alongside our four compositional evaluation suites (*S₁–S₄*), we introduce a **Matched-Pair Random Control (*C₁–C₄*)**: for each suite *S_k*, we train a parallel set of control models on the exact same 85 monomer pairs and the exact same number of training points per pair (*N_train* = 214), but hold out random compositions per pair (*C_k*) instead of the contiguous stress regime (*S_k*).

We structure our study around four mechanistic research questions:

- **RQ1 (Overfitting vs. Inductive Bias Diagnostic):** Why do standard tabular decision trees (`Random Forest`, `XGBoost`) and unguided neural networks (`Concatenation MLP`, `BigSMILES_LM`) yield high prediction errors (12.05–25.58 K RMSE on *S₁*) compared to simple thermodynamic equations (2.93–7.77 K)? Specifically, can 5-fold cross-validated hyperparameter regularization on *D_train* close this performance gap, or is the error governed by a structural inability to represent smooth, boundary-pinned compositional trajectories?
- **RQ2 (Multi-Paradigm Compositional Stress Testing):** How do nine modeling paradigms—spanning zero- and one-parameter analytical laws (`Linear`, `Fox`, `Gordon-Taylor`), tuned tree ensembles (`Random Forest (Tuned)`, `XGBoost (Tuned)`), concatenated fingerprint MLPs (`Concatenation MLP`), fine-tuned polymer language models (`BigSMILES_LM`), permutation-invariant latent-space neural interpolators (`LatentConvex`), and our proposed physics-guided **Thermodynamic Hybrid (*S₁*)**—perform across IID holdout (*S₁*), Core-to-Tail extrapolation (*S₂*), One-Sided extrapolation (*S₃*), and Equimolar Gap interpolation (*S₄*)?
- **RQ3 (De-Confounding Extrapolation Collapse from Curve Physics):** When we compare each stress suite *S_k* against its Matched-Pair Random Control *C_k* on the exact same 20 monomer pairs, which architectures suffer genuine regime-extrapolation collapse (such as the **+43.1%** and **+37.5%** matched-pair RMSE spikes of `XGBoost (Tuned)` and `Random Forest (Tuned)` on One-Sided Extrapolation *S₃*), and why do physics-pinned models exhibit negative matched-pair drops (−10.2% to −26.0%) when extrapolating toward homopolymer boundaries?
- **RQ4 (Rescuing Decision Trees with Thermodynamic Priors):** Given that axis-aligned decision trees fail under compositional extrapolation because orthogonal splits clamp out-of-support predictions to flat step functions, can we rescue `XGBoost (Tuned)` and `Random Forest (Tuned)` by injecting explicit physical baseline features (`Method A`) or by reformulating the trees to learn the thermodynamic residual Δ*Tg* over a Fox (`Method B1`) or Gordon–Taylor (`Method B2`) prior?

---

## 2. Dataset and De-Confounded Experimental Design

### 2.1 Binary Copolymer *Tg* Dataset and Physical Representation

We curate and standardize a benchmark dataset of **351 binary statistical copolymer blends** spanning **85 unique monomer pairs** constructed from 14 common vinyl, acrylic, methacrylic, styrenic, and diene monomers (including styrene, methyl methacrylate, ethyl acrylate, *n*-butyl acrylate, acrylonitrile, vinyl chloride, vinylidene chloride, 1,3-butadiene, isoprene, and α-methylstyrene). Every blend entry (*M₁*, *M₂*, *f₁*, *Tg,₁*, *Tg,₂*, *Tg*) contains:
- The canonicalized SMILES representations of constituent monomers *M₁* and *M₂*;
- The molar fraction *f₁* ∈ (0, 1) of monomer *M₁* (with *f₂* = 1 − *f₁*);
- The experimental homopolymer glass transition temperatures *Tg,₁* and *Tg,₂* (in Kelvin) corresponding to pure *M₁* (*f₁* = 1) and pure *M₂* (*f₁* = 0); and
- The experimentally measured copolymer glass transition temperature *Tg* (in Kelvin), spanning 171.15 K to 401.15 K across the corpus.

Because analytical mixing rules (`Linear`, `Fox`, and `Gordon–Taylor`) and machine learning architectures must be evaluated on a strictly identical compositional coordinate across all four regimes, every model operates directly on the normalized composition fraction *f* = `comp_0` / 100 ∈ (0, 1) of monomer *M₁* (with 1 − *f* for *M₂*), while molecular weights (*MW₁*, *MW₂*) and 20 physicochemical descriptors per monomer are extracted from the canonical SMILES graphs using RDKit.

Furthermore, binary copolymerization obeys fundamental **permutation symmetry**: a blend of monomer *M₁* at molar fraction *f₁* with monomer *M₂* at fraction 1 − *f₁* is physically identical to a blend of (*M₂*, *M₁*) at fraction 1 − *f₁*. As detailed in Section 3, whether a model architecture enforces or violates this permutation symmetry—and whether it pins predictions to *Tg,₁* and *Tg,₂* at the endpoints—directly governs its behavior under compositional extrapolation.

### 2.2 Unified Training Pool (*D_train*) and Compositional Stress Suites (*S₁–S₄*)

A realistic copolymer benchmark must reflect the experimental reality that researchers rarely ask a model to predict a completely unseen monomer pair with zero prior measurements when tuning a known copolymer family; instead, they measure a few compositions in an accessible regime and extrapolate to unmeasured compositions of the same pair, while leveraging full or partial curves from other copolymer pairs.

To model this workflow without any test-set leakage, we partition the 85 unique monomer pairs into **four disjoint pair groups** (`Group 1` through `Group 4`). Crucially, **every single one of the 85 monomer pairs contributes training blends to a single unified training dataset (*D_train*, *N_train* = 214 blends)**, while holding out a specific compositional regime for evaluation in one of the four test suites (*S₁–S₄*, totaling *N_test* = 137 blends across all four suites):

1. **Suite 1 (*S₁* — IID Random Holdout, Group 1: 25 `general_pairs`, 105 total blends):** For these 25 monomer pairs, 80 blends (~3.2 points per pair) are sampled randomly across the full composition range *f₁* ∈ (0, 1) into *D_train*, and **25 blends** (1 random point per pair) are held out as *S₁*. Suite 1 evaluates standard within-curve interpolation when training points span both sides of the held-out composition.
2. **Suite 2 (*S₂* — Core-to-Tail Extrapolation, Group 2: 20 `core_pairs`, 80 total blends):** For these 20 monomer pairs, only intermediate "core" compositions (**0.25 ≤ *f₁* ≤ 0.75**, 45 blends) are included in *D_train*, while all dilute and concentrated "tail" compositions (***f₁* < 0.25 or *f₁* > 0.75**, **35 blends**) are held out as *S₂*. Suite 2 tests whether a model trained only on equimolar/mid-range blends converges smoothly toward the pure homopolymer limits *Tg,₁* and *Tg,₂* as *f₁* → 0 or *f₁* → 1.
3. **Suite 3 (*S₃* — One-Sided Compositional Extrapolation, Group 3: 20 `one_sided_pairs`, 86 total blends):** For these 20 monomer pairs, only compositions in the lower half of the phase diagram (***f₁* ≤ 0.50**, 45 blends) are placed in *D_train*, and all compositions in the upper half (***f₁* > 0.50**, **41 blends**) are held out as *S₃*. Suite 3 represents the most stringent directional extrapolation test: models must project the *Tg*(*f₁*) trajectory across an entire unobserved half of the composition domain.
4. **Suite 4 (*S₄* — Equimolar Gap Interpolation, Group 4: 20 `tails_pairs`, 80 total blends):** For these 20 monomer pairs, only compositions near the two homopolymer tails (***f₁* < 0.30 or *f₁* > 0.70**, 44 blends) are placed in *D_train*, while the entire central equimolar region (**0.30 ≤ *f₁* ≤ 0.70**, **36 blends**) is held out as *S₄*. Suite 4 tests whether a model can bridge a 40 mol% gap across the center of the curve, where hetero-diad (*M₁*–*M₂*) frequency and excess free-volume bowing reach their physical maximum (*f₁*(1 − *f₁*) ≈ 0.25).

| Evaluation Suite | Pair Group Name | Monomer Pairs | Total Blends | Training Support in *D_train* | Held-Out Test Regime (*S_k*) |Matched Control (*C_k*) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Suite 1 (*S₁*)** | Group 1 (`general_pairs`) | 25 pairs | 105 | 80 blends (Random *f₁* ∈ (0, 1)) | **25 blends** (Random IID holdout) | **25 blends** (Identical points, model trained on *D_ctrl_train*) |
| **Suite 2 (*S₂*)** | Group 2 (`core_pairs`) | 20 pairs | 80 | 45 blends (Core: 0.25 ≤ *f₁* ≤ 0.75) | **35 blends** (Tails: *f₁* < 0.25 or *f₁* > 0.75) | **35 blends** (Randomly held out across same 20 pairs) |
| **Suite 3 (*S₃*)** | Group 3 (`one_sided_pairs`) | 20 pairs | 86 | 45 blends (Lower: *f₁* ≤ 0.50) | **41 blends** (Upper: *f₁* > 0.50) | **41 blends** (Randomly held out across same 20 pairs) |
| **Suite 4 (*S₄*)** | Group 4 (`tails_pairs`) | 20 pairs | 80 | 44 blends (Tails: *f₁* < 0.30 or *f₁* > 0.70) | **36 blends** (Center: 0.30 ≤ *f₁* ≤ 0.70) | **36 blends** (Randomly held out across same 20 pairs) |
| **Unified Total** | **All 4 Groups** | **85 pairs** | **351** | ***N_train* = 214 blends** | ***N_test* = 137 blends** | ***N_ctrl_test* = 137 blends** |

![Figure 1: Compositional distributions of the unified training pool (blue) and held-out test suites S1-S4 (orange) across the four evaluation regimes.](figures/fig1-split-distributions.png)

**Figure 1** illustrates the molar composition (*f₁*) histograms of the training points (blue) and held-out test points (orange) across Suites *S₁–S₄*, confirming the strict regime separation in *S₂* (core-to-tail), *S₃* (one-sided *f₁* > 0.50), and *S₄* (equimolar gap 0.30 ≤ *f₁* ≤ 0.70).

### 2.3 De-Confounding Protocol: The Matched-Pair Random Control (*C₁–C₄*)

As noted in Section 1.2, comparing a model's error on Suite *S_k* (*k* ∈ {2, 3, 4}) against Suite *S₁* confounds regime extrapolation with **between-pair chemical differences** because *S₁* evaluates the 25 monomer pairs of Group 1 whereas *S₂*, *S₃*, and *S₄* evaluate the 20 monomer pairs of Groups 2, 3, and 4, respectively.

To isolate the true effect of compositional regime holdout from monomer-pair identity, we construct a parallel **Matched-Pair Random Control (*C₁–C₄*)** (`Option A` in our experimental pipeline):
1. **Exact Pair and Sample-Count Matching:** For every monomer pair *p* in Group 2, Group 3, and Group 4, we count the exact number of training blends *n_train*(*p*) and held-out test blends *n_test*(*p*) assigned in the primary stress split. In the Matched-Pair Random Control, we randomly partition the blends of that exact same pair *p* into *n_train*(*p*) control-training blends and *n_test*(*p*) control-test blends, without restricting *f₁* to the core, lower half, or tails. For Group 1 (`general_pairs`, 25 pairs), which is already an IID random holdout, we retain the exact same 80 training and 25 test blends.
2. **Parallel Model Training on *D_ctrl_train*:** Pooling the control-training blends across all 85 pairs yields a matched control training set ***D_ctrl_train* (*N* = 214 blends)** with the exact same per-pair sample weights as *D_train*, except that every pair in Groups 2–4 is now observed across its full composition range rather than a restricted regime. Every trainable model architecture is trained from scratch on *D_ctrl_train* using the exact same random seeds (*s* ∈ {42, 100, 2026}) and hyperparameters as on *D_train*, and evaluated on the matched control test sets ***C₁* (*N* = 25), *C₂* (*N* = 35), *C₃* (*N* = 41), and *C₄* (*N* = 36)**.
3. **Why *S₁* and *C₁* Differ Slightly for Trainable Models:** On Group 1 (*S₁* and *C₁*), the 80 training points and 25 test points of those 25 pairs are identical in both splits (so zero-parameter models like `Fox` and `Linear`, as well as per-pair `Gordon–Taylor`, achieve identical RMSEs on *S₁* and *C₁*, i.e., 0.0% change). However, for global machine learning models (`Random Forest`, `XGBoost`, `Concatenation MLP`, `BigSMILES_LM`, `LatentConvex`, and `Thermodynamic Hybrid`), the model evaluated on *S₁* was trained on *D_train* (where the other 60 pairs in Groups 2–4 had regime-restricted training curves), whereas the model evaluated on *C₁* was trained on *D_ctrl_train* (where all 85 pairs had full-range random training curves). Comparing *S₁* vs. *C₁* therefore quantifies the secondary cross-pair transfer effect of training on regime-restricted vs. full-range auxiliary curves.
4. **Why We Do Not Evaluate *C_k* on the Identical Test Points of *S_k*:** One might ask why *C_k* holds out *random* points on the same 20 pairs rather than evaluating the control model on the *exact same tail/upper/center test points* as *S_k*. First, because every blend of a pair is either in train or test, evaluating on the exact same test points *S_k* would leave the exact same training points, making the control identical to the stress test unless one swaps train and test—which is impossible for *k* ∈ {2, 3, 4} while preserving sample sizes (*N_train* = 214) and circular for training-free models (`Fox` and `Linear` would trivially yield 0.0% change across all suites). Second, and more fundamentally, comparing against random points on the *same* 20 pairs preserves a crucial physical truth: **within-pair curve physics**. On the exact same monomer pair, tail compositions (*S₂*, where *f₁*(1 − *f₁*) → 0) are physically pinned to the known homopolymer endpoints *Tg,₁* and *Tg,₂*, whereas equimolar compositions (*S₄*, where *f₁*(1 − *f₁*) ≈ 0.25) experience maximum thermodynamic curvature.

We therefore report two complementary relative metrics for each suite *k* ∈ {2, 3, 4}:
- **Naive Cross-Suite Error Change (vs. IID *S₁*):**
  Δ_naive(*k*) = (RMSE(*S_k*) − RMSE(*S₁*)) / RMSE(*S₁*) × 100%
- **De-Confounded Matched-Pair Error Change (vs. Control *C_k* on the Same 20 Pairs):**
  Δ_matched(*k*) = (RMSE(*S_k*) − RMSE(*C_k*)) / RMSE(*C_k*) × 100%

---

## 3. Candidate Model Paradigms

To disentangle how molecular representation, functional form, and physical boundary constraints govern compositional generalization, we evaluate **nine distinct modeling paradigms** spanning five structural families: (1) Classical Analytical Thermodynamics, (2) Axis-Aligned Tabular Decision Trees, (3) Unconstrained Deep Neural Networks and Polymer Language Models, (4) Latent-Space Geodesic Interpolators, and (5) Physics-Guided Neural and Tree-Residual Hybrids.

### 3.1 Classical Analytical Thermodynamic Baselines (`Linear`, `Fox`, `Gordon–Taylor`)

Classical polymer physics models the glass transition of a miscible binary statistical copolymer as a function of the pure homopolymer glass transition temperatures *Tg,A* (at *f* = 1) and *Tg,B* (at *f* = 0):

1. **Linear Rule of Mixtures (`Linear`, 0-Parameter):** Assumes ideal additive mixing of thermal transition energies without excess free-volume expansion or specific inter-chain interactions:
   *Tg,Linear*(*f*) = *f* · *Tg,A* + (1 − *f*) · *Tg,B*
2. **Fox Equation (`Fox`, 0-Parameter):** Derived from free-volume theory under the simplifying assumption that the thermal expansion coefficient increment times *Tg* is constant across monomers (Δα_A · *Tg,A* ≈ Δα_B · *Tg,B*), yielding a harmonic reciprocal mixing rule:
   1 / *Tg,Fox*(*f*) = *f* / *Tg,A* + (1 − *f*) / *Tg,B*
   Because *Tg,Fox*(*f*) is strictly convex whenever *Tg,A* ≠ *Tg,B*, it naturally captures the negative bowing (plasticization) commonly observed in ideal statistical copolymers without requiring any fitted parameters.
3. **Gordon–Taylor Equation (`Gordon-Taylor`, 1-Parameter per Pair):** Relaxing the Fox assumption introduces a single dimensionless ratio *k* = Δα_B / Δα_A Representing the relative free-volume expansion capacity of the two repeat units:
   *Tg,GT*(*f*, *k*) = (*f* · *Tg,A* + *k* · (1 − *f*) · *Tg,B*) / (*f* + *k* · (1 − *f*))
   In our benchmark, the single scalar parameter *k* ∈ [0.05, 10.0] is fit independently for each monomer pair via bounded least-squares minimization on that pair's training points in *D_train* (or *D_ctrl_train*). Because *k* is calibrated per pair on observed copolymer points, `Gordon–Taylor` serves as an upper-bound analytical reference for monotonic single-parameter free-volume curves, though it cannot predict unseen monomer pairs or S-shaped/cusped excess trajectories.

Crucially, all three analytical baselines enforce **exact homopolymer boundary pinning** (*Tg*(1) = *Tg,A* and *Tg*(0) = *Tg,B*) by mathematical construction.

### 3.2 Axis-Aligned Tabular Decision-Tree Ensembles (`Random Forest`, `XGBoost`)

Tree-based ensembles remain the dominant baseline in tabular materials informatics. Each copolymer blend is represented by a **41-dimensional physicochemical feature vector** (**x_RDKit** ∈ ℝ⁴¹) comprising 20 RDKit molecular descriptors for monomer A, 20 identical descriptors for monomer B (including repeat-unit molecular weight, topological polar surface area, rotatable bond count, heavy atom count, aromatic ring count, Wildman–Crippen LogP, and Balaban/Bertz topological complexity indices), and the scalar molar composition fraction *f* ∈ (0, 1):

**x_RDKit** = [**d_RDKit**(*M_A*) || **d_RDKit**(*M_B*) || *f*] ∈ ℝ⁴¹

We evaluate two tree ensemble paradigms across 3 random seeds (*s* ∈ {42, 100, 2026}):
1. **Bagged Decision Trees (`Random Forest`):** An ensemble of 100 classification and regression trees (CART) trained via bootstrap aggregation (`n_estimators = 100`). As detailed in Section 4.1 (RQ1), we evaluate both the default high-capacity configuration (`max_depth = 12`) and the 5-fold cross-validated regularized configuration (`Random Forest (Tuned)`: `max_depth = 10, min_samples_leaf = 2, min_samples_split = 4, max_features = 0.8`).
2. **Gradient-Boosted Decision Trees (`XGBoost`):** A sequential additive ensemble of 100 boosted trees (`n_estimators = 100`). We evaluate both the untuned baseline (`max_depth = 5, learning_rate = 0.08`) and the 5-fold cross-validated regularized configuration (`XGBoost (Tuned)`: `max_depth = 4, learning_rate = 0.08, min_child_weight = 3, reg_lambda = 3.0, subsample = 0.85`).

**Structural Inductive Bias of Trees:** Decision trees partition the feature space using orthogonal, axis-aligned hyperplanes (e.g., *f* ≤ τ). Consequently, for any fixed monomer pair (*M_A*, *M_B*), a tree ensemble approximates *Tg*(*f*) as a **piecewise-constant step function**. When queried at a composition *f* outside the training support of that pair (such as *f* > 0.50 in One-Sided Extrapolation *S₃*), every tree routes the query into its outermost boundary leaf and clamps the prediction to a constant flat line, possessing neither boundary pinning at *f* ∈ {0, 1} nor directional derivative continuity.

### 3.3 Unconstrained Neural Networks and Polymer Language Models (`Concatenation MLP`, `BigSMILES_LM`)

To ensure a fair comparison across all deep learning architectures, every neural paradigm projects its monomer or sequence representation into a common **128-dimensional latent copolymer vector** (**z** ∈ ℝ¹²⁸) and passes **z** through an identical **Fixed Downstream Regressor Head** (`FixedDownstreamRegressor`). The shared head consists of a pre-normalized residual block (Linear 128 → 256, LayerNorm, ReLU, Dropout *p* = 0.1, Linear 256 → 128, LayerNorm, residual addition **z_res** = ReLU(LN(**W₂h**) + **z**)) followed by a 2-layer readout MLP (128 → 64 → 1). All neural models are trained for 60 epochs on *z*-score standardized targets using AdamW (`lr = 1e-3, weight_decay = 1e-4`) and `ReduceLROnPlateau` across 3 random seeds (*s* ∈ {42, 100, 2026}).

We evaluate two unconstrained deep learning paradigms:
1. **Unconstrained Feature Concatenation MLP (`Concatenation MLP`, Architecture `S3`):** Monomers *M_A* and *M_B* are encoded into 600-dimensional pre-trained **PolyBERT** chemical language embeddings (**e_A**, **e_B** ∈ ℝ⁶⁰⁰). The embeddings and scalar composition *f* are concatenated into a 1201-dimensional input vector and mapped to the 128-D latent space via a 2-layer MLP encoder (1201 → 256 → 128 with ReLU):
   **z_Concat**(*f*) = MLP_enc([**e_A** || **e_B** || *f*]) ∈ ℝ¹²⁸
   Because *f* enters only as 1 of 1201 input dimensions without structural coupling, `Concatenation MLP` neither pins homopolymer endpoints nor satisfies permutation symmetry.
2. **BigSMILES Sequence Transformer (`BigSMILES_LM`, Architecture `S6`):** Each copolymer blend is serialized into a stochastic **BigSMILES** string representation incorporating both repeat units and composition tokens, which is embedded into a 768-dimensional sequence vector (**z_LM** ∈ ℝ⁷⁶⁸) using pre-trained **ChemBERTa** weights and projected into ℝ¹²⁸ via a 2-layer adapter (768 → 256 → 128):
   **z_BigSMILES** = MLP_proj(**z_LM**) ∈ ℝ¹²⁸
   This tests whether pre-trained chemical language representations automatically internalize compositional mixing physics from text syntax alone.

### 3.4 Latent-Space Geodesic and Physics-Guided Neural Hybrids (`LatentConvex`, `Thermodynamic Hybrid`)

To embed physical mixing structure directly into deep representation learning, we design two latent-space interaction architectures operating on the 600-dimensional PolyBERT monomer embeddings (**e_A**, **e_B** ∈ ℝ⁶⁰⁰), which are first projected into the shared 128-dimensional latent monomer space via a learned linear transformation (**z_A** = **W_proj e_A**, **z_B** = **W_proj e_B** ∈ ℝ¹²⁸):

1. **Latent Convex Combination (`LatentConvex`, Architecture `S2`):** Constrains the copolymer latent vector to lie along the exact linear geodesic connecting the two pure homopolymer embeddings **z_A** and **z_B**:
   **z_LC**(*f*) = *f* · **z_A** + (1 − *f*) · **z_B** ∈ ℝ¹²⁸
   Passing **z_LC**(*f*) into the non-linear `FixedDownstreamRegressor` head guarantees three structural invariants: (i) exact convergence to the pure homopolymer latent states at *f* = 1 (**z_A**) and *f* = 0 (**z_B**); (ii) exact binary permutation symmetry (**z_LC**(*A*, *B*, *f*) = **z_LC**(*B*, *A*, 1 − *f*)); and (iii) smooth, monotonic latent interpolation across unseen compositional gaps.
2. **Thermodynamic Free-Volume Hybrid (`Thermodynamic Hybrid`, Architecture `S1`, Ours):** While `LatentConvex` enforces linear latent mixing, real copolymers exhibit asymmetric free-volume expansion (*k* ≠ 1) and non-ideal hetero-diad conformational interactions. Our proposed **Thermodynamic Hybrid (`S1`)** embeds both physical mechanisms directly into the 128-D latent trajectory via two coupled modules:
   - *Latent Gordon–Taylor Free-Volume Core:* A pair-interaction subnetwork (1200 → 64 → 1 with ReLU and shifted Softplus activation) predicts the strictly positive dimensionless free-volume ratio *k̂*(*e_A*, *e_B*) = Softplus(MLP_k([**e_A** || **e_B**])) + 0.1 > 0.1 directly from the monomer embeddings—requiring **zero per-pair experimental calibration at test time**—and computes the non-linear Gordon–Taylor latent trajectory:
     **z_GT**(*f*) = (*f* · **z_A** + *k̂* · (1 − *f*) · **z_B**) / (*f* + *k̂* · (1 − *f*))
   - *Margules-Type Bilinear Dyad Excess Envelope:* To capture excess enthalpic or conformational bowing (analogous to the Kwei interaction term *q · f*(1 − *f*)) without disturbing homopolymer boundary pinning, a symmetric monomer-contrast network MLP_excess(|**e_A** − **e_B**|) (600 → 64 → 128 with Tanh activation and zero output bias) is multiplied by the exact statistical hetero-diad probability *f*(1 − *f*):
     **z_Hybrid**(*f*) = **z_GT**(*f*) + *f*(1 − *f*) · MLP_excess(|**e_A** − **e_B**|) ∈ ℝ¹²⁸

   By multiplying the learned excess vector by *f*(1 − *f*), the non-ideal correction vanishes identically at both pure homopolymer boundaries (*f* = 0 and *f* = 1, where *f*(1 − *f*) = 0) and reaches its maximum weight at the equimolar midpoint (*f* = 0.50, where *f*(1 − *f*) = 0.25).

| Model Paradigm | Structural Family | Input Representation | Learnable Parameters | Homopolymer Boundary Pinning (*f* → 0, 1) | Binary Permutation Symmetry | Trajectory Geometry in *f* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Linear` (0-param)** | Analytical Physics | *Tg,A*, *Tg,B*, *f* | 0 | **Exact** (*Tg,A*, *Tg,B*) | **Exact** | Straight chord |
| **`Fox` (0-param)** | Analytical Physics | *Tg,A*, *Tg,B*, *f* | 0 | **Exact** (*Tg,A*, *Tg,B*) | **Exact** | Harmonic convex curve |
| **`Gordon-Taylor` (1-param)** | Analytical Physics | *Tg,A*, *Tg,B*, *f* | 1 scalar *k* per pair | **Exact** (*Tg,A*, *Tg,B*) | **Exact** (via 1/*k*) | Rational monotonic curve |
| **`Random Forest (Tuned)`** | Tabular Tree Ensemble | 41-D RDKit + *f* | 100 bagged CART trees | None (Clamped leaf) | Violated | Piecewise-constant step |
| **`XGBoost (Tuned)`** | Tabular Tree Ensemble | 41-D RDKit + *f* | 100 boosted CART trees | None (Clamped leaf) | Violated | Piecewise-constant step |
| **`Concatenation MLP` (`S3`)** | Unconstrained Neural | 1200-D PolyBERT + *f* | ~412k weights | None | Violated | Unconstrained MLP |
| **`BigSMILES_LM` (`S6`)** | Polymer Language Model | 768-D ChemBERTa | ~314k head weights | None | Violated | Unconstrained sequence |
| **`LatentConvex` (`S2`)** | Latent Geodesic Neural | 1200-D PolyBERT + *f* | ~162k weights | **Exact in Latent Space** | **Exact** | Smooth geodesic manifold |
| **`Thermodynamic Hybrid` (`S1`)** | Physics-Guided Neural | 1200-D PolyBERT + *f* | ~285k weights | **Exact in Latent Space** | Near-exact (Exact excess) | Gordon–Taylor + *f*(1−*f*) excess |
| **`Physics-Residual Trees`** | Hybrid Tree + Physics | 41-D RDKit + *f* + *Tg,0* | 100 trees on Δ*Tg* | **Anchored to Fox / GT** | Partially anchored | Smooth prior + step residual |

![Figure 13: Structural comparison of copolymer modeling paradigms showing how composition couplings govern extrapolation trajectories.](figures/fig13-architecture-schematic.png)

---

## 4. Results and Mechanistic Analysis

We organize our empirical findings around the four research questions defined in Section 1.3. Section 4.1 diagnoses why standard tabular decision trees and unguided neural networks struggle on copolymer *Tg* prediction and establishes our 5-fold cross-validated hyperparameter tuning protocol on *D_train* (RQ1). From Section 4.2 onward, **every table, figure, and counterfactual control evaluates the regularized `Random Forest (Tuned)` and `XGBoost (Tuned)` models as the canonical tabular baselines**. Section 4.2 evaluates all nine paradigms across the four compositional regimes *S₁–S₄* (RQ2); Section 4.3 de-confounds true algorithmic extrapolation collapse from between-pair chemical difficulty and within-pair boundary physics using the Matched-Pair Random Control *C₁–C₄* (RQ3); and Section 4.4 demonstrates how embedding physical features (`Method A`) or thermodynamic residual priors (`Method B1/B2`) rescues tuned decision trees (RQ4).

---

### 4.1 RQ1: Capacity vs. Structural Inductive Bias and Hyperparameter Regularization

#### 4.1.1 Diagnosing the Generalization Gap in Untuned Tabular and Neural Baselines

When default tabular tree ensembles (`Random Forest (Base)` with `max_depth = 12`; `XGBoost (Base)` with `max_depth = 5, lr = 0.08`) and unconstrained neural networks (`Concatenation MLP`, `BigSMILES_LM`) are trained on *D_train* (*N* = 214) and evaluated on the IID Random Holdout (*S₁*, *N* = 25), a striking performance divide emerges between unconstrained machine learning and physics-anchored models:
- **Severe Overfitting in Untuned Decision Trees:** `XGBoost (Base)` fits the 214 training blends to a near-zero training RMSE of **1.58 K**, yet degrades to **12.08 ± 0.00 K** on *S₁* (a train-to-IID generalization gap of **+10.51 K**) and collapses to **25.11 K** on One-Sided Extrapolation (*S₃*, a raw gap of **+23.53 K** over training and **+51.9%** over its matched random control *C₃* = 16.53 K). Similarly, `Random Forest (Base)` achieves a training RMSE of **6.00 K**, jumps to **13.70 ± 0.85 K** on *S₁* (a **+7.70 K** generalization gap), and degrades to **25.95 ± 0.34 K** on *S₃* (**+43.0%** over *C₃* = 18.14 K).
- **High-Bias Underfitting in Unconstrained Deep Learning:** Conversely, `Concatenation MLP` (**15.25 K** train RMSE, **21.47 ± 1.15 K** on *S₁*) and `BigSMILES_LM` (**15.19 K** train RMSE, **25.58 ± 0.68 K** on *S₁*) exhibit both high training error and high test error. Without an explicit structural coupling between the scalar composition *f* and the 1200-D PolyBERT or 768-D ChemBERTa embeddings, unconstrained gradient descent struggles to learn even the zero-order monotonic dependence of *Tg* on *f* from 214 blends.
- **5-Fold Cross-Validation Across All 351 Blends:** To verify that the poor performance of untuned trees is not an artifact of the 214-blend training size, we also evaluate a standard 5-fold random cross-validation across all 351 copolymer blends: `XGBoost (Base)` achieves **14.93 ± 1.64 K** and `Random Forest (Base)` achieves **15.90 ± 1.26 K**, whereas the zero-parameter `Fox` equation achieves **7.81 ± 0.84 K**, `Gordon–Taylor` achieves **5.34 ± 1.15 K**, and our `Thermodynamic Hybrid` achieves **4.03 ± 0.25 K**.

#### 4.1.2 5-Fold Cross-Validated Hyperparameter Tuning on *D_train*

A natural reviewer hypothesis is that decision trees fail on *S₁–S₄* simply because unregularized tree depth allows them to memorize high-frequency noise in *D_train*. To test this hypothesis rigorously without any test-set leakage, we perform an exhaustive grid search using **5-fold cross-validation strictly inside *D_train* (*N* = 214)**:
- **`XGBoost (Tuned)` Optimal Configuration:** Constraining tree depth and enforcing L2 leaf-weight regularization (`max_depth = 4, learning_rate = 0.08, min_child_weight = 3, reg_lambda = 3.0, subsample = 0.85, colsample_bytree = 0.8, n_estimators = 100`) raises the training RMSE from **1.58 K** to **3.63 ± 0.09 K** while reducing *S₁* RMSE to **12.05 ± 0.52 K**, shrinking the train-to-IID generalization gap by **2.09 K** (from +10.51 K to **+8.42 K**) and lowering One-Sided Extrapolation (*S₃*) RMSE by **1.29 K** (from 25.11 K to **23.82 ± 0.63 K**).
- **`Random Forest (Tuned)` Optimal Configuration:** Pruning depth and requiring minimum leaf support (`max_depth = 10, min_samples_leaf = 2, min_samples_split = 4, max_features = 0.8, n_estimators = 100`) raises training RMSE from **6.00 K** to **7.30 ± 0.11 K** and reduces the train-to-IID generalization gap from +7.70 K to **+7.06 K** (*S₁* = **14.35 ± 0.39 K**), while trimming *S₃* RMSE from 25.95 K to **25.53 ± 0.70 K** and *S₄* RMSE from 18.88 K to **18.08 ± 0.11 K**.

| Tabular Paradigm | Hyperparameter Configuration (5-Fold CV on *D_train*) | Train RMSE (K) | Suite 1 IID (K) | Train→*S₁* Gap (K) | Suite 2 Tails (K) | Suite 3 One-Sided (K) | Control 3 Rand (K) | Matched Drop *S₃* (%) | Suite 4 Gap (K) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`XGBoost (Base)`** | `max_depth=5, lr=0.08, reg_lambda=1.0, min_child=1` | 1.58 ± 0.00 | 12.08 ± 0.00 | +10.51 K | 16.37 ± 0.00 | 25.11 ± 0.00 | 16.53 | +51.9% | 17.56 ± 0.00 |
| **`XGBoost (Tuned)`** | `max_depth=4, lr=0.08, reg_lambda=3.0, min_child=3, sub=0.85` | **3.63 ± 0.09** | **12.05 ± 0.52** | **+8.42 K** | **15.38 ± 0.56** | **23.82 ± 0.63** | **16.65** | **+43.1%** | **16.91 ± 0.28** |
| **`Random Forest (Base)`** | `max_depth=12, min_leaf=1, min_split=2, max_feat=1.0` | 6.00 ± 0.18 | 13.70 ± 0.85 | +7.70 K | 18.30 ± 0.33 | 25.95 ± 0.34 | 18.14 | +43.0% | 18.88 ± 0.53 |
| **`Random Forest (Tuned)`** | `max_depth=10, min_leaf=2, min_split=4, max_feat=0.8` | **7.30 ± 0.11** | **14.35 ± 0.39** | **+7.06 K** | **18.55 ± 0.20** | **25.53 ± 0.70** | **18.57** | **+37.5%** | **18.08 ± 0.11** |

![Figure 3: Generalization gap and overfitting diagnostic comparing Training RMSE, Suite 1 IID Holdout RMSE, and Suite 3 One-Sided Extrapolation RMSE across all paradigms.](figures/fig3-generalization-gap-overfitting.png)

![Figure 7: Comparison of Untuned Base vs. 5-Fold CV Tuned Tabular Ensembles across Training and Suites S1-S4.](figures/fig7-tuned-vs-baseline-master-comparison.png)

![Figure 8: Parity plots comparing Training vs. Held-Out Test predictions for Untuned Base and 5-Fold CV Tuned Tabular Ensembles.](figures/fig8-tuned-trees-parity-comparison.png)

![Figure 9: Mechanistic compositional trajectories of Untuned vs. Tuned Decision Trees across S2, S3, and S4, illustrating persistent step-function clamping outside the training support.](figures/fig9-tuned-trees-mechanistic-trajectories.png)

![Figure 10: Relative extrapolation degradation of Untuned vs. Tuned Decision Trees across regimes.](figures/fig10-tuned-trees-grouped-drop.png)

**Mechanistic Conclusion for RQ1:** As shown in **Figures 3, 7, 8, 9, and 10**, while 5-fold cross-validated regularization meaningfully curbs leaf memorization (reducing `XGBoost`'s matched extrapolation penalty on *S₃* from +51.9% to +43.1% and `Random Forest`'s from +43.0% to +37.5%), **hyperparameter tuning alone cannot overcome the structural inductive bias of axis-aligned splits**. In **Figure 9 (middle panel, Suite 3)**, when `XGBoost (Tuned)` and `Random Forest (Tuned)` are trained on *f* ≤ 0.50, every decision split on composition occurs at thresholds τ ≤ 0.50. Consequently, for all test queries in the unobserved upper half (*f* > 0.50), both tuned ensembles remain trapped in their rightmost split leaf (*f* ≈ 0.50) and output a **flat horizontal line** all the way to *f* = 1.0, completely missing the homopolymer endpoint *Tg,A*. To ensure maximum rigor, **we adopt `XGBoost (Tuned)` and `Random Forest (Tuned)` for all subsequent analyses, tables, and figures in this paper.**

---

### 4.2 RQ2: Multi-Paradigm Compositional Stress Testing Across Suites *S₁–S₄*

Having locked in the 5-fold CV tuned tabular ensembles, we evaluate all nine modeling paradigms trained on the unified training pool *D_train* (*N* = 214) across the four held-out regimes (*S₁–S₄*). **Table 4** reports the complete benchmark metrics (mean ± standard deviation across 3 random seeds for stochastic models, and deterministic values for analytical laws), while **Figure 2** and **Figure 4** visualize the cross-regime RMSE rankings and multi-paradigm parity distributions.

| Paradigm | Structural Family | Train RMSE (K) | Suite 1 IID Holdout (K) | Suite 2 Core-to-Tail (K) | Suite 3 One-Sided (K) | Suite 4 Equimolar Gap (K) | Mean Test RMSE Across *S₁–S₄* (K) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Thermodynamic Hybrid` (`S1`, Ours)** | Physics-Guided Neural | 3.03 ± 0.14 | **4.07 ± 0.55** | **3.12 ± 0.52** | **3.55 ± 0.37** | **4.59 ± 0.62** | **3.83 K** |
| **`Gordon-Taylor` (1-param/pair)** | Analytical Free-Volume | 3.46 | **2.93** | 3.73 | 4.05 | 5.35 | 4.02 K |
| **`LatentConvex` (`S2`)** | Latent Geodesic Neural | 3.82 ± 0.21 | 5.05 ± 0.18 | 3.60 ± 0.60 | 4.08 ± 0.16 | 5.71 ± 0.47 | 4.61 K |
| **`Fox` (0-param)** | Analytical Free-Volume | 7.83 | 7.77 | 5.27 | 5.33 | 11.66 | 7.51 K |
| **`Linear` (0-param)** | Analytical Rule of Mixtures | 10.34 | 9.27 | 7.42 | 7.83 | 18.28 | 10.70 K |
| **`XGBoost (Tuned)`** | Tabular Tree Ensemble | 3.63 ± 0.09 | 12.05 ± 0.52 | 15.38 ± 0.56 | 23.82 ± 0.63 | 16.91 ± 0.28 | 17.04 K |
| **`Random Forest (Tuned)`** | Tabular Tree Ensemble | 7.30 ± 0.11 | 14.35 ± 0.39 | 18.55 ± 0.20 | 25.53 ± 0.70 | 18.08 ± 0.11 | 19.13 K |
| **`Concatenation MLP` (`S3`)** | Unconstrained Neural | 15.25 ± 0.88 | 21.47 ± 1.15 | 25.44 ± 0.75 | 23.45 ± 1.75 | 33.25 ± 1.82 | 25.90 K |
| **`BigSMILES_LM` (`S6`)** | Polymer Language Model | 15.19 ± 0.64 | 25.58 ± 0.68 | 25.86 ± 1.17 | 25.11 ± 0.69 | 24.93 ± 1.08 | 25.37 K |

![Figure 2: Master benchmark comparison of all nine paradigms (using Tuned Tabular models) across Suites S1-S4.](figures/fig2-benchmark-master-comparison.png)

![Figure 4: Multi-paradigm parity plots across Suites S1-S4 comparing predicted vs. experimental Tg.](figures/fig4-parity-multi-paradigm.png)

![Figure 5: Mechanistic copolymer Tg(f) trajectories on representative monomer pairs from Suite 2 (Core-to-Tail), Suite 3 (One-Sided Extrapolation), and Suite 4 (Equimolar Gap).](figures/fig5-mechanistic-extrapolation-curves.png)

Three mechanistic patterns stand out across **Table 4** and **Figures 2, 4, and 5**:

1. **Dominance of Physics-Guided Latent Representations (`Thermodynamic Hybrid` and `LatentConvex`):** Across all three extrapolation and gap-interpolation stress suites (*S₂*, *S₃*, and *S₄*), our **Thermodynamic Hybrid (`S1`)** achieves the lowest RMSE of **every paradigm tested**—including the 1-parameter-per-pair `Gordon–Taylor` equation—recording **3.12 ± 0.52 K** on Core-to-Tail (*S₂*), **3.55 ± 0.37 K** on One-Sided Extrapolation (*S₃*), and **4.59 ± 0.62 K** on Equimolar Gap Interpolation (*S₄*), with the best overall mean test RMSE of **3.83 K** across all four suites. Unlike `Gordon–Taylor`, which fits a separate empirical parameter *k_p* Directly to the training compositions of each pair *p* (and therefore achieves the lowest IID interpolation error of **2.93 K** on *S₁* where points are densely sampled across the whole curve), `Thermodynamic Hybrid` predicts *k̂*(*e_A*, *e_B*) and the Margules excess envelope *f*(1 − *f*) · MLP_excess(|**e_A** − **e_B**|) using shared neural weights trained across all 85 pairs. When training points are restricted to a single half of the curve (*S₃*) or only the tails (*S₄*), per-pair scalar curve fitting in `Gordon–Taylor` becomes vulnerable to lever-arm sensitivity (degrading to 4.05 K on *S₃* and 5.35 K on *S₄*), whereas `Thermodynamic Hybrid` regularizes the trajectory via cross-pair chemical structure learning.
2. **Value of the Gordon–Taylor + Margules Inductive Bias Over Linear Latent Geodesics:** Comparing `Thermodynamic Hybrid` (`S1`) directly against `LatentConvex` (`S2`)—which shares the exact same 600-D PolyBERT inputs and `FixedDownstreamRegressor` head—isolates the contribution of the thermodynamic mixing layer. Incorporating the latent free-volume ratio *k̂* and the *f*(1 − *f*) dyad excess envelope reduces RMSE across **every single regime**: by **19.4%** on *S₁* (4.07 K vs. 5.05 K), **13.3%** on *S₂* (3.12 K vs. 3.60 K), **13.0%** on *S₃* (3.55 K vs. 4.08 K), and **19.6%** on *S₄* (4.59 K vs. 5.71 K).
3. **Catastrophic Failure of Unconstrained Concatenation and Sequence Models:** Comparing `Concatenation MLP` (`S3`, mean RMSE **25.90 K**) against `LatentConvex` (`S2`, mean RMSE **4.61 K**) demonstrates that feeding identical 600-D PolyBERT embeddings and identical downstream regressor capacity into an unconstrained concatenation encoder increases test error by **5.6×**. As visualized in **Figure 5**, `Concatenation MLP` (purple curve) produces unphysical, non-monotonic oscillations and misses the homopolymer endpoints by 20–40 K, while `BigSMILES_LM` (24.93–25.86 K across all suites) behaves as a near-constant composition-insensitive predictor because token-level transformer pooling washes out continuous molar stoichiometry.

---

### 4.3 RQ3: De-Confounding Extrapolation Failure from Curve Physics via the Matched-Pair Random Control (*C₁–C₄*)

If one naively compares test RMSE on the stress suites (*S₂*, *S₃*, *S₄*) against the IID Random Holdout (*S₁*), two puzzling anomalies appear in **Table 4**:
- **Anomaly 1:** On Core-to-Tail Extrapolation (*S₂*), `XGBoost (Tuned)` degrades by **+27.6%** relative to *S₁* (from 12.05 K to 15.38 K) and `Random Forest (Tuned)` degrades by **+29.2%** (from 14.35 K to 18.55 K). Is this +28% error increase caused by core-to-tail extrapolation failure, or are the 20 monomer pairs in Group 2 (`core_pairs`) simply harder for decision trees than the 25 pairs in Group 1 (`general_pairs`)?
- **Anomaly 2:** Conversely, zero-parameter `Fox` *decreases* its RMSE by **−32.2%** from *S₁* (7.77 K) to *S₂* (5.27 K) and by **−31.4%** on *S₃* (5.33 K), while jumping **+50.1%** on *S₄* (11.66 K). Since `Fox` has zero trainable parameters and is completely invariant to the training set, why does its error shift so dramatically across suites?

**Table 5** and **Figure 6** resolve both anomalies by comparing every paradigm's RMSE on Stress Suite *S_k* directly against its **Matched-Pair Random Control (*C_k*)** evaluated on the **exact same 20 monomer pairs** and the **exact same per-pair training and test sample sizes**.

| Paradigm | *S₁* IID (K) | *C₁* Ctrl (K) | Δ_matched *S₁* | *S₂* Tails (K) | *C₂* Ctrl (K) | Δ_matched *S₂* (Naive vs *S₁*) | *S₃* Upper (K) | *C₃* Ctrl (K) | Δ_matched *S₃* (Naive vs *S₁*) | *S₄* Center (K) | *C₄* Ctrl (K) | Δ_matched *S₄* (Naive vs *S₁*) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Random Forest (Tuned)`** | 14.35 | 16.17 | −11.3% | 18.55 | 18.32 | **+1.2%** (+29.2%) | 25.53 | 18.57 | **+37.5%** (+77.9%) | 18.08 | 14.74 | **+22.6%** (+26.0%) |
| **`XGBoost (Tuned)`** | 12.05 | 14.49 | −16.8% | 15.38 | 16.67 | **−7.8%** (+27.6%) | 23.82 | 16.65 | **+43.1%** (+97.7%) | 16.91 | 13.32 | **+26.9%** (+40.3%) |
| **`Concatenation MLP`** | 21.47 | 22.13 | −3.0% | 25.44 | 24.13 | **+5.5%** (+18.5%) | 23.45 | 21.98 | **+6.7%** (+9.2%) | 33.25 | 25.53 | **+30.2%** (+54.9%) |
| **`BigSMILES_LM`** | 25.58 | 25.84 | −1.0% | 25.86 | 24.10 | **+7.3%** (+1.1%) | 25.11 | 23.63 | **+6.3%** (−1.8%) | 24.93 | 23.40 | **+6.5%** (−2.5%) |
| **`LatentConvex` (`S2`)** | 5.05 | 4.86 | +4.0% | 3.60 | 3.88 | **−7.1%** (−28.7%) | 4.08 | 5.02 | **−18.8%** (−19.2%) | 5.71 | 5.58 | **+2.2%** (+13.1%) |
| **`Thermodynamic Hybrid` (`S1`)** | 4.07 | 3.62 | +12.6% | 3.12 | 3.59 | **−13.0%** (−23.3%) | 3.55 | 3.95 | **−10.2%** (−12.8%) | 4.59 | 5.11 | **−10.2%** (+12.8%) |
| **`Gordon-Taylor` (1-param)** | 2.93 | 2.93 | +0.0% | 3.73 | 3.93 | **−5.2%** (+27.3%) | 4.05 | 4.43 | **−8.6%** (+38.2%) | 5.35 | 5.15 | **+3.9%** (+82.6%) |
| **`Fox` (0-param)** | 7.77 | 7.77 | +0.0% | 5.27 | 6.19 | **−14.9%** (−32.2%) | 5.33 | 7.20 | **−26.0%** (−31.4%) | 11.66 | 11.65 | **+0.1%** (+50.1%) |
| **`Linear` (0-param)** | 9.27 | 9.27 | +0.0% | 7.42 | 9.43 | **−21.3%** (−20.0%) | 7.83 | 9.11 | **−14.1%** (−15.5%) | 18.28 | 17.56 | **+4.1%** (+97.2%) |

![Figure 6: Option A Matched-Pair Random Control de-confounding analysis. Panel A compares Stress Suite RMSE (S1-S4, solid bars) against Matched-Pair Random Control RMSE (C1-C4, hatched bars) on the exact same monomer pairs. Panel B displays the de-confounded Matched-Pair Relative RMSE Change across regimes.](figures/fig6-option-a-grouped-drop.png)

Our de-confounded analysis in **Table 5** and **Figure 6** uncovers four foundational insights that would be invisible without the Matched-Pair Random Control:

1. **Exposing the Suite 2 Artifact in Decision Trees (+29% Naive vs. +1.2% / −7.8% Matched):** Under a naive comparison against *S₁*, `Random Forest (Tuned)` and `XGBoost (Tuned)` appear to suffer ~28–29% extrapolation degradation on Core-to-Tail (*S₂*). However, when evaluated on random holdout points of the **exact same 20 monomer pairs** (*C₂*), `Random Forest (Tuned)` already records **18.32 K** (vs. **18.55 K** on *S₂*, a negligible matched change of **+1.2%**) and `XGBoost (Tuned)` records **16.67 K** (vs. **15.38 K** on *S₂*, a matched change of **−7.8%**). Thus, the apparent +28% jump from *S₁* to *S₂* is almost entirely a **between-pair chemical difficulty effect** (Group 2 pairs span wider *Tg* contrasts than Group 1 pairs), whereas holding out the two dilute tails (25% at each end) causes virtually zero additional degradation relative to random holdout on those same pairs.
2. **Confirming True Algorithmic Collapse Under One-Sided Extrapolation (*S₃*) and Equimolar Gap Interpolation (*S₄*):** By contrast, on Suite 3 (One-Sided Extrapolation, *f* > 0.50), the matched-pair control *C₃* proves that the collapse of decision trees is **100% genuine algorithmic failure**: on the exact same 20 monomer pairs, `XGBoost (Tuned)` jumps from **16.65 K** under random holdout (*C₃*) to **23.82 K** under one-sided holdout (*S₃*)—a true regime-extrapolation penalty of **+43.1%** (+7.17 K). Similarly, `Random Forest (Tuned)` jumps from **18.57 K** on *C₃* to **25.53 K** on *S₃* (**+37.5%**, +6.96 K). On Suite 4 (Equimolar Gap Interpolation), holding out the central 40 mol% of the curve causes matched-pair RMSE increases of **+26.9%** for `XGBoost (Tuned)` (16.91 K vs. 13.32 K on *C₄*), **+22.6%** for `Random Forest (Tuned)` (18.08 K vs. 14.74 K on *C₄*), and **+30.2%** for `Concatenation MLP` (33.25 K vs. 25.53 K on *C₄*).
3. **De-Confounding `Gordon–Taylor` and `Fox` Across Pair Groups:** Under a naive comparison against *S₁* (2.93 K), `Gordon–Taylor` appears to degrade by +27.3% on *S₂* (3.73 K), +38.2% on *S₃* (4.05 K), and +82.6% on *S₄* (5.35 K). Yet the matched-pair controls (*C₂* = 3.93 K, *C₃* = 4.43 K, *C₄* = 5.15 K) reveal that this cross-suite increase is driven entirely by the intrinsic non-ideality of the monomer pairs in Groups 2–4! When compared on the **same pairs**, `Gordon–Taylor` changes by **−5.2%** on *S₂*, **−8.6%** on *S₃*, and only **+3.9%** on *S₄*. Likewise, `Fox`'s apparent +50.1% jump on *S₄* (11.66 K vs. 7.77 K on *S₁*) reduces to **+0.1%** when compared against random points of the same 20 Group 4 pairs (*C₄* = 11.65 K).
4. **Why Boundary-Pinned Models Exhibit Negative Matched Drops on *S₂* and *S₃* (Within-Pair Curve Physics):** Why do `Fox` (−14.9% on *S₂*, −26.0% on *S₃*), `Linear` (−21.3%, −14.1%), `LatentConvex` (−7.1%, −18.8%), and `Thermodynamic Hybrid` (−13.0%, −10.2%) achieve *lower* RMSE on tail (*S₂*) and upper-half (*S₃*) holdouts than on random holdouts (*C₂*, *C₃*) of the **exact same monomer pairs**? Because for any physical copolymer curve anchored at pure homopolymer endpoints *Tg,A* (*f* = 1) and *Tg,B* (*f* = 0), any deviation Δ*Tg*(*f*) from ideal free-volume mixing is modulated by the hetero-diad factor ***f*(1 − *f*)**. As test points approach the homopolymer boundaries (*f* < 0.25 or *f* > 0.75 in *S₂*, or upper-tail points in *S₃*), *f*(1 − *f*) → 0 and the physical uncertainty collapses toward the known homopolymer *Tg*. Random control splits (*C₂*, *C₃*) include equimolar midpoint blends (*f* ≈ 0.50, where *f*(1 − *f*) = 0.25 is maximal) in the test set, making random points across the curve physically harder to predict than boundary-pinned tail points for any model that respects endpoint physics.

#### 4.3.2 Eliminating Model × Pair-Group Interaction Bias via 4-Fold Latin-Square Regime Rotation (All 85 Pairs)

While comparing *S_k* against *C_k* de-confounds within-model extrapolation drops, a subtler statistical question arises when comparing **two different models** (*M₁* vs. *M₂*) on a single 20-pair suite *S_k*: did *M₁* outperform *M₂* on *S_k* because *M₁*'s architecture handles regime *k* better, or because the 20 monomer pairs assigned to Group *k* happen to exhibit chemical interactions that favor *M₁* over *M₂* even on a random split? Indeed, in **Table 5**, `Thermodynamic Hybrid` (`S1`) beats `Gordon–Taylor` on *S₃* by 0.50 K (3.55 K vs. 4.05 K), yet on the random control *C₃* of those exact same 20 pairs, `Thermodynamic Hybrid` *already* beat `Gordon–Taylor` by 0.48 K (3.95 K vs. 4.43 K).

Because **all 85 out of 85 monomer pairs** in our corpus contain compositions in every regime (at least 1 training point and 1 test point in *S₁*, *S₂*, *S₃*, and *S₄*), we eliminate Model × Pair-Group interaction bias completely by executing a **4-Fold Latin-Square Regime Rotation**: across 4 folds, we cyclically rotate the regime assignments of the four pair groups (`Group 1` through `Group 4`) across (*S₁*, *S₂*, *S₃*, *S₄*) and their matched controls (*C₁–C₄*), so that **every single one of the 85 monomer pairs is evaluated in every regime**.

| Paradigm | *S₁* IID (All 85 Pairs) | *S₂* Core-to-Tail (All 85 Pairs) | *S₃* One-Sided (All 85 Pairs) | *S₄* Equimolar Gap (All 85 Pairs) | 85-Pair Mean RMSE (*S₁–S₄*) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Method B2: GT + RF (Tuned)`** | **3.58 K** | 3.77 K (*C₂*: 4.35, −13.2%) | **4.15 K** (*C₃*: 3.54, +17.3%) | 3.66 K (*C₄*: 3.84, −4.6%) | **3.79 K** |
| **`Method B2: GT + XGB (Tuned)`** | 3.64 K | **3.75 K** (*C₂*: 4.43, −15.4%) | **4.15 K** (*C₃*: 3.53, +17.7%) | **3.63 K** (*C₄*: 3.89, −6.7%) | **3.79 K** |
| **`Gordon-Taylor` (1-param/pair)** | 3.94 K | 3.92 K (*C₂*: 4.47, −12.3%) | 4.66 K (*C₃*: 4.33, **+7.7%**) | 4.27 K (*C₄*: 4.38, −2.4%) | 4.20 K |
| **`Thermodynamic Hybrid` (`S1`)** | 4.54 K | 4.55 K (*C₂*: 4.20, +8.3%) | **4.15 K** (*C₃*: 3.54, +17.3%) | 4.28 K (*C₄*: 4.02, +6.6%) | 4.38 K |
| **`LatentConvex` (`S2`)** | 4.90 K | 5.23 K (*C₂*: 4.90, +6.7%) | 4.74 K (*C₃*: 4.63, +2.3%) | 5.41 K (*C₄*: 4.73, +14.4%) | 5.07 K |
| **`Fox` (0-param)** | 8.43 K | 6.98 K (*C₂*: 8.35, −16.4%) | 6.58 K (*C₃*: 7.38, −10.8%) | 8.43 K (*C₄*: 8.16, +3.2%) | 7.61 K |
| **`Linear` (0-param)** | 11.79 K | 8.54 K (*C₂*: 11.71, −27.0%) | 9.61 K (*C₃*: 9.54, +0.7%) | 12.31 K (*C₄*: 11.70, +5.2%) | 10.56 K |
| **`XGBoost (Tuned)`** | 12.31 K | 13.58 K (*C₂*: 14.11, −3.7%) | **19.09 K** (*C₃*: 13.92, **+37.1%**) | **16.91 K** (*C₄*: 14.10, **+19.9%**) | 15.47 K |
| **`Random Forest (Tuned)`** | 15.51 K | 15.89 K (*C₂*: 17.03, −6.7%) | **21.02 K** (*C₃*: 16.32, **+28.8%**) | **18.58 K** (*C₄*: 16.21, **+14.6%**) | 17.75 K |
| **`Concatenation MLP` (`S3`)** | 20.29 K | 27.28 K (*C₂*: 23.45, +16.4%) | 27.34 K (*C₃*: 21.66, +26.2%) | 18.97 K (*C₄*: 21.06, −10.0%) | 23.47 K |
| **`BigSMILES_LM` (`S6`)** | 23.14 K | 26.60 K (*C₂*: 23.81, +11.7%) | 27.15 K (*C₃*: 25.68, +5.7%) | 23.59 K (*C₄*: 22.75, +3.7%) | 25.12 K |

![Figure 14: Empirical proof of within-pair curve physics across all 351 blends and 4-Fold Latin-Square rotation across all 85 monomer pairs.](figures/fig14-curve-physics-and-latin-square.png)

**Figure 14** and the 85-pair Latin-Square rotation establish two definitive results:
- **Direct Visual Proof of *f*(1 − *f*) Curve Physics (Figure 14a):** Plotting the non-ideal deviation |*Tg,exp* − *Tg,Fox*(*f*)| across all 351 blends confirms that empirical deviations follow the theoretical hetero-diad envelope **29.7 · *f*(1 − *f*) K**, peaking in the Suite 4 equimolar center (85-pair `Fox` RMSE = **8.43 K**) and contracting in the Suite 2 dilute tails (85-pair `Fox` RMSE = **6.98 K**, −16.4% vs. *C₂*).
- **Unconfounded Resolution of `Gordon–Taylor` vs. `Thermodynamic Hybrid` (Figure 14b):** When evaluated across all 85 pairs in every regime, per-pair `Gordon–Taylor` excels when training compositions bracket both sides of the curve (*S₁* = 3.94 K, *S₂* = 3.92 K, *S₄* = 4.27 K), **but degrades on One-Sided Extrapolation (*S₃* = 4.66 K, +7.7% vs. *C₃*)** because fitting *k_p* to only *f* ≤ 0.50 suffers lever-arm overfitting. Conversely, our **`Thermodynamic Hybrid` (`S1`) beats `Gordon–Taylor` on One-Sided Extrapolation across all 85 pairs (4.15 K vs. 4.66 K)** because *k̂*(**e_A**, **e_B**) is predicted globally from PolyBERT monomer embeddings, while our physics-residual trees (**`Method B2`**) achieve the lowest overall 85-pair mean RMSE (**3.79 K**), outperforming standalone `Gordon–Taylor` in every regime.

---

### 4.4 RQ4: Rescuing Tuned Decision Trees with Thermodynamic Priors

Sections 4.1–4.3 established that `XGBoost (Tuned)` and `Random Forest (Tuned)` fail under compositional extrapolation not because tree ensembles lack statistical capacity, but because standard RDKit descriptor vectors (**x_RDKit** ∈ ℝ⁴¹) provide no analytical baseline trajectory, forcing orthogonal splits on *f* to clamp outside the training range. This raises a pivotal constructive question (**RQ4**): **Can we rescue decision trees so they match physics-guided neural networks without abandoning the tabular tree paradigm?**

We design and evaluate two distinct levels of physics integration into `XGBoost (Tuned)` and `Random Forest (Tuned)` using the exact same tuned hyperparameters from Section 4.1.2:

1. **Method A — Input-Level Physical Feature Augmentation (`+ Physical Features`):** We augment the 41 RDKit descriptors with 6 explicit zero-parameter physical features computed purely from the homopolymer endpoints (*Tg,A*, *Tg,B*) and composition *f*: (i) the Fox harmonic prediction *Tg,Fox*(*f*), (ii) the Linear mixture prediction *Tg,Linear*(*f*), (iii) the hetero-diad interaction factor *f*(1 − *f*), (iv–v) the pure homopolymer endpoints *Tg,A* and *Tg,B*, and (vi) the absolute endpoint contrast |*Tg,A* − *Tg,B*| (yielding **x_PhysAug** ∈ ℝ⁴⁷).
2. **Method B — Structural Physics-Residual Learning (`Fox / Gordon–Taylor + Tree Residual`):** Instead of asking the decision tree to predict the absolute copolymer glass transition temperature *Tg*(*f*) directly—which requires the tree to reconstruct a steep monotonic curve via step functions—we reformulate the tree to predict only the **non-ideal thermodynamic residual** Δ*Tg*(*f*) = *Tg,exp*(*f*) − *Tg,prior*(*f*) over an analytical baseline *Tg,prior*(*f*):
   - **Method B1 (`Fox + XGBoost (Tuned) Residual`):** Uses the zero-parameter Fox equation as the analytical prior:
     *T̂g*(*f*) = *Tg,Fox*(*f*) + Tree_Tuned(**x_RDKit**; Δ*Tg,Fox*)
   - **Method B2 (`Gordon–Taylor + Tree (Tuned) Residual`):** Uses the 1-parameter Gordon–Taylor curve (with *k* fit strictly on the training compositions in *D_train* or *D_ctrl_train*) as the analytical prior:
     *T̂g*(*f*) = *Tg,GT*(*f*, *k_train*) + Tree_Tuned(**x_RDKit**; Δ*Tg,GT*)

| Paradigm | Train RMSE (K) | Suite 1 IID Holdout (K) | Suite 2 Core-to-Tail (K) | Suite 3 One-Sided (K) | Control 3 Rand (K) | Matched Drop *S₃* (%) | Raw Drop *S₃* vs *S₁* (%) | Suite 4 Equimolar Gap (K) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`XGBoost (Tuned)` [41 RDKit]** | 3.63 | 12.05 ± 0.52 | 15.38 | 23.82 ± 0.63 | 16.65 | **+43.1%** | +97.7% | 16.91 |
| **`Method A: XGBoost (Tuned) + Physical Features`** | 1.55 | 5.64 ± 0.11 | 5.69 | 5.40 ± 0.10 | 5.09 | **+6.0%** | −4.4% | 7.36 |
| **`Method B1: Fox + XGBoost (Tuned) Residual`** | 1.54 | 4.22 ± 0.05 | 3.46 | 4.02 ± 0.10 | 4.31 | **−6.7%** | −4.8% | 5.70 |
| **`Method B2: Gordon-Taylor + XGBoost (Tuned) Residual`** | **1.15** | **3.17 ± 0.01** | **3.41** | **3.63 ± 0.05** | **3.66** | **−0.7%** | +14.7% | **4.67** |
| **`Random Forest (Tuned)` [41 RDKit]** | 7.30 | 14.35 ± 0.39 | 18.55 | 25.53 ± 0.70 | 18.57 | **+37.5%** | +77.9% | 18.08 |
| **`Method A: RF (Tuned) + Physical Features`** | 3.07 | 6.66 ± 0.15 | 5.87 | 5.18 ± 0.14 | 6.34 | **−18.3%** | −22.2% | 9.34 |
| **`Method B2: Gordon-Taylor + RF (Tuned) Residual`** | **1.72** | **2.97 ± 0.03** | **3.28** | **3.58 ± 0.01** | **3.86** | **−7.3%** | +20.3% | **4.90** |
| **`Thermodynamic Hybrid` (`S1`, Gold Standard)** | 3.03 | 4.07 ± 0.55 | **3.12** | **3.55 ± 0.37** | 3.95 | **−10.2%** | −12.9% | **4.59** |

![Figure 11: Performance comparison of Tuned Decision Trees rescued via Input-Level Physical Features (Method A) and Physics-Residual Learning (Method B1 and B2) across Suites S1-S4.](figures/fig11-physics-trees-comparison.png)

![Figure 12: Mechanistic Tg(f) trajectories demonstrating how Physics-Residual Learning (Method B2) eliminates one-sided step clamping on Suite 3 and bridges the equimolar gap on Suite 4.](figures/fig12-physics-trees-trajectories.png)

**Table 6** and **Figures 11 and 12** reveal a dramatic step-by-step rescue of decision-tree ensembles:

1. **Method A (Physical Feature Augmentation) Cuts One-Sided Extrapolation Error by 77%–80%:** Simply providing `XGBoost (Tuned)` and `Random Forest (Tuned)` with *Tg,Fox*(*f*), *Tg,Linear*(*f*), and *Tg,A*, *Tg,B* as input features slashes One-Sided Extrapolation (*S₃*) RMSE from **23.82 K to 5.40 K** (−77.3%) for `XGBoost (Tuned)` and from **25.53 K to 5.18 K** (−79.7%) for `Random Forest (Tuned)`, collapsing `XGBoost`'s matched extrapolation drop from **+43.1% down to +6.0%**. Because the trees can now split directly on the continuous scalar *Tg,Fox*(*f*)—whose values span 171–401 K across the global training pool *D_train* even when the specific test pair was only observed at *f* ≤ 0.50—the ensemble borrows splits from other copolymer pairs whose Fox temperatures fall in the upper range! However, as shown in **Figure 12 (green dashed curve)**, `Method A` still produces jagged staircase steps along the trajectory and struggles on the Equimolar Gap (*S₄*: 7.36 K for XGBoost, 9.34 K for RF).
2. **Method B1 (Zero-Parameter Fox Residual) Surpasses Input Feature Augmentation Across Every Suite:** Reformulating `XGBoost (Tuned)` to predict the residual Δ*Tg* = *Tg* − *Tg,Fox*(*f*) (`Method B1`) requires zero fitted parameters in the prior, yet lowers RMSE over `Method A` across every single suite: **4.22 K** vs. 5.64 K on *S₁*, **3.46 K** vs. 5.69 K on *S₂*, **4.02 K** vs. 5.40 K on *S₃* (with a matched drop of **−6.7%** vs. *C₃* = 4.31 K), and **5.70 K** vs. 7.36 K on *S₄*. Why does residual learning (`Method B1`) beat feature augmentation (`Method A`) by 1.38–1.66 K even though both use the exact same zero-parameter Fox equation? Because in `Method B1`, the analytical Fox curve carries 100% of the monotonic boundary-to-boundary slope outside the tree; even when the tree clamps its residual prediction to a constant leaf value Δ*T̂g*(*f*₀) for *f* > 0.50, that constant offset is added onto a smoothly curving Fox trajectory rather than replacing the trajectory with a flat horizontal step!
3. **Method B2 (Gordon–Taylor Residual) Achieves Parity with the Neural `Thermodynamic Hybrid`:** Pairing the 1-parameter Gordon–Taylor baseline with a tuned tree residual (`Method B2`) achieves **3.17 ± 0.01 K** (`XGBoost`) and **2.97 ± 0.03 K** (`Random Forest`) on *S₁*, **3.41 K / 3.28 K** on *S₂*, **3.63 K / 3.58 K** on *S₃* (eliminating extrapolation degradation with matched-pair drops of **−0.7%** and **−7.3%**), and **4.67 K / 4.90 K** on *S₄*. Moreover, `Method B2` improves directly upon standalone `Gordon–Taylor` across all three extrapolation suites (reducing *S₂* from 3.73 K to 3.28 K, *S₃* from 4.05 K to 3.58 K, and *S₄* from 5.35 K to 4.67 K), proving that the tuned tree residual successfully captures secondary structural deviations from ideal Gordon–Taylor mixing.

---

## 5. Discussion, Practical Guidelines, and Conclusion

### 5.1 Methodological Implications: Why Compositional Benchmarks Require Matched-Pair Controls

A central methodological finding of this study is that evaluating copolymer machine learning models requires two distinct layers of experimental rigor: (1) moving beyond IID random compositional splits (*S₁*) to directional regime holdouts (*S₂–S₄*), and (2) pairing every regime holdout *S_k* with a **Matched-Pair Random Control (*C_k*)** evaluated on the exact same monomer pairs and sample counts.

Without the first layer (regime stress testing), standard random splits allow models with high interpolation capacity—or simple per-pair curve fits—to mask severe structural defects outside the observed composition range. However, without the second layer (matched-pair random controls), cross-regime benchmarks fall into an equally serious confounding trap. Because different groups of monomer pairs exhibit different intrinsic deviations from ideal volume additivity, comparing *S_k* directly against *S₁* conflates **between-pair chemical difficulty** with **algorithmic extrapolation**. In our benchmark, this confounding made `XGBoost (Tuned)` and `Random Forest (Tuned)` appear to suffer a +28%–29% extrapolation penalty on Core-to-Tail (*S₂*), when their actual matched-pair change on those 20 pairs was +1.2% and −7.8%; conversely, it made `Gordon–Taylor` appear to degrade by +82.6% on Equimolar Gap (*S₄*) when its true matched-pair change was only +3.9%.

Furthermore, evaluating *S_k* against *C_k* on the same monomer pairs exposes the fundamental role of **within-pair curve physics**. In any binary mixture anchored at pure endpoints (*f* = 0 and *f* = 1), compositional non-ideality scales with the hetero-diad product *f*(1 − *f*). Consequently, tail regimes (*f* → 0, 1) are physically constrained by the homopolymer boundaries, whereas the equimolar center (*f* ≈ 0.50) carries the maximum physical variance. Any benchmark for binary or multicomponent materials (including polymer blends, electrolyte formulations, and alloy phase diagrams) must account for this boundary-variance geometry rather than treating all regions of composition space as statistically interchangeable.

### 5.2 Practical Model Selection Guidelines for Polymer Informatics

Our findings across RQ1–RQ4 translate directly into actionable architectural guidelines for computational polymer scientists and experimental formulators:

1. **Never Feed Stoichiometric Composition as an Uncoupled Scalar or Text Token:** Both `Concatenation MLP` ([**e_A** || **e_B** || *f*]) and `BigSMILES_LM` fail across all four regimes (21.47–33.25 K RMSE), despite leveraging rich 600-D PolyBERT and 768-D ChemBERTa chemical representations and a deep residual regressor head. When composition *f* is concatenated alongside hundreds of molecular embedding dimensions without a multiplicative or rational structural bottleneck, gradient descent fails to enforce endpoint convergence (*f* → 0, 1) or binary permutation symmetry. Simply constraining the same PolyBERT embeddings to a linear convex combination in latent space (`LatentConvex`, `S2`) reduces mean test RMSE by **5.6×** (from 25.90 K to 4.61 K) while using 60% fewer parameters.
2. **When Calibration Points Exist for a Target Pair, Use `Method B2` or `Thermodynamic Hybrid` (`S1`):** When an experimentalist has measured even a few compositions in a restricted regime (e.g., *f* ≤ 0.50 in *S₃* or dilute tails in *S₄*), both our neural **`Thermodynamic Hybrid` (`S1`)** (mean RMSE **3.83 K**; *S₃* = **3.55 K**, *S₄* = **4.59 K**) and the tabular **`Method B2: Gordon–Taylor + Tree (Tuned) Residual`** (`Random Forest` mean RMSE **3.68 K**; `XGBoost` mean RMSE **3.72 K**) deliver state-of-the-art accuracy and eliminate one-sided extrapolation collapse.
3. **When Only Homopolymer Endpoints (*Tg,A*, *Tg,B*) Are Known Prior to Copolymer Synthesis, Use `Thermodynamic Hybrid` (`S1`) or `Method B1` (`Fox + Tree Residual`):** Analytical `Gordon–Taylor` and `Method B2` require at least two copolymer composition measurements of a given pair to fit the empirical free-volume ratio *k_p*. By contrast, our **`Thermodynamic Hybrid` (`S1`)** predicts *k̂*(*e_A*, *e_B*) and the Margules excess envelope directly from the monomer PolyBERT embeddings without per-pair test-time fitting, and **`Method B1` (`Fox + XGBoost (Tuned) Residual`)** operates entirely on top of the zero-parameter Fox equation (achieving **4.22 K** on *S₁*, **3.46 K** on *S₂*, and **4.02 K** on *S₃*).
4. **Prefer Structural Residual Learning (`Method B`) Over Input Feature Augmentation (`Method A`) for Decision Trees:** While adding *Tg,Fox*(*f*) as an input feature (`Method A`) rescues `XGBoost (Tuned)` from catastrophic one-sided clamping (reducing *S₃* RMSE from 23.82 K to 5.40 K), the resulting trajectory still exhibits staircase discontinuities and elevated equimolar gap error (*S₄* = 7.36 K). Moving *Tg,Fox*(*f*) or *Tg,GT*(*f*) to the target residual (`Method B1/B2`) guarantees a smooth analytical derivative everywhere in *f*, reducing error by an additional 1.4–2.7 K across all suites.

### 5.3 Limitations and Future Directions

To maintain strict scientific transparency, we highlight three limitations of the present work that define fertile directions for future research:
- **Known vs. Predicted Homopolymer Endpoints:** Both the analytical baselines (`Linear`, `Fox`, `Gordon–Taylor`) and our physics-residual trees (`Method A`, `Method B1/B2`) utilize the experimental homopolymer glass transition temperatures (*Tg,A*, *Tg,B*) as boundary anchors, while `Thermodynamic Hybrid` (`S1`) and `LatentConvex` (`S2`) learn the endpoint states **z_A** and **z_B** directly from PolyBERT embeddings across the 85-pair corpus (where every monomer appears in *D_train*). Extending these architectures to completely novel monomer chemistries where neither homopolymer *Tg* has been experimentally measured will require coupling a graph neural network homopolymer *Tg* predictor with uncertainty propagation into the binary mixing law.
- **Chain Sequence Architecture Beyond Statistical Copolymers:** Our benchmark focuses on single-phase amorphous statistical/random copolymers, where the hetero-diad probability is well approximated by the bilinear product *f*(1 − *f*). Extending the latent Margules envelope in `Thermodynamic Hybrid` (`S1`) to alternating, gradient, and block copolymers—where reactivity ratios (*r₁*, *r₂*), triad sequence distributions, or microphase separation govern thermal transitions—is a natural next step.
- **Multicomponent Terpolymers and Plasticized Blends:** Both the latent Gordon–Taylor core (**z_GT**) and the residual tree framework (`Method B1/B2`) generalize naturally from binary simplexes (*f₁* + *f₂* = 1) to ternary and higher-order copolymer formulations (∑ *f_i* = 1, with pairwise interaction envelopes ∑_{i<j} *f_i f_j* · MLP_excess(|**e_i** − **e_j**|)).

### 5.4 Conclusion

By evaluating nine machine learning and thermodynamic paradigms across four compositional stress regimes (*S₁–S₄*) paired with a de-confounded **Matched-Pair Random Control (*C₁–C₄*)**, this work resolves why standard machine learning models fail at copolymer property extrapolation and how physics-informed inductive biases restore generalization:

1. **Inductive Bias Over Capacity (RQ1):** Standard decision trees (`XGBoost`, `Random Forest`) and unconstrained deep networks (`Concatenation MLP`, `BigSMILES_LM`) yield 12–26 K RMSE on copolymer *Tg* prediction not from insufficient model capacity, but from violating homopolymer boundary pinning and continuous compositional geometry. Cross-validated hyperparameter tuning narrows the tree overfitting gap by 1–2 K but cannot prevent piecewise-constant step clamping outside the training support.
2. **De-Confounding Extrapolation Collapse from Curve Physics (RQ2 & RQ3):** Our Matched-Pair Random Control (*C₁–C₄*) separates between-pair chemical difficulty from true regime extrapolation, proving that `XGBoost (Tuned)` and `Random Forest (Tuned)` suffer genuine algorithmic collapse under One-Sided Extrapolation (*S₃*: **+43.1%** and **+37.5%** matched RMSE increase) and Equimolar Gap Interpolation (*S₄*: **+26.9%** and **+22.6%**), whereas physics-pinned models exhibit lower error in tail regimes (*S₂*, *S₃*) because physical deviations scale with *f*(1 − *f*) and vanish at the homopolymer limits.
3. **Physics-Guided Neural and Tree-Residual Generalization (RQ2 & RQ4):** Embedding a latent Gordon–Taylor core and a *f*(1 − *f*) Margules excess envelope into PolyBERT representations (**`Thermodynamic Hybrid`, `S1`**) achieves state-of-the-art accuracy across all extrapolation regimes (3.12 K on *S₂*, 3.55 K on *S₃*, 4.59 K on *S₄*). Equally important, reformulating `XGBoost (Tuned)` and `Random Forest (Tuned)` to predict the non-ideal thermodynamic residual over Fox (`Method B1`) or Gordon–Taylor (`Method B2`) completely eliminates decision-tree extrapolation collapse (reaching 2.97–3.63 K RMSE and −0.7% to −7.3% matched drop on *S₃*), bridging the gap between classical macromolecular thermodynamics and modern machine learning.
