# alice-muon-mft-ml

Machine-learning pipeline for **Muon–MFT candidate selection** in ALICE Run 3 anchored MC.
This repo mirrors the MSc thesis by S.Barday workflow: build candidate groups from AO2D, score candidates with multiple ML models,
combine them with stacking, then make **one group-wise decision per Muon** and evaluate in physics bins.

> **Dataset not included (proprietary).** > ALICE collaborators can locate the anchored production via AliMonitor / Monalisa (requires GRID certificate + permissions):  
> [https://alimonitor.cern.ch/catalogue/index.jsp?path=%2Falice%2Fsim%2F2024%2FLHC24l6%2F0%2F528531#/alice/sim/2024/LHC24l6/0/528531](https://alimonitor.cern.ch/catalogue/index.jsp?path=%2Falice%2Fsim%2F2024%2FLHC24l6%2F0%2F528531#/alice/sim) or find datasets here:https://its.cern.ch/jira/browse/O2-5833?jql=project%20in%20(%2227119%22%2C%20%2227135%22)%20AND%20text%20~%20%22candidates%22 with the tag FwdMatching.nCandidates=5 for having 5 candidates for pp and the equivalent FwdMatching.nCandidates=20 for pbpb.

---

## Method (how everything fits together)

The pipeline has three pieces:

1. **Data acquisition + preprocessing** (Grid AO2D → offline ROOT macro → lightweight text dataset)
2. **Candidate scoring** with several ML models (tabular + graph)
3. **Group-wise decision + evaluation** (top‑1 selection per Muon + kinematic binning)

### 1) Data acquisition & preprocessing (AO2D → tabular dataset)

Anchored `AO2D.root` files are retrieved from ALICE productions, then processed offline with a dedicated C++ ROOT macro.
The macro:

- assembles **candidate groups** (for each Muon anchor, store N candidate MFT tracks)
- computes **features** $x \in \mathbb{R}^d$ (track parameters, uncertainties, and optional pairwise $\Delta$ features)
- assigns a **binary label** $y \in \{0,1\}$ from MC truth (1 = correct match)

The output is a plain text / tabular dataset used for training and evaluation in Python.

![Data acquisition pipeline](docs/figures/data_acq_pipeline.png)

### 2) Candidate groups (what “5 candidates” means)

For each Muon anchor track we keep a small, fixed number of candidate MFT matches (e.g. **5** in the pp5 dataset),
typically ranked by the baseline matching observable $\chi^2_{\mathrm{MUON\text{-}MFT}}$.
ML scores the candidates, but the final decision is **one match (or none)** per Muon group.

![Five candidates per Muon](docs/figures/five_candidates.png)

### 3) Candidate scoring with stacked ML

Each Muon–MFT candidate row is scored by **level‑0 base models**:

- XGBoost
- LightGBM
- Feed‑forward neural network (MLP)
- STAR‑GNN (graph model described below)

These produce per-candidate probabilities $p^{(k)}(x)$. They are concatenated into a score vector:
$\mathbf{p}(x) = (p^{(1)}, p^{(2)}, p^{(3)}, p^{(4)})$.

A **level‑1 meta model** (logistic regression) then produces the final probability:

$$
\hat{p}(x) = \sigma \left(b + \mathbf{w}^{\mathsf{T}}\mathbf{p}(x)\right)
$$

To avoid leakage, the meta model is trained using **out‑of‑fold (OOF)** base predictions computed with `GroupKFold`
at the Muon-group level.

![Stacking pipeline](docs/figures/stacking_pipeline.png)

### 4) STAR‑GNN (graph view of a candidate group)

A candidate group is represented as a **star graph**:

- center node: the Muon anchor
- leaf nodes: MFT candidates in that group
- edges: anchor ↔ candidate (plus self-loops)

This allows message passing so each candidate’s score can depend on the whole group context.

![STAR-GNN star graph](docs/figures/star_gnn.png)

---

## Group-wise decision rule (top‑1 + threshold)

Model outputs are per-candidate scores, but reconstruction needs one decision per Muon group:

1. within each group, select the candidate with **maximum** probability (top‑1)
2. accept it only if the max score exceeds a tuned threshold $t$
3. otherwise reject the group (no match selected)

---

## Metrics (group-wise, reported vs pT)

All metrics are computed **per Muon group** and reported in $p_T$ bins.

Let a group be **pairable** if it contains at least one true candidate (`Match=1` exists).
Let a group be **reconstructed** if the decision rule selects any candidate.

We report:

- **Pairing purity**: $N_{\mathrm{true}} / N_{\mathrm{reco}}$
- **Pairing efficiency**: $N_{\mathrm{reco\ pairable}} / N_{\mathrm{pairable}}$
- **True efficiency**: $N_{\mathrm{true\ pairable}} / N_{\mathrm{pairable}}$
- **Fake efficiency**: $N_{\mathrm{fake\ pairable}} / N_{\mathrm{pairable}}$

Statistical uncertainties are estimated with binomial errors in each bin using the appropriate denominator.

---

## Dataset format (example)

The expected input is a whitespace‑separated table with a header row. Each row corresponds to **one Muon–MFT candidate pair**.

Minimal example (illustrative values):

```txt
X_MCH Y_MCH phi_MCH tanL_MCH invqpt_MCH X_MFT Y_MFT phi_MFT tanL_MFT invqpt_MFT chi2 pT Match IsMatchable MCH_SigmaX MCH_SigmaY MCH_SigmaPhi MCH_SigmaTgl MCH_Sigma1Pt MFT_SigmaY MFT_SigmaZ MFT_SigmaSnp MFT_SigmaTgl MFT_Sigma1Pt
-3.120  1.445  0.210  -0.850  0.0150  -3.095  1.410  0.205  -0.840  0.0148  12.4  1.25  1  1  0.0012 0.0013 0.0009 0.0015 0.0021 0.0011 0.0010 0.0008 0.0014 0.0020
-3.120  1.445  0.210  -0.850  0.0150  -2.980  1.600  0.420  -0.600  0.0100  75.2  1.25  0  1  0.0012 0.0013 0.0009 0.0015 0.0021 0.0011 0.0010 0.0008 0.0014 0.0020
```

Notes:
- `Match` is the binary label (1 = correct).
- Groups are identified internally from repeated Muon anchor parameters (see `muon_mft_ml/io.py`).
- Extra columns are allowed; the config selects which features are used.

---

## Quickstart

1) Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

2) Put your dataset somewhere locally (not committed) and set the path in the config:

- `configs/pp5_orig.yaml`

3) Run training + evaluation:

```bash
python scripts/run_pp5.py --config configs/pp5_orig.yaml
```

Artifacts are saved under `outputs/<run_name>/`:
- prepared data splits (parquet)
- per-model scores (npz)
- binned metrics + uncertainties (json / parquet)
- plots (png / pdf)

4) Replot without retraining:

```bash
python scripts/replot.py --run-dir outputs/pp5_orig_run
```

---

## Repository layout

```
configs/         YAML configs
scripts/         entrypoints (train/eval, replot)
src/muon_mft_ml/ library code (I/O, features, models, metrics, plotting, artifacts)
docs/figures/    diagrams used in the README
outputs/         created at runtime (ignored by git)
```

---

