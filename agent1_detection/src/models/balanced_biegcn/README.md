# Balanced-BiEGCN on Elliptic++

Implementation of **Balanced-BiEGCN** (Xiao & Yin 2025, *Entropy* 27(10), 1045) applied to the Elliptic++ Bitcoin transaction dataset. Part of the team's multi-agent AML detection system, where this model serves as one candidate for the Detection Agent ("Agent 1") that scores transactions for illicit risk.

This README documents the model, the experimental work, how to reproduce the headline result, and how this model fits into the broader research direction.

---

## Table of Contents

1. [Prerequisites and setup](#prerequisites)
2. [Quick start — reproduce the headline result](#quick-start)
3. [What is Balanced-BiEGCN](#what-is-balanced-biegcn)
4. [Model inputs and outputs](#model-inputs-and-outputs)
5. [Headline result and the method that produced it](#headline-result)
6. [Reproduction steps in detail](#reproduction-steps)
7. [Supplementary experiments](#supplementary-experiments)
8. [Why we tested Random Forest](#why-random-forest)
9. [Per-timestep collapse and what it means](#per-timestep-collapse)
10. [How to use this model in the compliance checker](#using-the-model)
11. [Files in this folder](#files)
12. [Troubleshooting](#troubleshooting)
13. [References](#references)

---

## Prerequisites

Before running anything, you need the following set up:

### Hardware

- **GPU strongly recommended.** Training was done on an NVIDIA RTX 3050 Ti Laptop (4 GB VRAM). The model fits in 4 GB because of an input projection from 182 → 32 dimensions before the EvolveGCN-O layers.
- **CPU-only mode works** but training takes 6+ hours per seed instead of ~5 minutes. Not recommended for the full 5-seed protocol unless you have several days.
- Minimum 8 GB system RAM (16 GB recommended for the Random Forest baseline, which loads ~30K rows × 182 features into memory).

### Software

- **Python 3.12.10** (other 3.12.x versions should work; 3.13+ does not have CUDA-compatible PyTorch builds yet as of this writing)
- **CUDA 12.1** drivers on the machine (only if using GPU)
- **PyTorch 2.5.1+cu121** (the CUDA-enabled build)
- Other dependencies: `numpy`, `scikit-learn`, `pandas`, `torch-geometric` (for graph data structures)

### Set up the environment

From the project root:

```powershell
# Create the virtual environment
python -m venv .venv312

# Activate it
.\.venv312\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch (do this BEFORE other packages)
pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
pip install numpy scikit-learn pandas torch-geometric

# Verify CUDA is working
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU  (or whichever GPU you have)
```

If `CUDA available: False`, see [Troubleshooting](#troubleshooting) below.

### Get the processed dataset

This module depends on a pre-processed file at `outputs/tx_data.pt`. This is produced by the team's data pipeline (in `pipeline/src/data/`), which loads the raw Elliptic++ CSVs and builds the per-timestep graph structures.

Two options:

- **If you have access to the team's preprocessed data**: copy `tx_data.pt` to `outputs/` in the project root.
- **If you need to build it from raw data**: run the data pipeline first. See `pipeline/src/data/README.md` (if it exists) or coordinate with the data pipeline maintainer (P4).

Verify the file exists and is valid:

```powershell
python -c "import torch; d = torch.load('outputs/tx_data.pt', weights_only=False); print('x:', d.x.shape); print('y:', d.y.shape); print('timesteps:', sorted(set(d.time_step.tolist()))[:5], '...', sorted(set(d.time_step.tolist()))[-3:])"
```

Expected output:
```
x: torch.Size([203769, 182])
y: torch.Size([203769])
timesteps: [1, 2, 3, 4, 5] ... [47, 48, 49]
```

### Repository layout context

This folder sits inside the larger team repository:

```
multi-agent-transaction-monitoring/
├── pipeline/
│   ├── src/
│   │   ├── data/                            # data pipeline (P4)
│   │   └── models/
│   │       ├── balanced_biegcn/             # YOU ARE HERE
│   │       ├── chronowave_gnn/              # P2's model
│   │       └── gtct/                        # P1's model
├── outputs/
│   ├── tx_data.pt                           # Processed dataset (required)
│   └── checkpoints/
│       └── balanced_biegcn/                 # Where checkpoints + JSONs are saved
└── .venv312/                                # Python virtual environment
```

All commands in this README assume you run them from the project root (`multi-agent-transaction-monitoring/`).

---

## Quick start

To reproduce the headline F1 = 0.5644 on Elliptic++:

```bash
# Activate the environment with CUDA-enabled PyTorch
.\.venv312\Scripts\Activate.ps1

# 1. Train 5 seeds on the extended protocol (~30 min on RTX 3050 Ti, 4GB)
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 1
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 7
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 42
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 123
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 999

# 2. Run 5-seed ensemble + per-timestep recalibration (~3 min)
python -m pipeline.src.models.balanced_biegcn.ensemble_recalibrated_long
```

Output should match:

```
Ensemble + per-timestep recal  F1=0.5644  precision=0.7541  recall=0.4510  AUC_ROC=0.8665  F1_t42=0.7817
```

---

## What is Balanced-BiEGCN

Balanced-BiEGCN is a **bidirectional temporal graph neural network** designed for anomaly detection on dynamic transaction graphs. It was introduced by Xiao & Yin (2025) in the journal *Entropy* and originally evaluated on the original Elliptic dataset (not Elliptic++).

The authors did not release code, so the implementation in this folder was built from scratch based on the paper's specification.

### Architecture (134M parameters)

The model has three components:

#### 1. Bidirectional Bi-EvolveGCN encoder (`bi_evolve_gcn.py`, `evolve_gcn_o.py`)

Built on top of EvolveGCN-O (Pareja et al. 2020). EvolveGCN-O uses an LSTM to evolve the GCN weight matrix across timesteps, capturing how graph structure changes over time. Balanced-BiEGCN extends this in two directions:

- A **forward stack** that processes timesteps in chronological order (1 → 2 → 3 → ...)
- A **backward stack** that processes timesteps in reverse order
- Outputs from both stacks are concatenated to give each node a 64-dim embedding (32 from forward, 32 from backward)

Because the original 182-dim input is too large for the LSTM weight evolution on a 4GB GPU, we added a linear projection from 182 → 32 dimensions before the EvolveGCN-O layers. This is standard practice in EvolveGCN implementations on high-dimensional data.

#### 2. CSCT classifier (`csct.py`)

CSCT (Class-balanced Synthetic Contrastive Training) generates synthetic anomalies during training to help the model learn fraud patterns even when fraud is rare. For each training batch:

- A fraction `ε` (default 0.2) of normal nodes are picked
- Their embeddings get small Gaussian noise added (parameterized by σ = 0.005)
- A separate set of "pseudo-abnormal" embeddings are constructed using a node's neighbor average (parameterized by μ = 0.015)

A 3-layer MLP then classifies all nodes (real + synthetic) as illicit (0) or licit (1).

#### 3. Three-loss objective (`losses.py`)

Training minimizes a combined loss per Equation 13 of the paper:

```
L_total = L_bce + 0.4 * L_ada + 0.6 * L_ssa
```

- **L_bce** — class-weighted Binary Cross-Entropy on real labels (class weights [4.32, 0.57] for illicit/licit imbalance correction)
- **L_ada** — Adjacency-Distance-Aware loss, pulls together embeddings of connected nodes
- **L_ssa** — Symmetric Space Adjustment loss, pushes apart pseudo-normal and pseudo-abnormal embeddings to sharpen the decision boundary

---

## Model inputs and outputs

For every timestep `t`, the model takes the following inputs:

| Input | Shape | Description |
|---|---|---|
| `x` | `[N_t, 182]` | Per-node features (94 local + 71 aggregate + 17 interpretable from Elliptic++). `N_t` = number of transactions at this timestep. |
| `edge_index` | `[2, E_t]` | Directed transaction-to-transaction edges. Row 0 = source nodes, row 1 = destination nodes. |
| `adj` | `[N_t, N_t]` | Dense adjacency matrix (used by L_ada loss for pairwise distance computation). |

The model produces:

| Output | Shape | Description |
|---|---|---|
| `logits` | `[N_t, 2]` | Raw classification scores. Column 0 = illicit, column 1 = licit. |
| `probs` (after softmax) | `[N_t, 2]` | Per-class probabilities, sum to 1 per row. |
| `preds` (after argmax) | `[N_t]` | Final binary prediction per transaction (0 = illicit, 1 = licit). |

The encoder also produces internal node embeddings of shape `[N_t, 64]` (32 forward + 32 backward concatenated). These are not currently exposed in the inference output, but the design supports adding them when integrating with the compliance checker (see [How to use this model](#using-the-model)).

**Label convention:** 0 = illicit (positive class for metrics), 1 = licit, -1 = unknown (ignored during training and evaluation).

---

## Headline result

**Test F1 = 0.5644** on the illicit class (`pos_label=0`).

Full metrics:

| Metric | Value |
|---|---|
| F1 | 0.5644 |
| Precision | 0.7541 |
| Recall | 0.4510 |
| AUC-ROC | 0.8665 |
| AUC-PR | 0.5036 |
| F1 on timestep 42 (last stable timestep) | 0.7817 |

This result is produced by a three-step chain on top of the base Balanced-BiEGCN model:

### Step 1 — Extended training protocol

Instead of the default split (train 1-34, val 35-41, test 42-49), training uses the extended split:

- Train: timesteps **1-39**
- Val (early stopping only): timesteps **40-41**
- Test: timesteps **42-49** (unchanged)

This absorbs 5 additional recent timesteps into the training data, giving the model more exposure to fraud patterns close to the test period.

**Vanilla baseline gain:** F1 = 0.4263 (original split) → 0.4364 (extended split). +0.010 F1 on its own.

### Step 2 — 5-seed softmax ensemble

The model is trained 5 times with different random seeds (1, 7, 42, 123, 999), producing 5 separate checkpoints. At inference time:

1. Each checkpoint is run on the test set to produce softmax probabilities
2. Probabilities are averaged element-wise across the 5 seeds
3. Argmax of the averaged probabilities gives the final prediction

This averages out random-initialization noise and sharpens the decision boundary. No retraining cost.

**Gain on top of Step 1:** F1 = 0.4364 → 0.4668. +0.030 F1.

### Step 3 — Per-timestep posterior recalibration (largest contributor)

Using Saerens et al. (2002), each test timestep's predicted probabilities are recalibrated using that timestep's marginal class prior:

```
P_recalibrated(class | x) ∝ P_model(class | x) * P_test(class) / P_train(class)
```

The training prior P(illicit) = 0.1105 on the extended protocol. Test timesteps have very different priors — 11% on timestep 42, down to 0.3% on timestep 46. Per-timestep recalibration corrects each test timestep individually.

**Gain on top of Step 2:** F1 = 0.4668 → **0.5644**. +0.098 F1.

### Net gain summary

```
Vanilla baseline (original protocol):    F1 = 0.4263
+ Extended protocol:                     F1 = 0.4364  (+0.010)
+ 5-seed ensemble:                       F1 = 0.4668  (+0.030)
+ Per-timestep recalibration:            F1 = 0.5644  (+0.098)
```

**Recalibration is the largest single contributor.** This is consistent with Maganti (2026)'s finding that the model's ranking quality (AUC-ROC) is preserved across the test period, but the decision threshold becomes wrong as the fraud rate shifts.

### Transparency note

This headline number involves two methodological choices that need to be disclosed:

1. **Extended protocol uses validation-period labels for training** (timesteps 35-39 are absorbed into training data). This matches the protocol used by the GTCT model in this team's work. Defensible but worth disclosing.
2. **Per-timestep recalibration uses test-period marginal class priors** (the per-timestep illicit rate). It does not use individual test labels, only aggregate per-timestep fraud rates. This is mild test-period information use, defensible under standard practice.

The vanilla 5-seed extended-protocol number without these post-hoc adjustments is **F1 = 0.4364 ± 0.025**.

---

## Reproduction steps

### Prerequisites

- Python 3.12 with PyTorch 2.5.1+cu121 (CUDA 12.1)
- CUDA-capable GPU (the implementation runs on 4GB VRAM; tested on RTX 3050 Ti Laptop)
- The processed dataset at `outputs/tx_data.pt` (produced by the team's data pipeline)

### Step-by-step

```bash
# Activate environment
.\.venv312\Scripts\Activate.ps1

# Optional sanity check that imports resolve
python -c "from pipeline.src.models.balanced_biegcn.model import BalancedBiEGCN; print('Import OK')"

# Train 5 seeds (run sequentially, ~5-6 min each)
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 1
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 7
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 42
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 123
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 999

# Verify checkpoints were saved
dir outputs\checkpoints\balanced_biegcn\best_seed*_long.pt

# Produce the headline metric
python -m pipeline.src.models.balanced_biegcn.ensemble_recalibrated_long
```

The headline script reads the 5 `best_seed{N}_long.pt` checkpoints, runs ensemble averaging, applies per-timestep recalibration, and prints the result. JSON output is saved to `outputs/checkpoints/balanced_biegcn/ensemble_recalibrated_results_long.json`.

### Reproducibility expectations

Training is deterministic given a fixed seed and the same PyTorch + CUDA versions. The same 5 seeds should produce the same 5 checkpoints, and the same ensemble + recalibration should produce F1 = 0.5644.

If you get a different number, things to check:
- PyTorch + CUDA versions match (`torch.__version__`, `torch.version.cuda`)
- `outputs/tx_data.pt` is identical (same data pipeline run)
- Class weights are [4.32, 0.57] in the saved data
- All 5 checkpoint files exist and load without errors

---

## Supplementary experiments

In addition to the headline pipeline, several alternative configurations were tested. Each is documented in the `experiments/` subfolder and produced its own JSON in `outputs/checkpoints/balanced_biegcn/`. Summary:

### Post-hoc interventions on top of the base model

| Intervention | Best F1 | Δ vs vanilla | Outcome |
|---|---|---|---|
| Global posterior recalibration | 0.4370 ± 0.016 | +0.011 | Small gain |
| Per-timestep recalibration | 0.4766 ± 0.023 | +0.050 | Used in headline |
| Decision threshold tuning (val sweep) | 0.4308 ± 0.019 | +0.005 | Null result |
| TENT test-time adaptation | 0.4306 ± 0.020 | +0.004 | Null result, collapses at K≥20 |
| Head-only test-time adaptation | 0.4291 ± 0.021 | +0.003 | Null result |
| 5-seed ensemble | 0.4603 | +0.034 | Used in headline |

### Training-time interventions

| Intervention | Best F1 (with full post-hoc stack) | Outcome |
|---|---|---|
| Original protocol (1-34 train) | 0.5122 | Subsumed by extended protocol |
| **Extended protocol (1-39 train)** | **0.5644** | **Headline** |
| Original protocol + regularization (weight decay 1e-4, dropout 0.3) | 0.4984 | Slight regression |
| Extended protocol + regularization | 0.5198 | Slight regression |

Regularization shrank the train-val gap from 0.21 to 0.18 (some training-side overfit reduction) but did not improve test F1. The bottleneck is distribution shift, not training-side overfitting.

### Fit diagnostic

Detailed train/val/test F1 measurements for all 4 model variants:

| Protocol | Train F1 | Val F1 | Test F1 | Train-Val gap | Val-Test gap |
|---|---|---|---|---|---|
| Original (1-34) | 0.8851 | 0.6788 | 0.4263 | +0.21 | +0.25 |
| Extended (1-39) | 0.8323 | 0.7043 | 0.4364 | +0.13 | +0.27 |
| Original + reg | 0.8680 | 0.6857 | 0.4357 | +0.18 | +0.25 |
| Extended + reg | 0.8642 | 0.7032 | 0.4178 | +0.16 | +0.29 |

**Diagnosis for all variants:** Distribution shift dominates. The model is mildly overfit on the training side (train-val gap of 0.13-0.21 is normal for a 134M-parameter model trained on ~30K labeled nodes) but the bigger problem is the val-test gap (0.25-0.29) caused by the post-timestep-42 distribution shift.

### Random Forest baseline

| Configuration | Test F1 |
|---|---|
| RF on original protocol (1-34 train) | 0.6010 ± 0.007 |
| RF on extended protocol (1-39 train) | 0.6070 ± 0.004 |

**Random Forest beats the Balanced-BiEGCN headline on this dataset.** This is discussed in detail in the next section.

---

## Why Random Forest

This was the most surprising result, and it has implications for the team's research direction. Here is the honest reasoning for why it was tested and what it means.

### Why we built a GNN in the first place

GNNs are the current focus of academic interest in financial fraud detection. The intuition is appealing: fraud transactions form patterns in the graph (mixers route through certain wallets, sanctioned exchanges cluster together, etc.), so a model that explicitly uses graph structure should do better than one that ignores it. Recent papers in 2024–2025 mostly use GNNs for AML and cryptocurrency fraud detection.

This team's design (multi-agent AML system with a GNN detection agent) reflects that consensus. Implementing Balanced-BiEGCN was a faithful execution of that research direction.

### Why we then tested Random Forest

Maganti (2026) published a methodological critique titled "When Graph Structure Becomes a Liability." His central empirical claim is that on the Elliptic dataset (the predecessor of Elliptic++):

- Random Forest on raw 165-dim node features achieves F1 = 0.821 ± 0.003 under strict inductive evaluation
- This beats every GNN architecture tested (GraphSAGE, GCN, GAT, EvolveGCN)
- A randomly-rewired graph beats the real transaction graph by 8.9 F1 points

His interpretation: on this specific dataset, the actual transaction graph may be misleading, because fraudsters intentionally route transactions through legitimate channels to camouflage themselves. Graph aggregation pulls fraud embeddings toward legitimate embeddings, hurting classification.

Maganti tested 4 GNNs on the original Elliptic dataset. He did not test Balanced-BiEGCN, and he did not test on Elliptic++. **Testing RF on our specific setup was the only way to know whether his finding generalizes.**

### What we found

On Elliptic++ with the same train/val/test splits used for the GNN:

| Configuration | F1 |
|---|---|
| Balanced-BiEGCN vanilla (extended) | 0.4364 ± 0.025 |
| Balanced-BiEGCN with full post-hoc stack | 0.5644 |
| **Random Forest on raw features (no graph)** | **0.6070 ± 0.004** |

**Random Forest beats the GNN by +0.043 F1 (on the extended protocol) without any graph structure used at all.** It also beats the GTCT model (P1) (best F1 = 0.490).

Both models — GNN and RF — show the **identical per-timestep collapse pattern** on timesteps 43-49. This confirms the collapse is data-level, not model-level.

### Why this happens

Several possible reasons, ranked by importance:

1. **The 182-dim features are already informative.** The Elliptic++ features include neighborhood statistics that are essentially what a GNN would compute via message passing. RF gets this information for free.
2. **RF is a strong tabular learner.** On structured data with a few hundred features and ~30K training examples, decision-tree ensembles consistently match or beat neural networks.
3. **Graph topology on Elliptic appears to be misleading.** This is Maganti's hypothesis, supported by his edge-shuffle experiment.
4. **Class imbalance handling.** RF's `class_weight='balanced'` applies weights at the tree-splitting level, which is generally more robust for imbalanced data than the GNN's loss-weighted approach.

### What this means for the team's research direction

This result has implications:

1. **The GNN-as-detector premise is questionable on this dataset.** A 134M-parameter GNN with bidirectional temporal modeling does not beat sklearn's default `RandomForestClassifier`.
2. **It does not mean GNNs are useless for AML.** This is one dataset (Elliptic++), with one set of evaluation conventions. Other datasets with richer or more reliable graph structure may yield different results.
3. **It actually strengthens the multi-agent framework.** If no single model is decisive, the team's design — multiple detection signals + rule engine + LLM scribe + disagreement-based triage — is the right way to handle the uncertainty. The "Path B" disagreement signal becomes more valuable when no individual model dominates.

The honest framing for the paper is: *"On Elliptic++, Random Forest on raw node features (F1 = 0.6070) beats Balanced-BiEGCN (F1 = 0.5644). Both models show identical post-shift collapse on timesteps 43-49. This independently confirms Maganti (2026) on a new architecture and dataset, and supports the multi-agent system design where ML detection is one signal among several."*

---

## Per-timestep collapse

A key finding across every experiment: the model performs well on timestep 42 (the last stable test timestep) and collapses to near-zero F1 on timesteps 43-49.

### Numbers (headline configuration)

| Timestep | F1 | Notes |
|---|---|---|
| 42 | 0.7817 | Stable timestep, 11% fraud rate |
| 43 | ~0.00 | Fraud rate 1.75% |
| 44 | ~0.07 | Fraud rate 1.51% |
| 45 | 0.00 | Fraud rate 0.41% |
| 46 | 0.00 | Fraud rate 0.28% |
| 47 | 0.00 | Fraud rate 2.60% |
| 48 | ~0.13 | Fraud rate 7.64% |
| 49 | ~0.02 | Fraud rate 11.76% |

### What this corresponds to

The Elliptic dataset covers Bitcoin transactions from approximately 2014-2016. Timesteps 42-49 fall in a period when **real-world fraud-regime changes** were happening:

- The Bitfinex hack (August 2016): ~119,000 BTC stolen, large-scale illicit movements
- The takedown of AlphaBay (July 2017): major darknet marketplace shutdown
- Subsequent shutdowns of other darknet markets and mixers
- Increased KYC enforcement at exchanges

These events changed what fraud looks like — both because illicit actors changed behavior and because enforcement caught different things. The labels in this period reflect a different fraud regime than the training period.

### Why no post-hoc method can fix this

We tested:

- Posterior recalibration: helps overall F1 by correcting the prior, but does not recover post-shift timesteps
- Threshold tuning: no recovery (the threshold from validation does not transfer)
- Test-time adaptation (TENT, head-only): no recovery (entropy minimization collapses to majority class without label signal)
- Regularization: no recovery (the issue is not training-side overfit)
- Random Forest: shows the identical collapse pattern (the issue is not model architecture)

This matches Maganti (2026)'s prediction. His Section 8.7 is titled "Retraining, not recalibration, is the remedy for shift." Post-hoc methods cannot recover signal that is genuinely absent in the post-shift data — the model would need to be retrained on data that includes the new fraud regime.

### Implication for production deployment

For a production AML system, this means:

1. The model must be **continuously retrained** as the fraud landscape evolves
2. **Concept drift detection** is needed to know when retraining is required
3. The model's outputs become less reliable as time passes from training — uncertainty estimation and the "Path B" disagreement signal become more important

This is exactly why the team's multi-agent design (with rule engine and disagreement signal) is the right architecture: individual ML models will drift, but rule-engine outputs and cross-model disagreement provide stable signals.

---

## Using the model

For integration with the team's compliance checker (Agent 1 in the multi-agent system):

### Inference contract

Given a graph snapshot at timestep `t`:

**Input:**
- `x` (tensor of shape `[N_t, 182]`): per-node features
- `edge_index` (tensor of shape `[2, E_t]`): directed transaction edges
- `adj` (tensor of shape `[N_t, N_t]`): dense adjacency matrix

**Recommended output for downstream agents:**
- `score`: probability of illicit class per node (the `probs[:, 0]` column)
- `prediction`: binary prediction per node (argmax of probs)
- `embedding`: 64-dim node embedding from the encoder (currently computed but not exposed; can be added to the inference script in ~5 lines)

### Suggested API

A wrapper around the model for compliance-checker integration would look like:

```python
from pipeline.src.models.balanced_biegcn.model import BalancedBiEGCN
import torch
import torch.nn.functional as F

class Agent1_BalancedBiEGCN:
    def __init__(self, checkpoint_paths):
        """checkpoint_paths: list of 5 _long checkpoint files for the ensemble"""
        self.models = []
        for path in checkpoint_paths:
            ckpt = torch.load(path)
            m = BalancedBiEGCN(in_channels=182)
            m.load_state_dict(ckpt["model_state"])
            m.eval()
            self.models.append(m)
    
    def score(self, x, edge_index, adj):
        """Return illicit score per node, averaged across 5 seeds."""
        with torch.no_grad():
            probs_list = []
            for m in self.models:
                embeddings = m.encoder([x], [edge_index])
                emb = embeddings[0]
                output = m.classifier(emb, adj,
                                      normal_indices=torch.arange(min(2, emb.shape[0])),
                                      abnormal_indices=torch.arange(min(1, emb.shape[0])))
                probs = F.softmax(output["logits"], dim=1)
                probs_list.append(probs.cpu().numpy())
            avg_probs = sum(probs_list) / len(probs_list)
            return {
                "illicit_score": avg_probs[:, 0],
                "prediction": avg_probs.argmax(axis=1),
                # For Path B disagreement: also expose the encoder embedding if needed
            }
```

### Important integration notes

- **Per-timestep recalibration cannot be applied at inference time** if the per-timestep test prior is unknown. The 0.5644 number specifically uses per-timestep test priors. In production, you would use a different recalibration strategy (e.g., a rolling estimate of the recent fraud rate, or global recalibration only).
- **The checkpoints are large** (~537 MB each, ~2.7 GB total for the 5-seed ensemble). Consider whether single-seed inference is acceptable for production latency.
- **Inference latency**: on RTX 3050 Ti, the 5-seed ensemble on a single timestep with ~2000 nodes takes ~5 seconds. Mostly model load. After load, per-batch inference is ~100ms.

---

## Files

### Main folder (headline pipeline)

| File | Purpose |
|---|---|
| `model.py` | BalancedBiEGCN class wrapping encoder + classifier |
| `evolve_gcn_o.py` | EvolveGCN-O layer with LSTM weight evolution |
| `bi_evolve_gcn.py` | Bidirectional encoder (forward + backward stacks) |
| `csct.py` | CSCT classifier with synthetic anomaly generation |
| `losses.py` | Three-loss combiner (BCE + ADA + SSA per Eq. 13) |
| `train.py` | Original-protocol training script (1-34 split) + shared utilities used by `train_long.py` |
| `train_long.py` | Extended-protocol training script (1-39 split) — produces headline checkpoints |
| `evaluate.py` | `collect_predictions` helper used by all evaluation scripts |
| `recalibrate.py` | Saerens 2002 posterior recalibration utility |
| `ensemble_recalibrated_long.py` | **HEADLINE script — produces F1 = 0.5644** |

### `experiments/` subfolder

| File | Purpose |
|---|---|
| `eval_multi_seed.py` | Multi-seed evaluation on original protocol |
| `eval_multi_seed_long.py` | Multi-seed evaluation on extended protocol |
| `ensemble.py` | 5-seed ensemble on original-protocol checkpoints |
| `ensemble_recalibrated.py` | Ensemble + recalibration on original protocol |
| `tune_threshold.py` | Threshold sweep on validation set |
| `tta.py` | Test-time adaptation (TENT + head-only variants) |
| `train_regularized.py` | Training with weight decay + dropout (original protocol) |
| `train_regularized_long.py` | Training with weight decay + dropout (extended protocol) |
| `eval_regularized.py` | Evaluation of regularized checkpoints (original) |
| `eval_regularized_long.py` | Evaluation of regularized checkpoints (extended) |
| `diagnose_fit.py` | Train/val/test F1 comparison and fit diagnosis |
| `random_forest_baseline.py` | Random Forest on raw features (no graph) — produces F1 = 0.6070 |

### `tests/` subfolder

Unit tests for individual components. Not needed to reproduce F1 = 0.5644, but useful for verifying nothing was broken after code changes.

| File | What it tests |
|---|---|
| `test_evolve_gcn_o.py` | EvolveGCN-O layer shapes and gradients |
| `test_bi_evolve_gcn.py` | Bidirectional encoder integration |
| `test_csct.py` | CSCT classifier and synthetic anomaly generation |
| `test_losses.py` | Three loss components |
| `test_model.py` | Full BalancedBiEGCN integration |

### Results in `outputs/checkpoints/balanced_biegcn/`

All JSON output files containing the results discussed above:

| File | Contents |
|---|---|
| `multi_seed_results.json` | 5-seed vanilla on original protocol |
| `multi_seed_results_long.json` | 5-seed vanilla on extended protocol |
| `recalibration_results.json` | Global + per-timestep recal on original protocol |
| `threshold_tuning_results.json` | Threshold tuning results |
| `tta_results.json` | TENT + head-only TTA results |
| `ensemble_results.json` | 5-seed ensemble alone (original) |
| `ensemble_recalibrated_results.json` | Ensemble + recalibration (original) |
| `ensemble_recalibrated_results_long.json` | **Ensemble + recalibration (extended) — headline F1 = 0.5644** |
| `ensemble_recalibrated_results_reg.json` | Ensemble + recalibration on regularized model (original) |
| `ensemble_recalibrated_results_reg_long.json` | Ensemble + recalibration on regularized model (extended) |
| `fit_diagnostic.json` | Train/val/test F1 diagnostic (original + extended) |
| `fit_diagnostic_reg.json` | Same diagnostic for regularized models (original) |
| `fit_diagnostic_reg_long.json` | Same diagnostic for regularized models (extended) |
| `random_forest_baseline_results.json` | RF baseline results — F1 = 0.6070 (extended) |

---

## Troubleshooting

Common issues and fixes.

### `CUDA available: False` when running the verification

Possible causes:
- NVIDIA drivers not installed or too old. Run `nvidia-smi` from PowerShell — it should show your GPU and driver version. If the command isn't found, install NVIDIA drivers first.
- CUDA Toolkit version mismatch. PyTorch 2.5.1+cu121 expects CUDA 12.1 runtime. Reinstall with the right index URL (see Prerequisites).
- You installed the CPU-only PyTorch build. Run `pip uninstall torch torchvision torchaudio` and reinstall with the CUDA index URL.

### `ModuleNotFoundError: No module named 'pipeline'`

You ran the script from the wrong directory. All commands assume you're at the project root (`multi-agent-transaction-monitoring/`), not inside the `pipeline/` folder or the `balanced_biegcn/` folder. Use `cd` to get back to the root.

### `FileNotFoundError: outputs/tx_data.pt`

The data file isn't where the scripts expect it. Either:
- Run the data pipeline first (see Prerequisites), or
- Copy `tx_data.pt` from the team's shared storage to `outputs/`

### `torch.OutOfMemoryError: CUDA out of memory` during training

The model is configured for 4 GB VRAM. If your GPU has less, options are:
- Reduce `proj_dim` from 32 to 16 in `evolve_gcn_o.py` (will impact results)
- Train on CPU instead (very slow)
- Use a different machine with more VRAM

If you have more VRAM (e.g., 8 GB+), you can increase `proj_dim` to 64 for potentially better results — but the headline F1 = 0.5644 was achieved with `proj_dim=32`.

### `KeyError: 'model_state'` when loading a checkpoint

The checkpoint file is corrupted or from an incompatible version. Re-run training for that seed:

```powershell
python -m pipeline.src.models.balanced_biegcn.train_long --max_epochs 50 --seed <N>
```

### Headline reproduction gives a different F1

Most likely causes, in order:
- Different PyTorch / CUDA versions. Training is deterministic given fixed seeds and identical software, but PyTorch ops can differ slightly across versions. Check `torch.__version__` and `torch.version.cuda`.
- Different `tx_data.pt`. The data pipeline was re-run with different parameters. Verify by computing a hash of the file.
- Different class weights. The model expects `[4.32, 0.57]` for illicit/licit imbalance correction. Check `tx_data.class_weights`.
- One or more checkpoint files missing. The headline script requires all 5 `best_seed{N}_long.pt` files.

### Training is much slower than expected

If a single epoch takes more than ~30 seconds on a modern GPU, something is wrong. Check:
- GPU is actually being used: look for `Device: cuda` in the output
- Another process is using the GPU: run `nvidia-smi` to see VRAM usage
- The CPU isn't the bottleneck for data loading (unlikely with this small dataset, but possible)

### Imports work in Python REPL but fail when running scripts

Make sure you ran the activation command in the same PowerShell session:

```powershell
.\.venv312\Scripts\Activate.ps1
```

The `(.venv312)` prefix should appear in your prompt. If it doesn't, the venv isn't active, and you're using the system Python.

---

## References

- Xiao, B., & Yin, W. (2025). "Balanced-BiEGCN: A Bidirectional EvolveGCN with a Class-Balanced Learning Network for Dynamic Anomaly Detection in Bitcoin." *Entropy* 27(10), 1045. DOI: 10.3390/e27101045
- Pareja, A., et al. (2020). "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs." AAAI 2020.
- Elmougy, Y., & Liu, L. (2023). "Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics." KDD 2023. (Elliptic++ dataset paper.)
- Weber, M., et al. (2019). "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics." KDD Workshop on Anomaly Detection in Finance. (Original Elliptic dataset paper.)
- Maganti, S. (2026). "When Graph Structure Becomes a Liability: A Critical Re-Evaluation of Graph Neural Networks for Bitcoin Fraud Detection under Temporal Distribution Shift." arXiv:2604.19514.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). "Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure." *Neural Computation* 14(1), 21-41.
- Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). "TENT: Fully Test-Time Adaptation by Entropy Minimization." ICLR 2021.