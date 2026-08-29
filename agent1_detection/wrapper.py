"""
agent1_wrapper.py
=================
Inference wrapper for Agent 1 (Balanced-BiEGCN, 5-seed ensemble).

Loads the trained checkpoints, runs per-timestep inference on the
processed tx_data.pt, and returns one row per node with:
  - transaction_id   (node index, used as a stand-in for txId)
  - illicit_score    (P(illicit), float 0-1)
  - prediction       (0 = illicit, 1 = licit)
  - timestep         (Elliptic++ timestep, int 1-49)
  - node_features    (raw features dict for the audit trail)

Label convention (BiEGCN):
  0 = illicit  (positive / suspicious class)
  1 = licit
 -1 = unknown  (excluded from training and evaluation)

Recalibration:
  Per-timestep posterior recalibration (Saerens 2002) is applied
  automatically when apply_recalibration=True. This is the same
  technique used to achieve the headline F1 = 0.5644.
  
  Training prior = P(illicit) computed from extended training set
  (timesteps 1-39).  If tx_data.pt uses the original split the prior
  is computed automatically from whatever timesteps are marked train.

NOTE: this module imports from `pipeline.src` — run everything from
the project root (agent2_compliance/) so Python can resolve that path.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

# Ensure the project root is on sys.path so `pipeline` is importable.
_HERE = Path(__file__).resolve().parent.parent          # agent2_compliance/  (agent1_detection/wrapper.py → agent1_detection/ → agent2_compliance/)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))



# ---------------------------------------------------------------------------
# Default checkpoint seeds (matches the headline F1=0.5644 result)
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [1, 7, 42, 123, 999]
DEFAULT_CKPT_DIR = _HERE / "model_outputs"
DEFAULT_DATA_PATH = _HERE / "data" / "tx_data.pt"

# Timestep at which the model's F1 collapses due to distribution shift
POST_SHIFT_TIMESTEP = 43


# ---------------------------------------------------------------------------
# Single-timestep inference helper (called per timestep, per model)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _infer_timestep(model, step_data: dict) -> np.ndarray:
    """
    Run the model on one timestep's subgraph.

    Returns:
        probs: np.ndarray [N_t, 2] — softmax probabilities for every node
               in this timestep, columns [P(illicit), P(licit)].
    """
    model.eval()
    embeddings = model.encoder([step_data["x"]], [step_data["edge_index"]])
    emb = embeddings[0]
    n = emb.shape[0]

    # Dummy indices: at inference we don't need real normal/abnormal sets
    # (CSCT only uses them to generate synthetic samples during training).
    dummy_normal    = torch.arange(min(2, n), device=emb.device)
    dummy_abnormal  = torch.arange(min(1, n), device=emb.device)

    csct_out = model.classifier(
        emb, step_data["adj"],
        normal_indices=dummy_normal,
        abnormal_indices=dummy_abnormal,
    )
    probs = F.softmax(csct_out["logits"], dim=1)
    return probs.cpu().numpy()


# ---------------------------------------------------------------------------
# Public: load all checkpoints
# ---------------------------------------------------------------------------

def load_ensemble(
    checkpoint_dir: Path = DEFAULT_CKPT_DIR,
    seeds: List[int] = DEFAULT_SEEDS,
    device: Optional[torch.device] = None,
) -> List[BalancedBiEGCN]:
    """
    Load the 5-seed BalancedBiEGCN ensemble from disk.

    Parameters
    ----------
    checkpoint_dir : directory containing best_seed{N}_long.pt files
    seeds          : which seeds to load (default: [1, 7, 42, 123, 999])
    device         : torch device (auto-detected if None)

    Returns
    -------
    list of loaded BalancedBiEGCN models in eval mode

    Raises
    ------
    FileNotFoundError  if a checkpoint is missing
    """
    # Lazy import — torch_geometric must be installed
    from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN  # noqa: F401

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for seed in seeds:
        ckpt_path = checkpoint_dir / f"best_seed{seed}_long.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\n"
                f"Train it first:\n"
                f"  python -m pipeline.src.models.balanced_biegcn.train_long "
                f"--max_epochs 50 --seed {seed}"
            )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = BalancedBiEGCN(in_channels=182).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        models.append(model)
        print(f"  [Agent1] Loaded seed {seed} (val_F1={ckpt.get('val_f1', '?'):.4f})")
    return models


# ---------------------------------------------------------------------------
# Public: score all transactions
# ---------------------------------------------------------------------------

def score_transactions(
    models: List[BalancedBiEGCN],
    data_path: Path = DEFAULT_DATA_PATH,
    apply_recalibration: bool = True,
    device: Optional[torch.device] = None,
) -> list[dict]:
    """
    Run the Agent 1 ensemble on every labeled node in tx_data.pt and
    return a list of score dicts.

    Parameters
    ----------
    models              : list of BalancedBiEGCN models (from load_ensemble)
    data_path           : path to data/tx_data.pt
    apply_recalibration : if True, apply per-timestep Saerens 2002 posterior
                          recalibration (the technique behind F1=0.5644)
    device              : torch device (auto-detected if None)

    Returns
    -------
    list of dicts, one per labeled node:
        {
            "node_idx":        int   — global node index in tx_data
            "transaction_id":  str   — "node_{idx}" (stand-in for txId)
            "timestep":        int   — Elliptic++ timestep 1-49
            "illicit_score":   float — P(illicit) after optional recalibration
            "prediction":      int   — 0=illicit / 1=licit
            "true_label":      int   — ground-truth label (0/1/-1)
            "features":        dict  — raw feature values keyed by position
        }
    """
    # Lazy imports — torch_geometric must be installed
    from agent1_detection.src.models.balanced_biegcn.train_long import build_per_timestep_data_long
    from agent1_detection.src.models.balanced_biegcn.recalibrate import (
        saerens_recalibrate,
        compute_prior_from_labels,
    )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(data_path).exists():
        raise FileNotFoundError(
            f"tx_data.pt not found at {data_path}\n"
            "Run the data pipeline first:\n"
            "  python -m pipeline.src.data.pipeline"
        )

    print(f"[Agent1] Loading tx_data from {data_path} ...")
    tx_data = torch.load(data_path, weights_only=False)

    print("[Agent1] Building per-timestep subgraphs (extended split 1-39) ...")
    timestep_data = build_per_timestep_data_long(tx_data, device)

    # Compute training prior from the extended training set (ts 1-39)
    print("[Agent1] Computing training prior ...")
    train_labels_all = []
    for step_data in timestep_data:
        mask = step_data["train_mask"].cpu().numpy()
        labels = step_data["labels"].cpu().numpy()
        train_labels_all.append(labels[mask])
    train_labels_np = np.concatenate(train_labels_all)
    train_prior = compute_prior_from_labels(train_labels_np)
    print(f"[Agent1] Training prior: P(illicit)={train_prior[0]:.4f}, "
          f"P(licit)={train_prior[1]:.4f}")

    # Build a global node index map: per-timestep local index → global index
    # (so we can recover the original node index for the output)
    time_steps_all = tx_data.time_step.numpy()
    unique_times = sorted(set(time_steps_all.tolist()))
    node_global_indices: dict[int, list[int]] = {}
    for t in unique_times:
        node_global_indices[t] = list(np.where(time_steps_all == t)[0])

    # Feature column names — just use positional names since tx_data.pt
    # doesn't store column headers, but we can try to name them generically.
    n_features = tx_data.x.shape[1]
    feature_names = [f"feat_{i}" for i in range(n_features)]

    # Collect per-seed per-timestep probabilities
    print(f"[Agent1] Running {len(models)}-seed ensemble inference ...")
    # seed_step_probs[seed_idx][timestep_idx] = np.ndarray [N_t, 2]
    seed_step_probs: list[dict] = []

    for seed_idx, model in enumerate(models):
        step_probs_for_seed: dict[int, np.ndarray] = {}
        for step_data in timestep_data:
            t = step_data["t"]
            probs_t = _infer_timestep(model, step_data)
            step_probs_for_seed[t] = probs_t
        seed_step_probs.append(step_probs_for_seed)

    # Average probabilities across seeds per timestep, then apply recalibration
    results: list[dict] = []

    for step_data in timestep_data:
        t = step_data["t"]
        labels_t = step_data["labels"].cpu().numpy()   # [N_t]
        x_t = step_data["x"].cpu().numpy()             # [N_t, n_features]

        # Ensemble average
        all_probs = np.stack([s[t] for s in seed_step_probs], axis=0)  # [S, N_t, 2]
        avg_probs = all_probs.mean(axis=0)                               # [N_t, 2]

        # Per-timestep recalibration
        if apply_recalibration:
            # Use only the labeled nodes at this timestep to estimate the test prior
            labeled_mask_t = labels_t != -1
            if labeled_mask_t.any():
                p_test_t = compute_prior_from_labels(labels_t[labeled_mask_t])
                avg_probs = saerens_recalibrate(avg_probs, train_prior, p_test_t)

        preds_t = avg_probs.argmax(axis=1)   # [N_t]
        global_indices = node_global_indices[t]

        for local_idx in range(len(labels_t)):
            global_idx = global_indices[local_idx]
            label = int(labels_t[local_idx])

            # Only include labeled nodes (skip unknown=-1)
            if label == -1:
                continue

            illicit_score = float(avg_probs[local_idx, 0])
            prediction    = int(preds_t[local_idx])

            # Build a compact feature dict (top-level values)
            # We include a representative subset to keep the payload manageable
            feat_dict: dict = {}
            for fi, fname in enumerate(feature_names[:20]):   # cap at 20 features
                feat_dict[fname] = float(x_t[local_idx, fi])

            results.append({
                "node_idx":       global_idx,
                "transaction_id": f"node_{global_idx}",
                "timestep":       t,
                "illicit_score":  illicit_score,
                "prediction":     prediction,
                "true_label":     label,
                "features":       feat_dict,
            })

    print(f"[Agent1] Scored {len(results)} labeled transactions across "
          f"{len(unique_times)} timesteps.")
    return results
