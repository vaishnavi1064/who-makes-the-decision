"""
Test-Time Adaptation (TTA) for Balanced-BiEGCN.

For each test timestep:
  1. Save model state
  2. Run K gradient steps of entropy minimization on UNLABELED nodes
  3. Predict on labeled nodes
  4. Restore original model state (reset before next timestep)

Two methods compared:
  - TENT (full):   adapt all parameters
  - Head-only:     freeze encoder, adapt only CSCT classifier

Reference for entropy-based TTA:
  Wang et al., "TENT: Fully Test-Time Adaptation by Entropy Minimization",
  ICLR 2021.

We use a small adaptation LR (5e-5) and K=10 steps as defaults.
Per-timestep reset prevents accumulation/leakage across timesteps.
"""
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
)

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.train import build_per_timestep_data


SEEDS = [1, 7, 42, 123, 999]
DEFAULT_K = 10
DEFAULT_LR = 5e-5


# =========================================================================
# Forward pass that returns gradient-tracked probabilities
# =========================================================================

def model_forward_probs(model, step_data):
    """
    Run one forward pass and return probabilities [N_t, 2].
    Differentiable — used for both adaptation and inference here.
    
    Uses dummy normal/abnormal indices because TTA does not depend on
    pseudo-anomaly generation; we only care about the MLP output.
    """
    embeddings = model.encoder([step_data["x"]], [step_data["edge_index"]])
    emb = embeddings[0]
    
    n = emb.shape[0]
    dummy_normal = torch.arange(min(2, n), device=emb.device)
    dummy_abnormal = torch.arange(min(1, n), device=emb.device)
    
    csct_output = model.classifier(
        emb, step_data["adj"],
        normal_indices=dummy_normal,
        abnormal_indices=dummy_abnormal,
    )
    logits = csct_output["logits"]
    probs = F.softmax(logits, dim=1)
    return probs


def entropy_loss(probs, eps=1e-8):
    """
    Mean per-sample entropy. Lower = more confident predictions.
    
    H(p) = -sum_i p_i * log(p_i)
    """
    return -(probs * torch.log(probs + eps)).sum(dim=1).mean()


# =========================================================================
# Adaptation
# =========================================================================

def prepare_for_tta(model, method):
    """
    Configure the model for adaptation according to method.
    
    method='tent':       all parameters trainable
    method='head_only':  encoder frozen, classifier trainable
    
    Returns the list of parameters to optimize.
    """
    if method == "tent":
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    elif method == "head_only":
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for p in model.classifier.parameters():
            p.requires_grad_(True)
        params = list(model.classifier.parameters())
    else:
        raise ValueError(f"Unknown TTA method: {method}")
    return params


def adapt_one_timestep(model, step_data, method, K, lr):
    """
    Adapt model on this timestep's UNLABELED nodes (no labels used).
    
    Loss: entropy minimization across all nodes (labeled + unlabeled),
    since we don't peek at labels — we just push toward confident predictions.
    """
    params = prepare_for_tta(model, method)
    optimizer = torch.optim.Adam(params, lr=lr)
    model.train()
    
    for k in range(K):
        optimizer.zero_grad()
        probs = model_forward_probs(model, step_data)
        loss = entropy_loss(probs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
    
    model.eval()


# =========================================================================
# Evaluation: TTA on each test timestep with reset
# =========================================================================

def evaluate_with_tta(base_state_dict, model_template, timestep_data,
                     method, K, lr, mask_key="test_mask"):
    """
    For each test timestep:
      - Load base state
      - Adapt on this timestep
      - Predict on labeled nodes
    Then concatenate predictions across timesteps and compute metrics.
    
    No state carries between timesteps (proper TTA).
    """
    all_preds, all_probs, all_labels = [], [], []
    per_step = []
    
    for step_data in timestep_data:
        if not step_data[mask_key].any():
            continue
        
        # Reset model to base
        model_template.load_state_dict(base_state_dict)
        
        # Adapt on this timestep
        if K > 0:
            adapt_one_timestep(model_template, step_data, method, K, lr)
        
        # Predict
        with torch.no_grad():
            probs = model_forward_probs(model_template, step_data)
        preds = probs.argmax(dim=1)
        
        mask = step_data[mask_key]
        preds_m = preds[mask].cpu().numpy()
        probs_m = probs[mask].cpu().numpy()
        labels_m = step_data["labels"][mask].cpu().numpy()
        
        all_preds.append(preds_m)
        all_probs.append(probs_m)
        all_labels.append(labels_m)
        per_step.append({
            "t": step_data["t"],
            "preds": preds_m, "probs": probs_m, "labels": labels_m,
        })
    
    return (
        np.concatenate(all_preds),
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        per_step,
    )


def compute_metrics(preds, probs, labels):
    """Illicit-class metrics."""
    f1 = f1_score(labels, preds, pos_label=0, zero_division=0)
    prec = precision_score(labels, preds, pos_label=0, zero_division=0)
    rec = recall_score(labels, preds, pos_label=0, zero_division=0)
    illicit_probs = probs[:, 0]
    binary_target = (labels == 0).astype(int)
    try:
        auc_roc = roc_auc_score(binary_target, illicit_probs)
    except ValueError:
        auc_roc = float("nan")
    try:
        auc_pr = average_precision_score(binary_target, illicit_probs)
    except ValueError:
        auc_pr = float("nan")
    return {"f1": f1, "prec": prec, "rec": rec, "auc_roc": auc_roc, "auc_pr": auc_pr}


def f1_at_t42(per_step):
    for step in per_step:
        if step["t"] == 42:
            return f1_score(step["labels"], step["preds"], pos_label=0,
                            zero_division=0)
    return float("nan")


# =========================================================================
# Main: run all conditions on all seeds
# =========================================================================

def evaluate_seed(seed, timestep_data, device):
    """Run original + TENT + head-only TTA on one seed."""
    ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_state = copy.deepcopy(ckpt["model_state"])
    
    model = BalancedBiEGCN(in_channels=182).to(device)
    
    results = {}
    
    # Original (K=0, no adaptation)
    preds, probs, labels, per_step = evaluate_with_tta(
        base_state, model, timestep_data,
        method="tent", K=0, lr=DEFAULT_LR,
    )
    results["original"] = compute_metrics(preds, probs, labels)
    results["original"]["f1_t42"] = f1_at_t42(per_step)
    
    # TENT (full adaptation)
    preds, probs, labels, per_step = evaluate_with_tta(
        base_state, model, timestep_data,
        method="tent", K=DEFAULT_K, lr=DEFAULT_LR,
    )
    results["tent"] = compute_metrics(preds, probs, labels)
    results["tent"]["f1_t42"] = f1_at_t42(per_step)
    
    # Head-only adaptation
    preds, probs, labels, per_step = evaluate_with_tta(
        base_state, model, timestep_data,
        method="head_only", K=DEFAULT_K, lr=DEFAULT_LR,
    )
    results["head_only"] = compute_metrics(preds, probs, labels)
    results["head_only"]["f1_t42"] = f1_at_t42(per_step)
    
    return results


def k_sweep_seed42(timestep_data, device):
    """K sweep on seed 42 only to find optimal K."""
    print("\n" + "=" * 80)
    print("K SWEEP ON SEED 42 (diagnostic)")
    print("=" * 80)
    
    ckpt_path = Path("outputs/checkpoints/balanced_biegcn/best_seed42.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_state = copy.deepcopy(ckpt["model_state"])
    model = BalancedBiEGCN(in_channels=182).to(device)
    
    Ks = [0, 1, 5, 10, 20, 50]
    
    print(f"{'K':>4}  {'method':>12}  {'F1':>7}  {'prec':>7}  {'rec':>7}  "
          f"{'AUC_ROC':>8}  {'F1_t42':>7}")
    print("-" * 80)
    
    for method in ["tent", "head_only"]:
        for K in Ks:
            preds, probs, labels, per_step = evaluate_with_tta(
                base_state, model, timestep_data,
                method=method, K=K, lr=DEFAULT_LR,
            )
            m = compute_metrics(preds, probs, labels)
            t42 = f1_at_t42(per_step)
            print(f"{K:>4}  {method:>12}  {m['f1']:>7.4f}  {m['prec']:>7.4f}  "
                  f"{m['rec']:>7.4f}  {m['auc_roc']:>8.4f}  {t42:>7.4f}")
    
    print("=" * 80)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"TTA settings: K={DEFAULT_K}, lr={DEFAULT_LR}")
    
    print("\nLoading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    
    # --- K sweep on seed 42 first (diagnostic) ---
    k_sweep_seed42(timestep_data, device)
    
    # --- Full 5-seed comparison with default K ---
    results_by_seed = {}
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}.pt")
        if not ckpt_path.exists():
            print(f"Missing checkpoint for seed {seed}, skipping")
            continue
        print(f"\nEvaluating seed {seed}...")
        results_by_seed[seed] = evaluate_seed(seed, timestep_data, device)
    
    if not results_by_seed:
        print("No checkpoints found.")
        return
    
    # --- Summary table ---
    print("\n" + "=" * 110)
    print(f"TTA RESULTS (5 seeds, K={DEFAULT_K}, lr={DEFAULT_LR})")
    print("=" * 110)
    print(f"{'condition':>25}  {'F1':>14}  {'precision':>14}  {'recall':>14}  "
          f"{'AUC_ROC':>14}  {'F1_t42':>14}")
    print("-" * 110)
    
    conditions = [
        ("Original (no TTA)", "original"),
        ("TENT (full TTA)", "tent"),
        ("Head-only TTA", "head_only"),
    ]
    
    for label, key in conditions:
        f1s = np.array([results_by_seed[s][key]["f1"] for s in results_by_seed])
        precs = np.array([results_by_seed[s][key]["prec"] for s in results_by_seed])
        recs = np.array([results_by_seed[s][key]["rec"] for s in results_by_seed])
        rocs = np.array([results_by_seed[s][key]["auc_roc"] for s in results_by_seed])
        t42s = np.array([results_by_seed[s][key]["f1_t42"] for s in results_by_seed])
        
        print(f"{label:>25}  "
              f"{f1s.mean():>5.4f} ± {f1s.std():.3f}  "
              f"{precs.mean():>5.4f} ± {precs.std():.3f}  "
              f"{recs.mean():>5.4f} ± {recs.std():.3f}  "
              f"{rocs.mean():>5.4f} ± {rocs.std():.3f}  "
              f"{t42s.mean():>5.4f} ± {t42s.std():.3f}")
    
    print("=" * 110)
    
    # --- Save JSON ---
    out_path = Path("outputs/checkpoints/balanced_biegcn/tta_results.json")
    serializable = {}
    for seed, r in results_by_seed.items():
        serializable[str(seed)] = {
            cond: {k: float(v) for k, v in r[cond].items()}
            for cond in ["original", "tent", "head_only"]
        }
    serializable["__settings__"] = {"K": DEFAULT_K, "lr": DEFAULT_LR}
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()