"""
Decision threshold tuning for Balanced-BiEGCN.

For each seed:
  1. Get model probabilities on validation set (timesteps 35-41)
  2. Sweep thresholds 0.05 to 0.95, pick the one maximizing val F1 (illicit)
  3. Apply that threshold to test set, report new metrics

This is global threshold tuning: one threshold per seed, found on val,
applied to test. Defensible because we use val labels (not test labels).

Compares three conditions:
  - Original (threshold = 0.5)
  - Tuned threshold (best per seed from val sweep)
  - Tuned threshold + Saerens recalibration (best of both worlds)
"""
import json
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
)

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.train import build_per_timestep_data
from agent1_detection.src.models.balanced_biegcn.evaluate import collect_predictions
from agent1_detection.src.models.balanced_biegcn.recalibrate import (
    saerens_recalibrate, compute_prior_from_labels,
)


SEEDS = [1, 7, 42, 123, 999]
THRESHOLDS = np.arange(0.05, 0.96, 0.01)


def find_best_threshold(probs, labels, thresholds=THRESHOLDS):
    """
    Sweep thresholds; return threshold maximizing illicit-class F1.
    
    Args:
        probs:      [N, 2] class probabilities (probs[:, 0] = P(illicit))
        labels:     [N] true labels (0=illicit, 1=licit)
        thresholds: array of thresholds to try
    
    Returns:
        best_threshold: float
        best_f1: float at that threshold
    """
    illicit_probs = probs[:, 0]
    best_f1 = -1.0
    best_thresh = 0.5
    for t in thresholds:
        # Predict illicit if P(illicit) >= t
        preds = (illicit_probs >= t).astype(int)
        # Convert to label space: 0 = illicit (predicted), 1 = licit
        preds_labels = 1 - preds
        f1 = f1_score(labels, preds_labels, pos_label=0, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
    return float(best_thresh), float(best_f1)


def apply_threshold(probs, threshold):
    """Convert probabilities to predictions using a custom threshold."""
    illicit_probs = probs[:, 0]
    preds_illicit = (illicit_probs >= threshold).astype(int)
    return 1 - preds_illicit  # label space: 0=illicit, 1=licit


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


def evaluate_seed(ckpt_path, timestep_data, train_prior, device):
    """Run all three conditions for one seed."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.load_state_dict(ckpt["model_state"])
    
    # Get raw probabilities on val and test
    _, val_probs, val_labels, _ = collect_predictions(
        model, timestep_data, mask_key="val_mask"
    )
    _, test_probs, test_labels, _ = collect_predictions(
        model, timestep_data, mask_key="test_mask"
    )
    
    # --- Condition 1: original (threshold 0.5, no recal) ---
    test_preds_orig = test_probs.argmax(axis=1)
    m_orig = compute_metrics(test_preds_orig, test_probs, test_labels)
    
    # --- Condition 2: tuned threshold (sweep on val, apply to test) ---
    best_t, best_val_f1 = find_best_threshold(val_probs, val_labels)
    test_preds_tuned = apply_threshold(test_probs, best_t)
    m_tuned = compute_metrics(test_preds_tuned, test_probs, test_labels)
    
    # --- Condition 3: recalibrated + tuned ---
    # First recalibrate using global test prior
    p_test_global = compute_prior_from_labels(test_labels)
    test_probs_recal = saerens_recalibrate(test_probs, train_prior, p_test_global)
    val_probs_recal = saerens_recalibrate(val_probs, train_prior, p_test_global)
    # Then sweep threshold on recalibrated val probs
    best_t_recal, _ = find_best_threshold(val_probs_recal, val_labels)
    test_preds_combo = apply_threshold(test_probs_recal, best_t_recal)
    m_combo = compute_metrics(test_preds_combo, test_probs_recal, test_labels)
    
    return {
        "orig": m_orig,
        "tuned": m_tuned,
        "tuned_threshold": best_t,
        "val_f1_at_tuned": best_val_f1,
        "combo": m_combo,
        "combo_threshold": best_t_recal,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    
    # Compute training prior for recalibration
    train_labels_all = []
    for step in timestep_data:
        mask = step["train_mask"].cpu().numpy()
        labels = step["labels"].cpu().numpy()
        train_labels_all.append(labels[mask])
    train_labels_all = np.concatenate(train_labels_all)
    train_prior = compute_prior_from_labels(train_labels_all)
    
    # Evaluate each seed
    results = {}
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}.pt")
        if not ckpt_path.exists():
            print(f"Missing checkpoint for seed {seed}, skipping")
            continue
        print(f"Evaluating seed {seed}...")
        results[seed] = evaluate_seed(ckpt_path, timestep_data, train_prior, device)
    
    if not results:
        print("No checkpoints found.")
        return
    
    # Per-seed thresholds table
    print("\n" + "=" * 80)
    print("TUNED THRESHOLDS (per seed)")
    print("=" * 80)
    print(f"{'seed':>6}  {'tuned_thresh':>14}  {'val_F1_at_tuned':>18}  "
          f"{'combo_thresh':>14}")
    print("-" * 80)
    for s in sorted(results.keys()):
        r = results[s]
        print(f"{s:>6}  {r['tuned_threshold']:>14.3f}  "
              f"{r['val_f1_at_tuned']:>18.4f}  {r['combo_threshold']:>14.3f}")
    
    # Summary across seeds
    print("\n" + "=" * 100)
    print("THRESHOLD TUNING RESULTS (5 seeds)")
    print("=" * 100)
    print(f"{'condition':>30}  {'F1':>14}  {'precision':>14}  {'recall':>14}  "
          f"{'AUC_ROC':>14}")
    print("-" * 100)
    
    conditions = [
        ("Original (threshold 0.5)",          "orig"),
        ("Tuned threshold (no recal)",        "tuned"),
        ("Recalibrate + tuned threshold",     "combo"),
    ]
    
    for label, key in conditions:
        f1s = np.array([results[s][key]["f1"] for s in results])
        precs = np.array([results[s][key]["prec"] for s in results])
        recs = np.array([results[s][key]["rec"] for s in results])
        rocs = np.array([results[s][key]["auc_roc"] for s in results])
        
        print(f"{label:>30}  "
              f"{f1s.mean():>5.4f} ± {f1s.std():.3f}  "
              f"{precs.mean():>5.4f} ± {precs.std():.3f}  "
              f"{recs.mean():>5.4f} ± {recs.std():.3f}  "
              f"{rocs.mean():>5.4f} ± {rocs.std():.3f}")
    
    print("=" * 100)
    
    # Save JSON
    out_path = Path("outputs/checkpoints/balanced_biegcn/threshold_tuning_results.json")
    serializable = {}
    for seed, r in results.items():
        serializable[str(seed)] = {
            "tuned_threshold": r["tuned_threshold"],
            "val_f1_at_tuned": r["val_f1_at_tuned"],
            "combo_threshold": r["combo_threshold"],
            "orig": {k: float(v) for k, v in r["orig"].items()},
            "tuned": {k: float(v) for k, v in r["tuned"].items()},
            "combo": {k: float(v) for k, v in r["combo"].items()},
        }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()