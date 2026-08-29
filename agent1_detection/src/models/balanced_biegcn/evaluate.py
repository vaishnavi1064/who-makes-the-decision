"""
Evaluation script for Balanced-BiEGCN.

Loads the best checkpoint saved by train.py and computes test-set metrics
on time steps 42-49 (the period never seen during training).

Reports:
  - Aggregate illicit-class F1, precision, recall (pos_label=0)
  - AUC-ROC and AUC-PR (probability-based, not threshold-based)
  - Per-timestep F1 breakdown
  - Confusion matrix

pos_label=0 because in our convention 0=illicit, 1=licit.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.train import build_per_timestep_data


@torch.no_grad()
def collect_predictions(model, timestep_data, mask_key="test_mask"):
    """
    Run model on each timestep, collect predictions and probabilities
    on labeled nodes in the chosen mask.
    
    Returns:
        all_preds:  [N_labeled] integer predictions (0 or 1)
        all_probs:  [N_labeled, 2] probability per class
        all_labels: [N_labeled] true labels
        per_step:   list of (t, preds, probs, labels) for per-timestep analysis
    """
    model.eval()
    
    all_preds, all_probs, all_labels = [], [], []
    per_step = []
    
    for step_data in timestep_data:
        if not step_data[mask_key].any():
            continue
        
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
        preds = logits.argmax(dim=1)
        
        mask = step_data[mask_key]
        preds_masked = preds[mask].cpu().numpy()
        probs_masked = probs[mask].cpu().numpy()
        labels_masked = step_data["labels"][mask].cpu().numpy()
        
        all_preds.append(preds_masked)
        all_probs.append(probs_masked)
        all_labels.append(labels_masked)
        
        per_step.append({
            "t": step_data["t"],
            "preds": preds_masked,
            "probs": probs_masked,
            "labels": labels_masked,
        })
    
    return (
        np.concatenate(all_preds),
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        per_step,
    )


def compute_metrics(preds, probs, labels, label_name=""):
    """Compute all illicit-class metrics."""
    # F1, precision, recall on illicit class (pos_label=0)
    f1 = f1_score(labels, preds, pos_label=0, zero_division=0)
    prec = precision_score(labels, preds, pos_label=0, zero_division=0)
    rec = recall_score(labels, preds, pos_label=0, zero_division=0)
    
    # AUC-ROC and AUC-PR use illicit-class probability
    # Illicit is class 0, so we use probability of class 0.
    illicit_probs = probs[:, 0]
    # For AUC, sklearn expects positive class = 1, so we use (labels == 0) as binary target.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="outputs/tx_data.pt")
    parser.add_argument("--checkpoint", type=str,
                        default="outputs/checkpoints/balanced_biegcn/best.pt")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load data
    print("\nLoading data...")
    tx_data = torch.load(args.data_path, weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    
    # Load model + checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.load_state_dict(ckpt["model_state"])
    
    print(f"Best epoch: {ckpt['epoch']}")
    print(f"Val F1 at that epoch: {ckpt['val_f1']:.4f}")
    
    # ============================================================
    # Validation metrics (for sanity check vs training log)
    # ============================================================
    print("\n" + "=" * 70)
    print("VALIDATION SET (time steps 35-41) — sanity check")
    print("=" * 70)
    val_preds, val_probs, val_labels, val_per_step = collect_predictions(
        model, timestep_data, mask_key="val_mask"
    )
    val_m = compute_metrics(val_preds, val_probs, val_labels)
    print(f"F1 (illicit):    {val_m['f1']:.4f}")
    print(f"Precision:       {val_m['prec']:.4f}")
    print(f"Recall:          {val_m['rec']:.4f}")
    print(f"AUC-ROC:         {val_m['auc_roc']:.4f}")
    print(f"AUC-PR:          {val_m['auc_pr']:.4f}")
    
    # ============================================================
    # Test metrics (the real result)
    # ============================================================
    print("\n" + "=" * 70)
    print("TEST SET (time steps 42-49) — the real result")
    print("=" * 70)
    test_preds, test_probs, test_labels, test_per_step = collect_predictions(
        model, timestep_data, mask_key="test_mask"
    )
    test_m = compute_metrics(test_preds, test_probs, test_labels)
    print(f"F1 (illicit):    {test_m['f1']:.4f}")
    print(f"Precision:       {test_m['prec']:.4f}")
    print(f"Recall:          {test_m['rec']:.4f}")
    print(f"AUC-ROC:         {test_m['auc_roc']:.4f}")
    print(f"AUC-PR:          {test_m['auc_pr']:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
    print(f"\nConfusion matrix (rows=true, cols=pred):")
    print(f"               pred_illicit  pred_licit")
    print(f"true_illicit:  {cm[0, 0]:>10d}   {cm[0, 1]:>9d}")
    print(f"true_licit:    {cm[1, 0]:>10d}   {cm[1, 1]:>9d}")
    
    # ============================================================
    # Per-timestep breakdown
    # ============================================================
    print("\n" + "=" * 70)
    print("PER-TIMESTEP TEST METRICS")
    print("=" * 70)
    print(f"{'timestep':>10} {'n':>8} {'illicit':>8} {'licit':>8} "
          f"{'F1':>8} {'prec':>8} {'rec':>8}")
    print("-" * 70)
    for step in test_per_step:
        n = len(step["labels"])
        n_illicit = (step["labels"] == 0).sum()
        n_licit = (step["labels"] == 1).sum()
        if n_illicit == 0:
            f1_step = prec_step = rec_step = float("nan")
        else:
            f1_step = f1_score(step["labels"], step["preds"],
                               pos_label=0, zero_division=0)
            prec_step = precision_score(step["labels"], step["preds"],
                                        pos_label=0, zero_division=0)
            rec_step = recall_score(step["labels"], step["preds"],
                                    pos_label=0, zero_division=0)
        print(f"{step['t']:>10d} {n:>8d} {n_illicit:>8d} {n_licit:>8d} "
              f"{f1_step:>8.4f} {prec_step:>8.4f} {rec_step:>8.4f}")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Test F1 (illicit):  {test_m['f1']:.4f}")
    print(f"Test AUC-ROC:       {test_m['auc_roc']:.4f}")
    print(f"Test AUC-PR:        {test_m['auc_pr']:.4f}")


if __name__ == "__main__":
    main()