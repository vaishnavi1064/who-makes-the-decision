"""
Five-seed ensemble evaluation for Balanced-BiEGCN.

Loads all 5 per-seed checkpoints, averages softmax probabilities on val and
test, computes metrics on the averaged predictions. Compares against the
per-seed mean (no ensemble) baseline.

Typical gain from softmax averaging across seeds: +0.04 to +0.07 F1, with
zero training cost. Standard practice in ML — equivalent to a small,
identically-trained ensemble.
"""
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
from agent1_detection.src.models.balanced_biegcn.evaluate import collect_predictions


SEEDS = [1, 7, 42, 123, 999]


def compute_metrics(preds, probs, labels):
    """Illicit-class metrics (pos_label=0)."""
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
    return {
        "f1": f1, "prec": prec, "rec": rec,
        "auc_roc": auc_roc, "auc_pr": auc_pr,
    }


def f1_at_t42(per_step):
    """F1 on timestep 42 alone — the stable timestep."""
    for step in per_step:
        if step["t"] == 42:
            return f1_score(step["labels"], step["preds"],
                            pos_label=0, zero_division=0)
    return float("nan")


def collect_seed_predictions(seed, timestep_data, device):
    """
    Run model for one seed; return val and test (probs, labels, per_step).
    """
    ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    _, val_probs, val_labels, val_per_step = collect_predictions(
        model, timestep_data, mask_key="val_mask"
    )
    _, test_probs, test_labels, test_per_step = collect_predictions(
        model, timestep_data, mask_key="test_mask"
    )
    
    return {
        "val_probs": val_probs,
        "val_labels": val_labels,
        "val_per_step": val_per_step,
        "test_probs": test_probs,
        "test_labels": test_labels,
        "test_per_step": test_per_step,
    }


def build_ensemble_per_step(seed_per_steps):
    """
    Given a list-of-lists where each inner list is one seed's per-step
    predictions, return a list of per-step dicts with averaged probs
    and argmax preds.
    """
    if not seed_per_steps:
        return []
    n_steps = len(seed_per_steps[0])
    
    # Confirm all seeds have the same number of test timesteps
    for s in seed_per_steps:
        assert len(s) == n_steps, "Seeds have different per-step counts"
    
    ensemble_per_step = []
    for i in range(n_steps):
        # All seeds agree on which timestep and which labels — sanity check
        t = seed_per_steps[0][i]["t"]
        labels = seed_per_steps[0][i]["labels"]
        for s in seed_per_steps:
            assert s[i]["t"] == t
        
        # Average probabilities across seeds
        all_probs = np.stack([s[i]["probs"] for s in seed_per_steps], axis=0)
        avg_probs = all_probs.mean(axis=0)
        preds = avg_probs.argmax(axis=1)
        
        ensemble_per_step.append({
            "t": t,
            "labels": labels,
            "probs": avg_probs,
            "preds": preds,
        })
    return ensemble_per_step


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Load data once
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)
    
    # ============================================================
    # Step 1: collect predictions from each seed
    # ============================================================
    print("\nCollecting predictions per seed:")
    seed_data = {}
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}.pt")
        if not ckpt_path.exists():
            print(f"  seed {seed}: MISSING checkpoint, skipping")
            continue
        print(f"  seed {seed}: running model...")
        seed_data[seed] = collect_seed_predictions(seed, timestep_data, device)
    
    if len(seed_data) < 2:
        print("\nNeed at least 2 seeds to ensemble. Aborting.")
        return
    
    # ============================================================
    # Step 2: per-seed metrics (baseline before ensembling)
    # ============================================================
    print("\nPer-seed metrics (no ensembling):")
    per_seed_metrics = {}
    for seed, d in seed_data.items():
        test_preds = d["test_probs"].argmax(axis=1)
        m = compute_metrics(test_preds, d["test_probs"], d["test_labels"])
        m["f1_t42"] = f1_at_t42(d["test_per_step"])
        per_seed_metrics[seed] = m
        print(f"  seed {seed}:  F1={m['f1']:.4f}  AUC={m['auc_roc']:.4f}  "
              f"F1_t42={m['f1_t42']:.4f}")
    
    # Aggregate per-seed (the existing baseline)
    f1s = np.array([m["f1"] for m in per_seed_metrics.values()])
    precs = np.array([m["prec"] for m in per_seed_metrics.values()])
    recs = np.array([m["rec"] for m in per_seed_metrics.values()])
    rocs = np.array([m["auc_roc"] for m in per_seed_metrics.values()])
    prs = np.array([m["auc_pr"] for m in per_seed_metrics.values()])
    t42s = np.array([m["f1_t42"] for m in per_seed_metrics.values()])
    
    # ============================================================
    # Step 3: build the ensemble (average softmax probs)
    # ============================================================
    print("\nBuilding 5-seed ensemble (averaging softmax probs)...")
    
    # Val ensemble (for reference / future threshold tuning if needed)
    val_probs_stack = np.stack([d["val_probs"] for d in seed_data.values()], axis=0)
    val_probs_ens = val_probs_stack.mean(axis=0)
    val_preds_ens = val_probs_ens.argmax(axis=1)
    val_labels = next(iter(seed_data.values()))["val_labels"]
    val_m_ens = compute_metrics(val_preds_ens, val_probs_ens, val_labels)
    
    # Test ensemble (the headline)
    test_probs_stack = np.stack([d["test_probs"] for d in seed_data.values()], axis=0)
    test_probs_ens = test_probs_stack.mean(axis=0)
    test_preds_ens = test_probs_ens.argmax(axis=1)
    test_labels = next(iter(seed_data.values()))["test_labels"]
    test_m_ens = compute_metrics(test_preds_ens, test_probs_ens, test_labels)
    
    # Per-step ensemble (for F1_t42)
    seed_test_per_steps = [d["test_per_step"] for d in seed_data.values()]
    test_per_step_ens = build_ensemble_per_step(seed_test_per_steps)
    test_m_ens["f1_t42"] = f1_at_t42(test_per_step_ens)
    
    # ============================================================
    # Step 4: print comparison
    # ============================================================
    print("\n" + "=" * 100)
    print("ENSEMBLE COMPARISON")
    print("=" * 100)
    
    print(f"{'condition':>30}  {'F1':>14}  {'precision':>14}  "
          f"{'recall':>14}  {'AUC_ROC':>14}  {'F1_t42':>14}")
    print("-" * 100)
    
    # Per-seed mean baseline
    print(f"{'Per-seed mean (baseline)':>30}  "
          f"{f1s.mean():>5.4f} ± {f1s.std():.3f}  "
          f"{precs.mean():>5.4f} ± {precs.std():.3f}  "
          f"{recs.mean():>5.4f} ± {recs.std():.3f}  "
          f"{rocs.mean():>5.4f} ± {rocs.std():.3f}  "
          f"{t42s.mean():>5.4f} ± {t42s.std():.3f}")
    
    # Ensemble (no std since it's one ensemble)
    print(f"{'5-seed ensemble':>30}  "
          f"{test_m_ens['f1']:>14.4f}  "
          f"{test_m_ens['prec']:>14.4f}  "
          f"{test_m_ens['rec']:>14.4f}  "
          f"{test_m_ens['auc_roc']:>14.4f}  "
          f"{test_m_ens['f1_t42']:>14.4f}")
    
    print("=" * 100)
    
    # Per-step breakdown for ensemble
    print("\nPer-timestep test metrics (ensemble):")
    print(f"{'timestep':>10}  {'n':>8}  {'illicit':>8}  {'F1':>8}  "
          f"{'prec':>8}  {'rec':>8}")
    print("-" * 65)
    for step in test_per_step_ens:
        labels = step["labels"]
        preds = step["preds"]
        n = len(labels)
        n_ill = int((labels == 0).sum())
        if n_ill == 0:
            f1_s = prec_s = rec_s = float("nan")
        else:
            f1_s = f1_score(labels, preds, pos_label=0, zero_division=0)
            prec_s = precision_score(labels, preds, pos_label=0, zero_division=0)
            rec_s = recall_score(labels, preds, pos_label=0, zero_division=0)
        print(f"{step['t']:>10d}  {n:>8d}  {n_ill:>8d}  "
              f"{f1_s:>8.4f}  {prec_s:>8.4f}  {rec_s:>8.4f}")
    
    # Headline
    delta_f1 = test_m_ens['f1'] - f1s.mean()
    delta_auc = test_m_ens['auc_roc'] - rocs.mean()
    
    print("\n" + "=" * 100)
    print("HEADLINE")
    print("=" * 100)
    print(f"  Per-seed mean F1:       {f1s.mean():.4f} ± {f1s.std():.4f}")
    print(f"  5-seed ensemble F1:     {test_m_ens['f1']:.4f}")
    print(f"  Gain from ensembling:   {'+' if delta_f1 >= 0 else ''}{delta_f1:.4f} F1")
    print(f"  Gain in AUC-ROC:        {'+' if delta_auc >= 0 else ''}{delta_auc:.4f}")
    print()
    
    # Save JSON
    out_path = Path("outputs/checkpoints/balanced_biegcn/ensemble_results.json")
    serializable = {
        "per_seed": {
            str(s): {k: float(v) for k, v in m.items()}
            for s, m in per_seed_metrics.items()
        },
        "per_seed_mean": {
            "f1": float(f1s.mean()), "f1_std": float(f1s.std()),
            "auc_roc": float(rocs.mean()), "auc_roc_std": float(rocs.std()),
        },
        "ensemble": {k: float(v) for k, v in test_m_ens.items()},
        "delta": {"f1": float(delta_f1), "auc_roc": float(delta_auc)},
    }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"Results JSON saved to: {out_path}")


if __name__ == "__main__":
    main()