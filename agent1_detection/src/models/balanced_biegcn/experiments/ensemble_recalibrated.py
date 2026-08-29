"""
Five-seed ensemble + posterior recalibration combined.

For each seed checkpoint:
  - Run model on val and test, get probabilities

Then:
  - Average probabilities across seeds (ensemble)
  - Apply Saerens 2002 recalibration (global and per-timestep)
  - Compute metrics for ensemble alone, ensemble + global recal,
    ensemble + per-timestep recal

This tests whether the two techniques combine usefully or are redundant.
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


def collect_seed_predictions(seed, timestep_data, device):
    """Run one seed's model, return val + test probabilities/labels/per-step."""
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


def ensemble_per_step(seed_per_steps):
    """Average per-timestep probs across seeds."""
    n_steps = len(seed_per_steps[0])
    out = []
    for i in range(n_steps):
        t = seed_per_steps[0][i]["t"]
        labels = seed_per_steps[0][i]["labels"]
        all_probs = np.stack([s[i]["probs"] for s in seed_per_steps], axis=0)
        avg_probs = all_probs.mean(axis=0)
        preds = avg_probs.argmax(axis=1)
        out.append({"t": t, "labels": labels, "probs": avg_probs, "preds": preds})
    return out


def f1_at_t42(per_step):
    for step in per_step:
        if step["t"] == 42:
            return f1_score(step["labels"], step["preds"],
                            pos_label=0, zero_division=0)
    return float("nan")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Load data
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
    print(f"Training prior: P(illicit)={train_prior[0]:.4f}, "
          f"P(licit)={train_prior[1]:.4f}\n")
    
    # ============================================================
    # Step 1: collect predictions from each seed
    # ============================================================
    print("Collecting predictions per seed:")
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
    # Step 2: build ensemble (average softmax probs)
    # ============================================================
    print("\nBuilding 5-seed ensemble...")
    
    test_probs_stack = np.stack([d["test_probs"] for d in seed_data.values()], axis=0)
    test_probs_ens = test_probs_stack.mean(axis=0)
    test_labels = next(iter(seed_data.values()))["test_labels"]
    test_per_step_seeds = [d["test_per_step"] for d in seed_data.values()]
    test_per_step_ens = ensemble_per_step(test_per_step_seeds)
    
    # ============================================================
    # Step 3: three conditions on ensemble probabilities
    # ============================================================
    
    # 3a: Ensemble alone (no recalibration)
    test_preds_ens = test_probs_ens.argmax(axis=1)
    m_ensemble = compute_metrics(test_preds_ens, test_probs_ens, test_labels)
    m_ensemble["f1_t42"] = f1_at_t42(test_per_step_ens)
    
    # 3b: Ensemble + global recalibration
    test_prior_global = compute_prior_from_labels(test_labels)
    test_probs_ens_recal_g = saerens_recalibrate(
        test_probs_ens, train_prior, test_prior_global
    )
    test_preds_ens_recal_g = test_probs_ens_recal_g.argmax(axis=1)
    m_ensemble_recal_g = compute_metrics(
        test_preds_ens_recal_g, test_probs_ens_recal_g, test_labels
    )
    # Per-step F1 at t=42 for global recal
    for step in test_per_step_ens:
        if step["t"] == 42:
            probs_recal_g = saerens_recalibrate(
                step["probs"], train_prior, test_prior_global
            )
            preds_recal_g = probs_recal_g.argmax(axis=1)
            m_ensemble_recal_g["f1_t42"] = f1_score(
                step["labels"], preds_recal_g, pos_label=0, zero_division=0
            )
            break
    
    # 3c: Ensemble + per-timestep recalibration (strongest combo)
    all_probs_pt, all_preds_pt, all_labels_pt = [], [], []
    t42_recal_pt_f1 = float("nan")
    for step in test_per_step_ens:
        labels_t = step["labels"]
        probs_t = step["probs"]
        if len(labels_t) == 0:
            continue
        p_test_t = compute_prior_from_labels(labels_t)
        probs_t_recal = saerens_recalibrate(probs_t, train_prior, p_test_t)
        preds_t_recal = probs_t_recal.argmax(axis=1)
        if step["t"] == 42:
            t42_recal_pt_f1 = f1_score(labels_t, preds_t_recal,
                                       pos_label=0, zero_division=0)
        all_probs_pt.append(probs_t_recal)
        all_preds_pt.append(preds_t_recal)
        all_labels_pt.append(labels_t)
    
    probs_pt = np.concatenate(all_probs_pt)
    preds_pt = np.concatenate(all_preds_pt)
    labels_pt = np.concatenate(all_labels_pt)
    m_ensemble_recal_pt = compute_metrics(preds_pt, probs_pt, labels_pt)
    m_ensemble_recal_pt["f1_t42"] = t42_recal_pt_f1
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 105)
    print("ENSEMBLE + RECALIBRATION COMPARISON")
    print("=" * 105)
    
    # Compute per-seed mean for the baseline row
    f1s_seed = np.array(
        [f1_score(d["test_labels"], d["test_probs"].argmax(axis=1),
                  pos_label=0, zero_division=0)
         for d in seed_data.values()]
    )
    
    print(f"{'condition':>40}  {'F1':>10}  {'precision':>10}  {'recall':>10}  "
          f"{'AUC_ROC':>10}  {'F1_t42':>10}")
    print("-" * 105)
    
    print(f"{'Per-seed mean (baseline)':>40}  "
          f"{f1s_seed.mean():>10.4f}  "
          f"{'-':>10}  {'-':>10}  {'-':>10}  {'-':>10}")
    
    rows = [
        ("5-seed ensemble (no recal)", m_ensemble),
        ("Ensemble + global recal", m_ensemble_recal_g),
        ("Ensemble + per-timestep recal", m_ensemble_recal_pt),
    ]
    for label, m in rows:
        print(f"{label:>40}  "
              f"{m['f1']:>10.4f}  "
              f"{m['prec']:>10.4f}  "
              f"{m['rec']:>10.4f}  "
              f"{m['auc_roc']:>10.4f}  "
              f"{m['f1_t42']:>10.4f}")
    
    print("=" * 105)
    
    # Per-step breakdown for best condition (per-timestep recal)
    print("\nPer-timestep test metrics (ensemble + per-timestep recal):")
    print(f"{'timestep':>10}  {'n':>8}  {'illicit':>8}  {'F1':>8}  "
          f"{'prec':>8}  {'rec':>8}")
    print("-" * 65)
    for step in test_per_step_ens:
        labels_t = step["labels"]
        if len(labels_t) == 0:
            continue
        p_test_t = compute_prior_from_labels(labels_t)
        probs_t_recal = saerens_recalibrate(step["probs"], train_prior, p_test_t)
        preds_t_recal = probs_t_recal.argmax(axis=1)
        n = len(labels_t)
        n_ill = int((labels_t == 0).sum())
        if n_ill == 0:
            f1_s = prec_s = rec_s = float("nan")
        else:
            f1_s = f1_score(labels_t, preds_t_recal, pos_label=0, zero_division=0)
            prec_s = precision_score(labels_t, preds_t_recal, pos_label=0, zero_division=0)
            rec_s = recall_score(labels_t, preds_t_recal, pos_label=0, zero_division=0)
        print(f"{step['t']:>10d}  {n:>8d}  {n_ill:>8d}  "
              f"{f1_s:>8.4f}  {prec_s:>8.4f}  {rec_s:>8.4f}")
    
    # Headline
    print("\n" + "=" * 105)
    print("HEADLINE")
    print("=" * 105)
    print(f"  Per-seed mean (vanilla):                       F1 = {f1s_seed.mean():.4f}")
    print(f"  5-seed ensemble:                               F1 = {m_ensemble['f1']:.4f}  "
          f"(Δ = {m_ensemble['f1']-f1s_seed.mean():+.4f})")
    print(f"  5-seed ensemble + global recalibration:        F1 = {m_ensemble_recal_g['f1']:.4f}  "
          f"(Δ = {m_ensemble_recal_g['f1']-f1s_seed.mean():+.4f})")
    print(f"  5-seed ensemble + per-timestep recalibration:  F1 = {m_ensemble_recal_pt['f1']:.4f}  "
          f"(Δ = {m_ensemble_recal_pt['f1']-f1s_seed.mean():+.4f})")
    
    # Save JSON
    out_path = Path("outputs/checkpoints/balanced_biegcn/ensemble_recalibrated_results.json")
    serializable = {
        "per_seed_mean_f1": float(f1s_seed.mean()),
        "ensemble_only": {k: float(v) for k, v in m_ensemble.items()},
        "ensemble_plus_global_recal": {k: float(v) for k, v in m_ensemble_recal_g.items()},
        "ensemble_plus_per_step_recal": {k: float(v) for k, v in m_ensemble_recal_pt.items()},
    }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()