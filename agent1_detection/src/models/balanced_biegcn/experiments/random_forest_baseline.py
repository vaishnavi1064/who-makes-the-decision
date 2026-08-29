"""
Random Forest baseline on Elliptic++ transaction features.

Tests Maganti (2026)'s central claim that Random Forest on raw node features
beats GNN architectures. RF uses only the 182-dim per-node features — no
graph structure, no temporal evolution, no neighbor aggregation.

If RF performs comparably to or beats Balanced-BiEGCN on the same test set,
that's evidence that the graph structure is not adding value on this dataset
(Maganti's "graph structure as liability" hypothesis).

Runs on both protocols (original 1-34 train and extended 1-39 train) for
direct comparison with our existing GNN results.
"""
import json
import time
from pathlib import Path

import torch
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
)


SEEDS = [1, 7, 42, 123, 999]


# =========================================================================
# Build train/val/test masks for each protocol
# =========================================================================

ORIGINAL_TRAIN = set(range(1, 35))    # 1..34
ORIGINAL_VAL   = set(range(35, 42))   # 35..41
EXTENDED_TRAIN = set(range(1, 40))    # 1..39
EXTENDED_VAL   = set(range(40, 42))   # 40, 41
TEST_TIMESTEPS = set(range(42, 50))   # 42..49


def get_masks_for_protocol(time_step, labels, protocol):
    """Return train/val/test boolean masks for the given protocol."""
    if protocol == "original":
        train_steps, val_steps = ORIGINAL_TRAIN, ORIGINAL_VAL
    elif protocol == "extended":
        train_steps, val_steps = EXTENDED_TRAIN, EXTENDED_VAL
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    
    # Only labeled nodes (label != -1)
    labeled = labels != -1
    
    train_mask = np.zeros(len(labels), dtype=bool)
    val_mask = np.zeros(len(labels), dtype=bool)
    test_mask = np.zeros(len(labels), dtype=bool)
    
    for t in np.unique(time_step):
        t = int(t)
        idx_t = (time_step == t)
        idx_t_labeled = idx_t & labeled
        if t in train_steps:
            train_mask |= idx_t_labeled
        elif t in val_steps:
            val_mask |= idx_t_labeled
        elif t in TEST_TIMESTEPS:
            test_mask |= idx_t_labeled
    
    return train_mask, val_mask, test_mask


# =========================================================================
# Metrics
# =========================================================================

def compute_metrics(y_true, y_pred, y_probs):
    """All metrics with illicit (label=0) as the positive class."""
    f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    
    # Probability of illicit (class 0)
    binary_target = (y_true == 0).astype(int)
    illicit_probs = y_probs[:, list(np.unique(y_true)).index(0)] \
        if 0 in np.unique(y_true) else y_probs[:, 0]
    # Safer: rebuild from RF's class order
    try:
        auc_roc = roc_auc_score(binary_target, illicit_probs)
    except ValueError:
        auc_roc = float("nan")
    try:
        auc_pr = average_precision_score(binary_target, illicit_probs)
    except ValueError:
        auc_pr = float("nan")
    return {
        "f1": float(f1), "prec": float(prec), "rec": float(rec),
        "auc_roc": float(auc_roc), "auc_pr": float(auc_pr),
    }


def per_timestep_breakdown(time_step, y_true, y_pred, test_mask):
    """F1 per test timestep."""
    results = []
    for t in sorted(set(time_step[test_mask].tolist())):
        mask = test_mask & (time_step == t)
        if not mask.any():
            continue
        y_t = y_true[mask]
        p_t = y_pred[mask]
        n = int(len(y_t))
        n_ill = int((y_t == 0).sum())
        if n_ill == 0:
            f1_t = prec_t = rec_t = float("nan")
        else:
            f1_t = f1_score(y_t, p_t, pos_label=0, zero_division=0)
            prec_t = precision_score(y_t, p_t, pos_label=0, zero_division=0)
            rec_t = recall_score(y_t, p_t, pos_label=0, zero_division=0)
        results.append({
            "t": int(t), "n": n, "n_illicit": n_ill,
            "f1": float(f1_t) if not np.isnan(f1_t) else None,
            "prec": float(prec_t) if not np.isnan(prec_t) else None,
            "rec": float(rec_t) if not np.isnan(rec_t) else None,
        })
    return results


# =========================================================================
# Train one RF, return metrics
# =========================================================================

def get_illicit_probs(rf, X):
    """Return P(illicit) from the RF, handling class ordering correctly."""
    probs = rf.predict_proba(X)
    # rf.classes_ tells us the column ordering
    illicit_col = list(rf.classes_).index(0)
    return probs, illicit_col


def evaluate_one_seed(seed, X, y, time_step, protocol, n_estimators=200):
    """Train RF with one random_state, return metrics + per-step breakdown."""
    train_mask, val_mask, test_mask = get_masks_for_protocol(time_step, y, protocol)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    
    # Class weights — Random Forest learns class weights automatically with
    # 'balanced', which matches the spirit of the GNN's [4.32, 0.57] weights.
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    
    rf.fit(X_train, y_train)
    
    # Test predictions
    probs_test_full = rf.predict_proba(X_test)
    illicit_col = list(rf.classes_).index(0)
    
    # Argmax over classes for hard predictions
    preds_test = rf.classes_[probs_test_full.argmax(axis=1)]
    
    # Build a normalized 2-col probability matrix where column 0 is illicit
    probs_2col = np.zeros((probs_test_full.shape[0], 2))
    probs_2col[:, 0] = probs_test_full[:, illicit_col]
    probs_2col[:, 1] = 1 - probs_test_full[:, illicit_col]
    
    metrics = compute_metrics(y_test, preds_test, probs_2col)
    
    # Per-timestep breakdown — need full-length arrays
    full_preds = np.full(len(y), -2, dtype=int)
    full_preds[test_mask] = preds_test
    per_step = per_timestep_breakdown(time_step, y, full_preds, test_mask)
    
    # F1 at t=42 specifically
    f1_t42 = float("nan")
    for s in per_step:
        if s["t"] == 42 and s["f1"] is not None:
            f1_t42 = s["f1"]
            break
    metrics["f1_t42"] = f1_t42
    
    return metrics, per_step


# =========================================================================
# Main
# =========================================================================

def run_protocol(X, y, time_step, protocol):
    """Run 5 seeds for a given protocol, aggregate, print, return."""
    print("\n" + "=" * 90)
    print(f"PROTOCOL: {protocol}")
    print("=" * 90)
    
    train_mask, val_mask, test_mask = get_masks_for_protocol(time_step, y, protocol)
    print(f"  Train labeled nodes:  {train_mask.sum():,}")
    print(f"  Val labeled nodes:    {val_mask.sum():,}")
    print(f"  Test labeled nodes:   {test_mask.sum():,}")
    print(f"  Test fraud rate:      {(y[test_mask] == 0).mean():.4f}")
    print()
    
    all_metrics = {}
    all_per_step = {}
    
    for seed in SEEDS:
        t0 = time.time()
        m, per_step = evaluate_one_seed(seed, X, y, time_step, protocol)
        elapsed = time.time() - t0
        all_metrics[seed] = m
        all_per_step[seed] = per_step
        print(f"  seed {seed}:  F1={m['f1']:.4f}  Prec={m['prec']:.4f}  "
              f"Rec={m['rec']:.4f}  AUC={m['auc_roc']:.4f}  "
              f"F1_t42={m['f1_t42']:.4f}  ({elapsed:.0f}s)")
    
    # Aggregate
    f1s = np.array([m["f1"] for m in all_metrics.values()])
    precs = np.array([m["prec"] for m in all_metrics.values()])
    recs = np.array([m["rec"] for m in all_metrics.values()])
    rocs = np.array([m["auc_roc"] for m in all_metrics.values()])
    prs = np.array([m["auc_pr"] for m in all_metrics.values()])
    t42s = np.array([m["f1_t42"] for m in all_metrics.values()])
    
    print()
    print(f"  Mean F1:        {f1s.mean():.4f} ± {f1s.std():.4f}")
    print(f"  Mean Precision: {precs.mean():.4f} ± {precs.std():.4f}")
    print(f"  Mean Recall:    {recs.mean():.4f} ± {recs.std():.4f}")
    print(f"  Mean AUC-ROC:   {rocs.mean():.4f} ± {rocs.std():.4f}")
    print(f"  Mean AUC-PR:    {prs.mean():.4f} ± {prs.std():.4f}")
    print(f"  Mean F1 (t=42): {t42s.mean():.4f} ± {t42s.std():.4f}")
    
    # Print per-timestep breakdown averaged across seeds
    print(f"\n  Per-timestep F1 (mean across {len(SEEDS)} seeds):")
    timesteps_seen = sorted(set(s["t"] for ps in all_per_step.values() for s in ps))
    print(f"  {'timestep':>10}  {'n_test':>8}  {'illicit':>8}  {'F1':>8}  "
          f"{'prec':>8}  {'rec':>8}")
    print(f"  {'-' * 60}")
    for t in timesteps_seen:
        f1_vals, prec_vals, rec_vals, n_test, n_ill = [], [], [], 0, 0
        for ps in all_per_step.values():
            for s in ps:
                if s["t"] == t:
                    n_test = s["n"]
                    n_ill = s["n_illicit"]
                    if s["f1"] is not None:
                        f1_vals.append(s["f1"])
                        prec_vals.append(s["prec"])
                        rec_vals.append(s["rec"])
        f1_mean = np.mean(f1_vals) if f1_vals else float("nan")
        prec_mean = np.mean(prec_vals) if prec_vals else float("nan")
        rec_mean = np.mean(rec_vals) if rec_vals else float("nan")
        print(f"  {t:>10}  {n_test:>8}  {n_ill:>8}  "
              f"{f1_mean:>8.4f}  {prec_mean:>8.4f}  {rec_mean:>8.4f}")
    
    return {
        "per_seed": {str(s): m for s, m in all_metrics.items()},
        "mean_f1": float(f1s.mean()), "std_f1": float(f1s.std()),
        "mean_prec": float(precs.mean()), "std_prec": float(precs.std()),
        "mean_rec": float(recs.mean()), "std_rec": float(recs.std()),
        "mean_auc_roc": float(rocs.mean()), "std_auc_roc": float(rocs.std()),
        "mean_auc_pr": float(prs.mean()), "std_auc_pr": float(prs.std()),
        "mean_f1_t42": float(t42s.mean()), "std_f1_t42": float(t42s.std()),
        "per_timestep_per_seed": {
            str(s): ps for s, ps in all_per_step.items()
        },
    }


def main():
    print("Random Forest baseline on Elliptic++ transaction features")
    print("Features: 182-dim per-node only (no graph structure used)\n")
    
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    
    X = tx_data.x.cpu().numpy()         # [N, 182]
    y = tx_data.y.cpu().numpy()         # [N]
    time_step = tx_data.time_step.cpu().numpy()  # [N]
    
    print(f"  X shape:        {X.shape}")
    print(f"  Labels: 0 (illicit) = {(y == 0).sum():,}, "
          f"1 (licit) = {(y == 1).sum():,}, "
          f"-1 (unknown) = {(y == -1).sum():,}")
    print(f"  Timesteps:      {int(time_step.min())}..{int(time_step.max())}")
    
    # Run both protocols
    results = {}
    results["original"] = run_protocol(X, y, time_step, "original")
    results["extended"] = run_protocol(X, y, time_step, "extended")
    
    # ========================================================================
    # Comparison summary
    # ========================================================================
    print("\n" + "=" * 90)
    print("RANDOM FOREST vs BALANCED-BIEGCN COMPARISON")
    print("=" * 90)
    
    biegcn_results = {
        "original_vanilla": 0.4263,
        "original_best": 0.5122,
        "extended_vanilla": 0.4364,
        "extended_best": 0.5644,
    }
    
    rf_orig = results["original"]["mean_f1"]
    rf_ext = results["extended"]["mean_f1"]
    
    print()
    print(f"  {'Protocol':>30}  {'BiEGCN vanilla':>16}  {'BiEGCN best':>14}  "
          f"{'Random Forest':>16}")
    print(f"  {'-' * 90}")
    print(f"  {'Original (1-34 train)':>30}  "
          f"{biegcn_results['original_vanilla']:>16.4f}  "
          f"{biegcn_results['original_best']:>14.4f}  "
          f"{rf_orig:>16.4f}")
    print(f"  {'Extended (1-39 train)':>30}  "
          f"{biegcn_results['extended_vanilla']:>16.4f}  "
          f"{biegcn_results['extended_best']:>14.4f}  "
          f"{rf_ext:>16.4f}")
    
    print()
    print(f"  RF (original) vs BiEGCN best (original): {rf_orig - biegcn_results['original_best']:+.4f}")
    print(f"  RF (extended) vs BiEGCN best (extended): {rf_ext - biegcn_results['extended_best']:+.4f}")
    
    # Interpretation
    print()
    print("INTERPRETATION:")
    if rf_orig > biegcn_results["original_best"] and rf_ext > biegcn_results["extended_best"]:
        print("  ⚠ Random Forest BEATS Balanced-BiEGCN on both protocols.")
        print("  ⚠ Confirms Maganti's claim: graph structure not adding value on this dataset.")
    elif rf_orig < biegcn_results["original_vanilla"] - 0.05 and \
         rf_ext < biegcn_results["extended_vanilla"] - 0.05:
        print("  ✓ Balanced-BiEGCN clearly beats Random Forest on both protocols.")
        print("  ✓ Graph structure IS adding value on this dataset (contradicts Maganti on this specific data).")
    else:
        print("  Mixed result — RF and BiEGCN are competitive. Worth careful interpretation.")
    
    # Save JSON
    out_path = Path("outputs/checkpoints/balanced_biegcn/random_forest_baseline_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()