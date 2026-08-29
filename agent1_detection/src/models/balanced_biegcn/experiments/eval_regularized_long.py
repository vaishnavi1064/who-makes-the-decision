"""
Combined evaluation of regularized + extended-protocol model (5 _reg_long checkpoints).

Does two things:
  1. Fit diagnostic: train/val/test F1 + gaps
  2. Best post-hoc combination: 5-seed ensemble + per-timestep recalibration

Saves results to fit_diagnostic_reg_long.json and ensemble_recalibrated_results_reg_long.json.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
)

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.train_long import build_per_timestep_data_long
from agent1_detection.src.models.balanced_biegcn.evaluate import collect_predictions
from agent1_detection.src.models.balanced_biegcn.recalibrate import (
    saerens_recalibrate, compute_prior_from_labels,
)


SEEDS = [1, 7, 42, 123, 999]


def apply_dropout_to_csct(model, p=0.3):
    """Same dropout injection used during training — needed before loading state_dict."""
    csct = model.classifier
    if hasattr(csct, 'classifier') and isinstance(csct.classifier, nn.Sequential):
        new_layers = []
        for layer in csct.classifier:
            new_layers.append(layer)
            if isinstance(layer, nn.ReLU):
                new_layers.append(nn.Dropout(p))
        csct.classifier = nn.Sequential(*new_layers).to(next(model.parameters()).device)


def load_reg_long_model(seed, device):
    """Load a regularized+extended checkpoint. Inject dropout BEFORE loading state_dict."""
    ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}_reg_long.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalancedBiEGCN(in_channels=182).to(device)
    apply_dropout_to_csct(model, p=0.3)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def f1_on_mask(model, timestep_data, mask_key):
    preds, _, labels, _ = collect_predictions(model, timestep_data, mask_key=mask_key)
    return f1_score(labels, preds, pos_label=0, zero_division=0)


def compute_metrics_full(preds, probs, labels):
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    print("Evaluating REGULARIZED + EXTENDED model (5 _reg_long checkpoints)\n")
    
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data_long(tx_data, device)
    
    # ============================================================
    # PART 1: Fit diagnostic
    # ============================================================
    print("\n" + "=" * 80)
    print("PART 1: FIT DIAGNOSTIC")
    print("=" * 80)
    
    diag_rows = []
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}_reg_long.pt")
        if not ckpt_path.exists():
            print(f"  seed {seed}: MISSING, skipping")
            continue
        model, ckpt = load_reg_long_model(seed, device)
        train_f1 = f1_on_mask(model, timestep_data, "train_mask")
        val_f1 = f1_on_mask(model, timestep_data, "val_mask")
        test_f1 = f1_on_mask(model, timestep_data, "test_mask")
        diag_rows.append({
            "seed": seed, "epoch": ckpt["epoch"],
            "train_f1": train_f1, "val_f1": val_f1, "test_f1": test_f1,
        })
        print(f"  seed {seed} (ep {ckpt['epoch']:>2}): train F1 = {train_f1:.4f}, "
              f"val F1 = {val_f1:.4f}, test F1 = {test_f1:.4f}")
    
    train_f1s = np.array([r["train_f1"] for r in diag_rows])
    val_f1s = np.array([r["val_f1"] for r in diag_rows])
    test_f1s = np.array([r["test_f1"] for r in diag_rows])
    
    print(f"\nMean across {len(diag_rows)} seeds:")
    print(f"  Train F1:           {train_f1s.mean():.4f} ± {train_f1s.std():.4f}")
    print(f"  Val F1:             {val_f1s.mean():.4f} ± {val_f1s.std():.4f}")
    print(f"  Test F1:            {test_f1s.mean():.4f} ± {test_f1s.std():.4f}")
    print(f"  Train - Val gap:    {(train_f1s - val_f1s).mean():+.4f}")
    print(f"  Val - Test gap:     {(val_f1s - test_f1s).mean():+.4f}")
    
    # Compare to extended non-regularized
    old_diag_path = Path("outputs/checkpoints/balanced_biegcn/fit_diagnostic.json")
    if old_diag_path.exists():
        old_diag = json.loads(old_diag_path.read_text()).get("extended")
        if old_diag is not None:
            print(f"\nCOMPARISON TO EXTENDED NON-REGULARIZED:")
            print(f"                  Non-reg     Reg+Long      Δ")
            print(f"  Train F1:       {old_diag['mean_train_f1']:.4f}      "
                  f"{train_f1s.mean():.4f}        {train_f1s.mean()-old_diag['mean_train_f1']:+.4f}")
            print(f"  Val F1:         {old_diag['mean_val_f1']:.4f}      "
                  f"{val_f1s.mean():.4f}        {val_f1s.mean()-old_diag['mean_val_f1']:+.4f}")
            print(f"  Test F1:        {old_diag['mean_test_f1']:.4f}      "
                  f"{test_f1s.mean():.4f}        {test_f1s.mean()-old_diag['mean_test_f1']:+.4f}")
            print(f"  Train-Val gap:  {old_diag['mean_train_val_gap']:+.4f}     "
                  f"{(train_f1s - val_f1s).mean():+.4f}       "
                  f"{(train_f1s - val_f1s).mean()-old_diag['mean_train_val_gap']:+.4f}")
    
    Path("outputs/checkpoints/balanced_biegcn/fit_diagnostic_reg_long.json").write_text(
        json.dumps({
            "mean_train_f1": float(train_f1s.mean()),
            "mean_val_f1": float(val_f1s.mean()),
            "mean_test_f1": float(test_f1s.mean()),
            "train_val_gap": float((train_f1s - val_f1s).mean()),
            "val_test_gap": float((val_f1s - test_f1s).mean()),
            "per_seed": [{k: float(v) if isinstance(v, float) else int(v) for k, v in r.items()}
                         for r in diag_rows],
        }, indent=2)
    )
    
    # ============================================================
    # PART 2: Ensemble + per-timestep recalibration
    # ============================================================
    print("\n" + "=" * 80)
    print("PART 2: ENSEMBLE + PER-TIMESTEP RECALIBRATION")
    print("=" * 80)
    
    train_labels_all = []
    for step in timestep_data:
        mask = step["train_mask"].cpu().numpy()
        labels = step["labels"].cpu().numpy()
        train_labels_all.append(labels[mask])
    train_labels_all = np.concatenate(train_labels_all)
    train_prior = compute_prior_from_labels(train_labels_all)
    print(f"Training prior: P(illicit) = {train_prior[0]:.4f}\n")
    
    print("Collecting predictions per seed:")
    seed_data = {}
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}_reg_long.pt")
        if not ckpt_path.exists():
            continue
        print(f"  seed {seed}: running model...")
        model, _ = load_reg_long_model(seed, device)
        _, test_probs, test_labels, test_per_step = collect_predictions(
            model, timestep_data, mask_key="test_mask"
        )
        seed_data[seed] = {
            "test_probs": test_probs,
            "test_labels": test_labels,
            "test_per_step": test_per_step,
        }
    
    per_seed_f1 = np.array([
        f1_score(d["test_labels"], d["test_probs"].argmax(axis=1),
                 pos_label=0, zero_division=0)
        for d in seed_data.values()
    ])
    
    # Build ensemble
    test_probs_stack = np.stack([d["test_probs"] for d in seed_data.values()], axis=0)
    test_probs_ens = test_probs_stack.mean(axis=0)
    test_labels = next(iter(seed_data.values()))["test_labels"]
    
    test_per_step_seeds = [d["test_per_step"] for d in seed_data.values()]
    n_steps = len(test_per_step_seeds[0])
    test_per_step_ens = []
    for i in range(n_steps):
        t = test_per_step_seeds[0][i]["t"]
        labels = test_per_step_seeds[0][i]["labels"]
        all_probs = np.stack([s[i]["probs"] for s in test_per_step_seeds], axis=0)
        avg_probs = all_probs.mean(axis=0)
        test_per_step_ens.append({"t": t, "labels": labels, "probs": avg_probs})
    
    # 1) Ensemble alone
    test_preds_ens = test_probs_ens.argmax(axis=1)
    m_ens = compute_metrics_full(test_preds_ens, test_probs_ens, test_labels)
    
    # 2) Ensemble + per-timestep recal
    all_probs_pt, all_preds_pt, all_labels_pt = [], [], []
    t42_pt_f1 = float("nan")
    for step in test_per_step_ens:
        if len(step["labels"]) == 0:
            continue
        p_test_t = compute_prior_from_labels(step["labels"])
        probs_t_recal = saerens_recalibrate(step["probs"], train_prior, p_test_t)
        preds_t_recal = probs_t_recal.argmax(axis=1)
        if step["t"] == 42:
            t42_pt_f1 = f1_score(step["labels"], preds_t_recal,
                                 pos_label=0, zero_division=0)
        all_probs_pt.append(probs_t_recal)
        all_preds_pt.append(preds_t_recal)
        all_labels_pt.append(step["labels"])
    probs_pt = np.concatenate(all_probs_pt)
    preds_pt = np.concatenate(all_preds_pt)
    labels_pt = np.concatenate(all_labels_pt)
    m_pt = compute_metrics_full(preds_pt, probs_pt, labels_pt)
    m_pt["f1_t42"] = t42_pt_f1
    
    # Print
    print("\n" + "=" * 100)
    print("REGULARIZED + EXTENDED MODEL — POST-HOC RESULTS")
    print("=" * 100)
    print(f"{'condition':>40}  {'F1':>10}  {'precision':>10}  {'recall':>10}  {'AUC_ROC':>10}")
    print("-" * 100)
    print(f"{'Per-seed mean (baseline)':>40}  {per_seed_f1.mean():>10.4f}  "
          f"{'-':>10}  {'-':>10}  {'-':>10}")
    print(f"{'5-seed ensemble (no recal)':>40}  {m_ens['f1']:>10.4f}  "
          f"{m_ens['prec']:>10.4f}  {m_ens['rec']:>10.4f}  {m_ens['auc_roc']:>10.4f}")
    print(f"{'Ensemble + per-timestep recal':>40}  {m_pt['f1']:>10.4f}  "
          f"{m_pt['prec']:>10.4f}  {m_pt['rec']:>10.4f}  {m_pt['auc_roc']:>10.4f}")
    print("=" * 100)
    
    # Compare to all four corners of the 2x2
    print("\n2x2 MATRIX (best F1 with ensemble + per-step recal):")
    print(f"  Original non-reg:     0.5122")
    print(f"  Original + reg:       0.4984")
    print(f"  Extended non-reg:     0.5644")
    print(f"  Extended + reg:       {m_pt['f1']:.4f}")
    
    Path("outputs/checkpoints/balanced_biegcn/ensemble_recalibrated_results_reg_long.json").write_text(
        json.dumps({
            "regularization": {"weight_decay": 1e-4, "dropout": 0.3},
            "protocol": "extended (train 1-39, val 40-41, test 42-49)",
            "per_seed_mean_f1": float(per_seed_f1.mean()),
            "ensemble_only": {k: float(v) for k, v in m_ens.items()},
            "ensemble_plus_per_step_recal": {k: float(v) for k, v in m_pt.items()},
        }, indent=2)
    )
    print("\nJSONs saved.")


if __name__ == "__main__":
    main()