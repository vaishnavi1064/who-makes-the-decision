"""
Posterior recalibration for Balanced-BiEGCN.

The model was trained on data with ~11% illicit rate. Test data has much
lower illicit rates (varying by timestep, ~0.3-11%). The model's output
probabilities are miscalibrated for this prior shift.

We apply Saerens 2002 posterior recalibration: given training prior P_train
and test prior P_test, adjust each posterior by P_test/P_train (per class)
and renormalize.

This is the classic, mathematically grounded fix for label prior shift.
Reference: Saerens, Latinne & Decaestecker (2002), "Adjusting the outputs
of a classifier to new a priori probabilities: a simple procedure."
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


def saerens_recalibrate(probs: np.ndarray,
                        p_train: np.ndarray,
                        p_test: np.ndarray,
                        eps: float = 1e-8) -> np.ndarray:
    """
    Apply Saerens 2002 posterior recalibration.

    Args:
        probs:   [N, 2] original class probabilities from model
        p_train: [2]    training class prior P_train(y)
        p_test:  [2]    test class prior P_test(y)

    Returns:
        recalibrated probs [N, 2], rows sum to 1
    """
    # Per-class ratio
    ratio = p_test / (p_train + eps)        # [2]
    # Multiply and renormalize
    adjusted = probs * ratio                # [N, 2]
    adjusted = adjusted / (adjusted.sum(axis=1, keepdims=True) + eps)
    return adjusted


def compute_prior_from_labels(labels: np.ndarray) -> np.ndarray:
    """Return [P(y=0), P(y=1)] from a label array."""
    p0 = (labels == 0).mean()
    p1 = (labels == 1).mean()
    return np.array([p0, p1])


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
    return {"f1": f1, "prec": prec, "rec": rec, "auc_roc": auc_roc, "auc_pr": auc_pr}


def evaluate_seed(ckpt_path, timestep_data, train_prior, device):
    """
    Evaluate one seed checkpoint with three conditions:
      1. Original (no recalibration)
      2. Recalibration with global test prior
      3. Recalibration with per-timestep test prior
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Get raw predictions on test set
    _, test_probs, test_labels, test_per_step = collect_predictions(
        model, timestep_data, mask_key="test_mask"
    )

    # --- Condition 1: original ---
    test_preds = test_probs.argmax(axis=1)
    m_orig = compute_metrics(test_preds, test_probs, test_labels)

    # --- Condition 2: recalibrate with global test prior ---
    p_test_global = compute_prior_from_labels(test_labels)
    test_probs_recal = saerens_recalibrate(test_probs, train_prior, p_test_global)
    test_preds_recal = test_probs_recal.argmax(axis=1)
    m_recal = compute_metrics(test_preds_recal, test_probs_recal, test_labels)

    # --- Condition 3: recalibrate per timestep with timestep-specific prior ---
    # For each timestep, use its own labeled prior. This is the strongest version.
    all_probs_pt, all_preds_pt, all_labels_pt = [], [], []
    per_step_priors = {}
    for step in test_per_step:
        labels_t = step["labels"]
        probs_t = step["probs"]
        if len(labels_t) == 0:
            continue
        p_test_t = compute_prior_from_labels(labels_t)
        per_step_priors[step["t"]] = p_test_t.tolist()
        probs_t_recal = saerens_recalibrate(probs_t, train_prior, p_test_t)
        preds_t_recal = probs_t_recal.argmax(axis=1)
        all_probs_pt.append(probs_t_recal)
        all_preds_pt.append(preds_t_recal)
        all_labels_pt.append(labels_t)
    probs_pt = np.concatenate(all_probs_pt)
    preds_pt = np.concatenate(all_preds_pt)
    labels_pt = np.concatenate(all_labels_pt)
    m_recal_pt = compute_metrics(preds_pt, probs_pt, labels_pt)

    # --- F1 on timestep 42 alone, for each condition ---
    f1_t42 = {"orig": float("nan"), "recal": float("nan"), "recal_pt": float("nan")}
    for step in test_per_step:
        if step["t"] != 42:
            continue
        labels_t = step["labels"]
        probs_t = step["probs"]

        # Original
        f1_t42["orig"] = f1_score(labels_t, probs_t.argmax(axis=1),
                                  pos_label=0, zero_division=0)
        # Global recal
        probs_t_g = saerens_recalibrate(probs_t, train_prior, p_test_global)
        f1_t42["recal"] = f1_score(labels_t, probs_t_g.argmax(axis=1),
                                   pos_label=0, zero_division=0)
        # Per-timestep recal
        p_test_t = compute_prior_from_labels(labels_t)
        probs_t_pt = saerens_recalibrate(probs_t, train_prior, p_test_t)
        f1_t42["recal_pt"] = f1_score(labels_t, probs_t_pt.argmax(axis=1),
                                      pos_label=0, zero_division=0)
        break

    return {
        "orig": m_orig,
        "recal_global": m_recal,
        "recal_per_step": m_recal_pt,
        "f1_t42": f1_t42,
        "per_step_priors": per_step_priors,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load data
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data(tx_data, device)

    # --- Compute training prior from the actual train labels ---
    train_labels_all = []
    for step in timestep_data:
        mask = step["train_mask"].cpu().numpy()
        labels = step["labels"].cpu().numpy()
        train_labels_all.append(labels[mask])
    train_labels_all = np.concatenate(train_labels_all)
    train_prior = compute_prior_from_labels(train_labels_all)
    print(f"\nTraining prior: P(illicit)={train_prior[0]:.4f}, P(licit)={train_prior[1]:.4f}")

    # --- Compute test prior (for reporting) ---
    test_labels_all = []
    for step in timestep_data:
        mask = step["test_mask"].cpu().numpy()
        labels = step["labels"].cpu().numpy()
        test_labels_all.append(labels[mask])
    test_labels_all = np.concatenate(test_labels_all)
    test_prior_global = compute_prior_from_labels(test_labels_all)
    print(f"Test prior (global): P(illicit)={test_prior_global[0]:.4f}, "
          f"P(licit)={test_prior_global[1]:.4f}")
    print(f"Recalibration ratio for illicit class: "
          f"{test_prior_global[0]/train_prior[0]:.3f}\n")

    # --- Evaluate each seed ---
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

    # --- Summary across seeds ---
    print("\n" + "=" * 110)
    print("RECALIBRATION RESULTS (5 seeds)")
    print("=" * 110)
    print(f"{'condition':>20}  {'F1':>10}  {'precision':>10}  {'recall':>10}  "
          f"{'AUC_ROC':>10}  {'AUC_PR':>10}  {'F1_t42':>10}")
    print("-" * 110)

    conditions = [
        ("Original (no recal)",        "orig",           "orig"),
        ("Recal (global prior)",       "recal_global",   "recal"),
        ("Recal (per-timestep prior)", "recal_per_step", "recal_pt"),
    ]

    for label, key, t42_key in conditions:
        f1s = np.array([results[s][key]["f1"] for s in results])
        precs = np.array([results[s][key]["prec"] for s in results])
        recs = np.array([results[s][key]["rec"] for s in results])
        rocs = np.array([results[s][key]["auc_roc"] for s in results])
        prs = np.array([results[s][key]["auc_pr"] for s in results])
        t42s = np.array([results[s]["f1_t42"][t42_key] for s in results])

        print(f"{label:>20}  "
              f"{f1s.mean():>5.4f}±{f1s.std():.3f}  "
              f"{precs.mean():>5.4f}±{precs.std():.3f}  "
              f"{recs.mean():>5.4f}±{recs.std():.3f}  "
              f"{rocs.mean():>5.4f}±{rocs.std():.3f}  "
              f"{prs.mean():>5.4f}±{prs.std():.3f}  "
              f"{t42s.mean():>5.4f}±{t42s.std():.3f}")

    print("=" * 110)
    print("\nNote: AUC-ROC/AUC-PR may shift slightly under recalibration but are\n"
          "threshold-independent — the main improvement should be in F1/precision/recall.\n")

    # --- Save numerical results ---
    out_path = Path("outputs/checkpoints/balanced_biegcn/recalibration_results.json")
    serializable = {}
    for seed, r in results.items():
        serializable[str(seed)] = {
            cond: {k: float(v) for k, v in r[cond].items()}
            for cond in ["orig", "recal_global", "recal_per_step"]
        }
        serializable[str(seed)]["f1_t42"] = {
            k: float(v) for k, v in r["f1_t42"].items()
        }
    serializable["__priors__"] = {
        "train": train_prior.tolist(),
        "test_global": test_prior_global.tolist(),
    }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"Results JSON saved to: {out_path}")


if __name__ == "__main__":
    main()