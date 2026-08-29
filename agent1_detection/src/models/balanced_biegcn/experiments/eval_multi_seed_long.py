"""
Evaluate the 5 _long checkpoints (extended split: train 1-39, val 40-41).

Identical to eval_multi_seed.py except it loads best_seed{N}_long.pt files.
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
from agent1_detection.src.models.balanced_biegcn.train_long import build_per_timestep_data_long
from agent1_detection.src.models.balanced_biegcn.evaluate import collect_predictions


SEEDS = [1, 7, 42, 123, 999]


def evaluate_checkpoint(ckpt_path, timestep_data, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = BalancedBiEGCN(in_channels=182).to(device)
    model.load_state_dict(ckpt["model_state"])

    test_preds, test_probs, test_labels, test_per_step = collect_predictions(
        model, timestep_data, mask_key="test_mask"
    )
    val_preds, val_probs, val_labels, _ = collect_predictions(
        model, timestep_data, mask_key="val_mask"
    )

    f1 = f1_score(test_labels, test_preds, pos_label=0, zero_division=0)
    prec = precision_score(test_labels, test_preds, pos_label=0, zero_division=0)
    rec = recall_score(test_labels, test_preds, pos_label=0, zero_division=0)

    illicit_probs = test_probs[:, 0]
    binary_target = (test_labels == 0).astype(int)
    try:
        auc_roc = roc_auc_score(binary_target, illicit_probs)
    except ValueError:
        auc_roc = float("nan")
    try:
        auc_pr = average_precision_score(binary_target, illicit_probs)
    except ValueError:
        auc_pr = float("nan")

    t42_f1 = float("nan")
    for step in test_per_step:
        if step["t"] == 42:
            t42_f1 = f1_score(step["labels"], step["preds"],
                              pos_label=0, zero_division=0)
            break

    val_f1 = f1_score(val_labels, val_preds, pos_label=0, zero_division=0)

    return {
        "best_epoch": ckpt["epoch"],
        "val_f1": val_f1,
        "test_f1": f1,
        "test_prec": prec,
        "test_rec": rec,
        "test_auc_roc": auc_roc,
        "test_auc_pr": auc_pr,
        "test_f1_t42": t42_f1,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    print("Protocol: EXTENDED (train 1-39, val 40-41, test 42-49)\n")

    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    timestep_data = build_per_timestep_data_long(tx_data, device)

    results = {}
    for seed in SEEDS:
        ckpt_path = Path(f"outputs/checkpoints/balanced_biegcn/best_seed{seed}_long.pt")
        if not ckpt_path.exists():
            print(f"WARNING: {ckpt_path} not found, skipping")
            continue
        print(f"Evaluating seed {seed}...")
        results[seed] = evaluate_checkpoint(ckpt_path, timestep_data, device)

    if not results:
        print("No checkpoints found")
        return

    print("\n" + "=" * 95)
    print("MULTI-SEED TEST RESULTS — EXTENDED PROTOCOL (train 1-39)")
    print("=" * 95)

    cols = [
        ("best_epoch",   "best_ep", "{:>7d}"),
        ("val_f1",       "val_F1",   "{:>7.4f}"),
        ("test_f1",      "test_F1",  "{:>7.4f}"),
        ("test_prec",    "test_P",   "{:>7.4f}"),
        ("test_rec",     "test_R",   "{:>7.4f}"),
        ("test_auc_roc", "AUC_ROC",  "{:>7.4f}"),
        ("test_auc_pr",  "AUC_PR",   "{:>7.4f}"),
        ("test_f1_t42",  "F1_t42",   "{:>7.4f}"),
    ]

    header = f"{'seed':>6} " + " ".join(f"{name:>7}" for _, name, _ in cols)
    print(header)
    print("-" * len(header))

    seeds = sorted(results.keys())
    for seed in seeds:
        r = results[seed]
        row = f"{seed:>6}"
        for key, _, fmt in cols:
            row += " " + fmt.format(r[key])
        print(row)

    print("-" * len(header))

    def collect(key):
        return np.array([results[s][key] for s in seeds])

    mean_row = f"{'mean':>6}"
    std_row  = f"{'std':>6}"
    for key, _, fmt in cols:
        vals = collect(key)
        if key == "best_epoch":
            mean_row += " " + "{:>7.1f}".format(vals.mean())
            std_row  += " " + "{:>7.1f}".format(vals.std())
        else:
            mean_row += " " + fmt.format(vals.mean())
            std_row  += " " + fmt.format(vals.std())
    print(mean_row)
    print(std_row)

    print("=" * 95)

    test_f1s = collect("test_f1")
    test_f1_t42s = collect("test_f1_t42")
    auc_rocs = collect("test_auc_roc")
    print(f"\nHEADLINE — EXTENDED PROTOCOL (test set, {len(seeds)} seeds):")
    print(f"  Aggregate F1 (illicit):   {test_f1s.mean():.4f} +/- {test_f1s.std():.4f}")
    print(f"  F1 on timestep 42:        {test_f1_t42s.mean():.4f} +/- {test_f1_t42s.std():.4f}")
    print(f"  AUC-ROC:                  {auc_rocs.mean():.4f} +/- {auc_rocs.std():.4f}")

    # Compare to old protocol
    old_path = Path("outputs/checkpoints/balanced_biegcn/multi_seed_results.json")
    if old_path.exists():
        old_data = json.loads(old_path.read_text())
        old_f1s = np.array([old_data[str(s)]["test_f1"] for s in seeds if str(s) in old_data])
        old_aucs = np.array([old_data[str(s)]["test_auc_roc"] for s in seeds if str(s) in old_data])
        print(f"\nCOMPARISON TO ORIGINAL PROTOCOL (train 1-34):")
        print(f"  Original F1:  {old_f1s.mean():.4f} +/- {old_f1s.std():.4f}")
        print(f"  Extended F1:  {test_f1s.mean():.4f} +/- {test_f1s.std():.4f}")
        print(f"  Delta F1:     {test_f1s.mean() - old_f1s.mean():+.4f}")
        print(f"  Original AUC: {old_aucs.mean():.4f}")
        print(f"  Extended AUC: {auc_rocs.mean():.4f}")
        print(f"  Delta AUC:    {auc_rocs.mean() - old_aucs.mean():+.4f}")

    out_path = Path("outputs/checkpoints/balanced_biegcn/multi_seed_results_long.json")
    serializable = {
        str(s): {k: float(v) for k, v in r.items()} for s, r in results.items()
    }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()