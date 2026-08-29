"""
Diagnose overfitting vs underfitting vs distribution shift.

For each of the 5 trained checkpoints:
  - Compute train F1 (on the data the model trained on)
  - Compute val F1 (held-out, used for early stopping)
  - Compute test F1 (completely held out)

Then look at the gaps:
  - Train F1 - Val F1 gap  ≈ training-side overfitting signal
  - Val F1 - Test F1 gap   ≈ distribution-shift signal

Diagnosis chart:
  - Train high, Val low, Test low  → overfitting
  - Train low,  Val low, Test low  → underfitting
  - Train high, Val high, Test low → distribution shift
  - Train high, Val high, Test high → healthy

Runs against both protocols (original 1-34 and extended 1-39).
"""
import argparse
import json
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from agent1_detection.src.models.balanced_biegcn.model import BalancedBiEGCN
from agent1_detection.src.models.balanced_biegcn.train import build_per_timestep_data
from agent1_detection.src.models.balanced_biegcn.train_long import build_per_timestep_data_long
from agent1_detection.src.models.balanced_biegcn.evaluate import collect_predictions


SEEDS = [1, 7, 42, 123, 999]


def metrics_for(model, timestep_data, mask_key):
    """Return (f1, precision, recall) on the given mask."""
    preds, _, labels, _ = collect_predictions(model, timestep_data, mask_key=mask_key)
    f1 = f1_score(labels, preds, pos_label=0, zero_division=0)
    prec = precision_score(labels, preds, pos_label=0, zero_division=0)
    rec = recall_score(labels, preds, pos_label=0, zero_division=0)
    return f1, prec, rec, len(labels)


def diagnose_one_protocol(protocol_name, ckpt_suffix, build_fn, tx_data, device):
    """Run diagnostic on one protocol (either '' for original or '_long' for extended)."""
    print("\n" + "=" * 95)
    print(f"PROTOCOL: {protocol_name}")
    print("=" * 95)
    
    timestep_data = build_fn(tx_data, device)
    
    rows = []
    for seed in SEEDS:
        ckpt_path = Path(
            f"outputs/checkpoints/balanced_biegcn/best_seed{seed}{ckpt_suffix}.pt"
        )
        if not ckpt_path.exists():
            print(f"  seed {seed}: MISSING, skipping")
            continue
        
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = BalancedBiEGCN(in_channels=182).to(device)
        model.load_state_dict(ckpt["model_state"])
        
        train_f1, train_p, train_r, n_train = metrics_for(model, timestep_data, "train_mask")
        val_f1, val_p, val_r, n_val = metrics_for(model, timestep_data, "val_mask")
        test_f1, test_p, test_r, n_test = metrics_for(model, timestep_data, "test_mask")
        
        gap_tv = train_f1 - val_f1
        gap_vt = val_f1 - test_f1
        
        rows.append({
            "seed": seed,
            "best_epoch": ckpt["epoch"],
            "train_f1": train_f1, "val_f1": val_f1, "test_f1": test_f1,
            "gap_train_val": gap_tv, "gap_val_test": gap_vt,
            "n_train": n_train, "n_val": n_val, "n_test": n_test,
        })
        
        print(f"  seed {seed}: train F1 = {train_f1:.4f}, "
              f"val F1 = {val_f1:.4f}, test F1 = {test_f1:.4f}")
    
    if not rows:
        return None
    
    # Aggregate
    train_f1s = np.array([r["train_f1"] for r in rows])
    val_f1s = np.array([r["val_f1"] for r in rows])
    test_f1s = np.array([r["test_f1"] for r in rows])
    
    gap_tv = train_f1s - val_f1s
    gap_vt = val_f1s - test_f1s
    
    print(f"\nMean across {len(rows)} seeds:")
    print(f"  Train F1:           {train_f1s.mean():.4f} ± {train_f1s.std():.4f}  "
          f"(n = {rows[0]['n_train']})")
    print(f"  Val F1:             {val_f1s.mean():.4f} ± {val_f1s.std():.4f}  "
          f"(n = {rows[0]['n_val']})")
    print(f"  Test F1:            {test_f1s.mean():.4f} ± {test_f1s.std():.4f}  "
          f"(n = {rows[0]['n_test']})")
    print(f"  Train - Val gap:    {gap_tv.mean():+.4f}  (training overfit signal)")
    print(f"  Val - Test gap:     {gap_vt.mean():+.4f}  (distribution shift signal)")
    
    # Diagnosis
    print(f"\nDIAGNOSIS:")
    train_high = train_f1s.mean() > 0.6
    val_high = val_f1s.mean() > 0.5
    test_high = test_f1s.mean() > 0.5
    tv_gap_large = gap_tv.mean() > 0.15
    vt_gap_large = gap_vt.mean() > 0.15
    
    if not train_high and not val_high and not test_high:
        diagnosis = "UNDERFITTING — model is too weak to fit even training data"
    elif train_high and val_high and test_high:
        diagnosis = "HEALTHY — all three close, no major fit issues"
    elif train_high and vt_gap_large and not test_high:
        diagnosis = ("DISTRIBUTION SHIFT — model fits train/val well but test is "
                     "different. Per-timestep collapse expected.")
    elif tv_gap_large and train_high and not val_high:
        diagnosis = "OVERFITTING (training-side) — train good, val/test much worse"
    else:
        diagnosis = "MIXED — partial fit issues, see per-seed numbers"
    
    print(f"  {diagnosis}")
    
    return {
        "rows": rows,
        "mean_train_f1": float(train_f1s.mean()),
        "mean_val_f1": float(val_f1s.mean()),
        "mean_test_f1": float(test_f1s.mean()),
        "mean_train_val_gap": float(gap_tv.mean()),
        "mean_val_test_gap": float(gap_vt.mean()),
        "diagnosis": diagnosis,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocols", type=str, nargs="+",
                        default=["original", "extended"],
                        choices=["original", "extended"],
                        help="Which protocols to diagnose")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    print("Loading data...")
    tx_data = torch.load("outputs/tx_data.pt", weights_only=False)
    
    all_results = {}
    
    if "original" in args.protocols:
        all_results["original"] = diagnose_one_protocol(
            "ORIGINAL (train 1-34, val 35-41, test 42-49)",
            ckpt_suffix="",
            build_fn=build_per_timestep_data,
            tx_data=tx_data,
            device=device,
        )
    
    if "extended" in args.protocols:
        all_results["extended"] = diagnose_one_protocol(
            "EXTENDED (train 1-39, val 40-41, test 42-49)",
            ckpt_suffix="_long",
            build_fn=build_per_timestep_data_long,
            tx_data=tx_data,
            device=device,
        )
    
    # Final comparison
    if len(all_results) == 2:
        print("\n" + "=" * 95)
        print("CROSS-PROTOCOL COMPARISON")
        print("=" * 95)
        for name, r in all_results.items():
            if r is None:
                continue
            print(f"\n  {name.upper()}:")
            print(f"    train: {r['mean_train_f1']:.4f}   "
                  f"val: {r['mean_val_f1']:.4f}   "
                  f"test: {r['mean_test_f1']:.4f}")
            print(f"    train-val gap: {r['mean_train_val_gap']:+.4f}   "
                  f"val-test gap: {r['mean_val_test_gap']:+.4f}")
    
    # Save JSON
    out_path = Path("outputs/checkpoints/balanced_biegcn/fit_diagnostic.json")
    serializable = {}
    for proto, r in all_results.items():
        if r is None:
            continue
        serializable[proto] = {
            "mean_train_f1": r["mean_train_f1"],
            "mean_val_f1": r["mean_val_f1"],
            "mean_test_f1": r["mean_test_f1"],
            "mean_train_val_gap": r["mean_train_val_gap"],
            "mean_val_test_gap": r["mean_val_test_gap"],
            "diagnosis": r["diagnosis"],
            "per_seed": [
                {k: (int(v) if isinstance(v, (int,)) and k in ("seed","best_epoch","n_train","n_val","n_test")
                     else float(v) if isinstance(v, (int, float))
                     else v)
                 for k, v in row.items()}
                for row in r["rows"]
            ],
        }
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults JSON saved to: {out_path}")


if __name__ == "__main__":
    main()