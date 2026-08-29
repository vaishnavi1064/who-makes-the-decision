"""
Ensemble evaluation for the trained WalletGAT seeds — the "standalone AUC"
deliverable for the Actor/wallet GNN.

Loads every wallet_gnn_<preset>_seed*.pt checkpoint, re-runs each over the
held-out test mask (mini-batch, same NeighborLoader approach as training),
averages softmax P(illicit) across seeds, and reports the ensembled
AUC/F1/precision/recall next to the per-seed numbers train.py already saved
into each checkpoint.

Run:
    python -m agent1_detection.src.models.wallet_gnn.evaluate_ensemble --preset full
    python -m agent1_detection.src.models.wallet_gnn.evaluate_ensemble --preset sanity  # smoke test, 1 seed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.loader import NeighborLoader

from agent1_detection.src.models.wallet_gnn.config import PRESETS
from agent1_detection.src.models.wallet_gnn.model import WalletGAT

ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = ROOT / "data" / "actor_data.pt"
CKPT_DIR = ROOT / "model_outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    args = parser.parse_args()
    cfg = PRESETS[args.preset]
    device = torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(DATA_PATH, weights_only=False)
    data.edge_index = data.edge_index_bi
    test_loader = NeighborLoader(data, num_neighbors=cfg.num_neighbors, batch_size=cfg.batch_size,
                                  input_nodes=data.test_mask, shuffle=False)

    models, per_seed_test = [], {}
    for seed in cfg.seeds:
        ckpt_path = CKPT_DIR / f"wallet_gnn_{args.preset}_seed{seed}.pt"
        if not ckpt_path.exists():
            print(f"  seed {seed}: MISSING ({ckpt_path.name}), skipping")
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = WalletGAT(in_channels=ckpt["in_channels"], hidden_channels=cfg.hidden_channels,
                           heads=cfg.heads, dropout=cfg.dropout).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        models.append(model)
        per_seed_test[seed] = ckpt["test_metrics"]

    if not models:
        raise FileNotFoundError(
            f"No wallet_gnn_{args.preset}_seed*.pt checkpoints in {CKPT_DIR}. Train first: "
            f"python -m agent1_detection.src.models.wallet_gnn.train --preset {args.preset}"
        )

    print(f"\n=== Per-seed TEST metrics (from checkpoints, preset={args.preset}) ===")
    for seed, m in per_seed_test.items():
        print(f"  seed {seed}: auc={m['auc']:.4f} f1={m['f1']:.4f} "
              f"precision={m['precision']:.4f} recall={m['recall']:.4f}")

    per_model_probs = {id(m): [] for m in models}
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            all_labels.append(batch.y[:batch.batch_size].cpu())
            for model in models:
                logits = model(batch.x, batch.edge_index)[:batch.batch_size]
                probs = torch.softmax(logits, dim=1)[:, 0].cpu()
                per_model_probs[id(model)].append(probs)

    y_m = torch.cat(all_labels).numpy()
    stacked = np.stack([torch.cat(per_model_probs[id(m)]).numpy() for m in models], axis=0)
    ensemble_probs = stacked.mean(axis=0)
    preds = (ensemble_probs >= 0.5).astype(int)
    y_pos = (y_m == 0).astype(int)  # sklearn convention: 1 = positive = illicit

    auc = roc_auc_score(y_pos, ensemble_probs) if len(set(y_pos)) > 1 else float("nan")
    f1 = f1_score(y_pos, preds, zero_division=0)
    prec = precision_score(y_pos, preds, zero_division=0)
    rec = recall_score(y_pos, preds, zero_division=0)

    print(f"\n=== {len(models)}-seed ENSEMBLE test metrics ===")
    print(f"  auc={auc:.4f} f1={f1:.4f} precision={prec:.4f} recall={rec:.4f}")


if __name__ == "__main__":
    main()
