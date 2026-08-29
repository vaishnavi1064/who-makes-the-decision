"""
Train the wallet/Actor GNN — 2-layer GATv2 over the AddrAddr wallet graph.

Unlike Balanced-BiEGCN's per-timestep temporal snapshots, actor_data.pt is
ONE static graph with time-aggregated features (ActorPipeline aggregates
each address's features across its timesteps) — there's no recurrent /
per-timestep structure to build here, so this is a standard semi-supervised
node-classification training loop.

Mini-batch (neighbor-sampled), not full-batch: a true full-batch forward
tries to gather per-edge features for all 5.7M bidirectional edges at once
inside GATv2Conv's attention step (~6GB for a single conv layer alone, at
heads=4/hidden=64) — that doesn't fit on the 8GB GPU here (or comfortably in
RAM on CPU either, once backward-pass activations are added). NeighborLoader
keeps the full graph on CPU and samples a bounded k-hop neighborhood per
batch, so memory use is a function of batch_size/fanout, not graph size —
see config.py for the sanity/full presets.

Run:
    python -m agent1_detection.src.models.wallet_gnn.train                   # sanity preset: 1 seed, quick
    python -m agent1_detection.src.models.wallet_gnn.train --preset full      # full preset: all 5 seeds
    python -m agent1_detection.src.models.wallet_gnn.train --seed 7 --max_epochs 5   # ad-hoc override
"""
from __future__ import annotations

import argparse
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.loader import NeighborLoader

from agent1_detection.src.models.wallet_gnn.config import PRESETS, WalletGNNConfig
from agent1_detection.src.models.wallet_gnn.model import WalletGAT

ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = ROOT / "data" / "actor_data.pt"
CKPT_DIR = ROOT / "model_outputs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)[:batch.batch_size]
        probs = torch.softmax(logits, dim=1)[:, 0]  # P(illicit); label convention 0=illicit,1=licit
        all_probs.append(probs.cpu())
        all_labels.append(batch.y[:batch.batch_size].cpu())

    p_m = torch.cat(all_probs).numpy()
    y_m = torch.cat(all_labels).numpy()
    preds_m = (p_m >= 0.5).astype(int)
    y_pos = (y_m == 0).astype(int)  # sklearn convention: 1 = positive = illicit

    auc = roc_auc_score(y_pos, p_m) if len(set(y_pos)) > 1 else float("nan")
    f1 = f1_score(y_pos, preds_m, zero_division=0)
    prec = precision_score(y_pos, preds_m, zero_division=0)
    rec = recall_score(y_pos, preds_m, zero_division=0)
    return {"auc": float(auc), "f1": float(f1), "precision": float(prec), "recall": float(rec)}


def train_one_seed(seed, data, device, cfg: WalletGNNConfig, preset_name: str) -> dict:
    set_seed(seed)
    model = WalletGAT(in_channels=data.num_features, hidden_channels=cfg.hidden_channels,
                       heads=cfg.heads, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # class_weights computed by ActorPipeline: [w_illicit, w_licit], label order 0=illicit,1=licit
    class_weights = data.class_weights.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)

    # `data` (and its edge_index_bi) stays on CPU; NeighborLoader samples from it
    # and only the small per-batch subgraph is moved to `device` below. Loader
    # reads `data.edge_index`, so point it at the bidirectional edges.
    data.edge_index = data.edge_index_bi
    train_loader = NeighborLoader(data, num_neighbors=cfg.num_neighbors, batch_size=cfg.batch_size,
                                   input_nodes=data.train_mask, shuffle=True)
    val_loader = NeighborLoader(data, num_neighbors=cfg.num_neighbors, batch_size=cfg.batch_size,
                                 input_nodes=data.val_mask, shuffle=False)
    test_loader = NeighborLoader(data, num_neighbors=cfg.num_neighbors, batch_size=cfg.batch_size,
                                  input_nodes=data.test_mask, shuffle=False)

    best_val_auc = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index)[:batch.batch_size]
            loss = loss_fn(logits, batch.y[:batch.batch_size])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.batch_size
            n_seen += batch.batch_size
        train_loss = total_loss / n_seen

        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  [seed {seed}] epoch {epoch:3d} loss={train_loss:.4f} "
                  f"val_auc={val_metrics['auc']:.4f} (best={best_val_auc:.4f})")

        if epochs_no_improve >= cfg.patience:
            print(f"  [seed {seed}] early stop at epoch {epoch} (patience={cfg.patience})")
            break

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    print(f"  [seed {seed}] TEST: auc={test_metrics['auc']:.4f} f1={test_metrics['f1']:.4f} "
          f"precision={test_metrics['precision']:.4f} recall={test_metrics['recall']:.4f}")

    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / f"wallet_gnn_{preset_name}_seed{seed}.pt"
    torch.save({
        "model_state": best_state,
        "seed": seed,
        "preset": preset_name,
        "val_auc": best_val_auc,
        "test_metrics": test_metrics,
        "in_channels": data.num_features,
        "config": vars(cfg),
    }, ckpt_path)
    print(f"  [seed {seed}] saved -> {ckpt_path}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default="sanity",
                         help="sanity: quick 1-seed correctness check on a small/shared GPU. "
                              "full: the real multi-seed run, sized for a bigger GPU.")
    parser.add_argument("--seed", type=int, default=None, help="Override preset seeds with a single seed.")
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_neighbors", type=int, nargs="+", default=None,
                         help="Fanout per hop, e.g. --num_neighbors 15 10")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    args = parser.parse_args()

    cfg = replace(PRESETS[args.preset])
    if args.max_epochs is not None:
        cfg.max_epochs = args.max_epochs
    if args.patience is not None:
        cfg.patience = args.patience
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_neighbors is not None:
        cfg.num_neighbors = args.num_neighbors
    seeds = [args.seed] if args.seed is not None else cfg.seeds

    device = torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[wallet_gnn.train] device={device} preset={args.preset}")
    print(f"[wallet_gnn.train] config: {cfg}")

    data = torch.load(DATA_PATH, weights_only=False)
    print(f"[wallet_gnn.train] loaded actor_data.pt: {data.x.shape[0]} nodes, "
          f"{data.edge_index_bi.shape[1]} bi-edges, {data.num_features} features")

    results = {}
    for seed in seeds:
        t0 = time.time()
        results[seed] = train_one_seed(seed, data, device, cfg, args.preset)
        print(f"  [seed {seed}] took {time.time() - t0:.1f}s")

    print("\n=== Summary (test set) ===")
    for seed, m in results.items():
        print(f"  seed {seed}: auc={m['auc']:.4f} f1={m['f1']:.4f} "
              f"precision={m['precision']:.4f} recall={m['recall']:.4f}")


if __name__ == "__main__":
    main()
