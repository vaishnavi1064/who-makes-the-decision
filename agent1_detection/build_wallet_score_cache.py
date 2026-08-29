"""
One-time (re-run whenever wallet_gnn checkpoints change) script: runs the
trained WalletGAT ensemble over every wallet address and caches
illicit_score to data/wallet_scores.json, keyed by node index. agent1_detection/
graph_store.py loads this lazily (GraphStore.wallet_score), which is what
puts a real number into WalletRef.illicit_score / cluster_membership's
neighbor_mean_illicit_score instead of None.

Mini-batch inference (NeighborLoader), same reason train.py trains
mini-batch: GATv2Conv's forward alone needs ~6GB to gather features for all
5.7M edges at once — that doesn't fit an 8GB GPU, and no_grad doesn't help
(the per-edge feature tensor is materialized during forward regardless of
whether gradients are tracked).

Run from the project root, after training
(see agent1_detection/src/models/wallet_gnn/README.md):
    python -m agent1_detection.build_wallet_score_cache                  # expects --preset full checkpoints
    python -m agent1_detection.build_wallet_score_cache --preset sanity  # smoke test against the 1-seed sanity checkpoint
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import NeighborLoader

from agent1_detection.src.models.wallet_gnn.config import PRESETS
from agent1_detection.src.models.wallet_gnn.model import WalletGAT

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "actor_data.pt"
CKPT_DIR = ROOT / "model_outputs"
OUT_PATH = ROOT / "data" / "wallet_scores.json"

# One-off batch job, not latency-sensitive — same reasoning as build_score_cache.py:
# the GPU here is small (8GB) and shared, so CPU avoids fighting for VRAM.
DEVICE = torch.device("cpu")


def load_ensemble(preset: str, cfg) -> list:
    models = []
    for seed in cfg.seeds:
        ckpt_path = CKPT_DIR / f"wallet_gnn_{preset}_seed{seed}.pt"
        if not ckpt_path.exists():
            print(f"  [build_wallet_score_cache] seed {seed}: MISSING ({ckpt_path.name}), skipping")
            continue
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model = WalletGAT(in_channels=ckpt["in_channels"], hidden_channels=cfg.hidden_channels,
                           heads=cfg.heads, dropout=cfg.dropout)
        model.load_state_dict(ckpt["model_state"])
        model.to(DEVICE).eval()
        models.append(model)
    return models


@torch.no_grad()
def score_all_wallets(models: list, data, cfg) -> dict:
    data.edge_index = data.edge_index_bi
    all_idx = torch.arange(data.num_nodes)
    loader = NeighborLoader(data, num_neighbors=cfg.num_neighbors, batch_size=cfg.batch_size,
                             input_nodes=all_idx, shuffle=False)

    scores: dict[int, float] = {}
    for batch in loader:
        batch = batch.to(DEVICE)
        seed_node_ids = batch.n_id[:batch.batch_size].tolist()
        probs_per_model = []
        for model in models:
            logits = model(batch.x, batch.edge_index)[:batch.batch_size]
            probs_per_model.append(torch.softmax(logits, dim=1)[:, 0])  # P(illicit)
        mean_probs = torch.stack(probs_per_model, dim=0).mean(dim=0)
        for node_idx, p in zip(seed_node_ids, mean_probs.tolist()):
            scores[node_idx] = p
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default="full")
    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    print(f"[build_wallet_score_cache] Loading WalletGAT '{args.preset}' ensemble (CPU) ...")
    models = load_ensemble(args.preset, cfg)
    if not models:
        raise FileNotFoundError(
            f"No wallet_gnn_{args.preset}_seed*.pt checkpoints found in {CKPT_DIR}. Train first: "
            f"python -m agent1_detection.src.models.wallet_gnn.train --preset {args.preset}"
        )
    print(f"[build_wallet_score_cache] {len(models)}/{len(cfg.seeds)} seed(s) loaded.")

    print("[build_wallet_score_cache] Loading actor_data.pt ...")
    data = torch.load(DATA_PATH, weights_only=False)

    print("[build_wallet_score_cache] Scoring all wallets ...")
    scores = score_all_wallets(models, data, cfg)

    cache = {str(k): v for k, v in scores.items()}
    OUT_PATH.write_text(json.dumps(cache))
    print(f"[build_wallet_score_cache] Wrote {len(cache)} wallet scores -> {OUT_PATH}")


if __name__ == "__main__":
    main()
