"""
One-time (re-run whenever checkpoints change) script: runs Agent 1's trained
5-seed Balanced-BiEGCN ensemble over every labeled transaction and caches
illicit_score to data/tx_scores.json, keyed by node index (matching
agent1_detection/wrapper.py's "node_<idx>" convention). agent1_detection/graph_store.py loads
this lazily so agent1_detection/tools.py never re-runs inference per call.

Run from the project root:
    python -m agent1_detection.build_score_cache

The wallet-side equivalent is agent1_detection/build_wallet_score_cache.py, which
writes data/wallet_scores.json once the Actor/wallet GNN is trained — see
agent1_detection/src/models/wallet_gnn/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from agent1_detection.wrapper import load_ensemble, score_transactions

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "tx_scores.json"

# The GPU here is small (8GB) and shared with other jobs; this cache is a
# one-off batch job, not latency-sensitive, so CPU avoids fighting for VRAM.
DEVICE = torch.device("cpu")


def main() -> None:
    print("[build_score_cache] Loading Agent 1 ensemble (CPU) ...")
    models = load_ensemble(device=DEVICE)

    print("[build_score_cache] Scoring all labeled transactions ...")
    results = score_transactions(models, device=DEVICE)

    cache = {str(r["node_idx"]): r["illicit_score"] for r in results}
    OUT_PATH.write_text(json.dumps(cache))
    print(f"[build_score_cache] Wrote {len(cache)} tx scores -> {OUT_PATH}")


if __name__ == "__main__":
    main()
