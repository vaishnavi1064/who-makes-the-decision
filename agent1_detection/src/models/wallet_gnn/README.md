# wallet_gnn — WalletGAT

A 2-layer GATv2 classifier that does real message-passing over the **wallet
(Actor) graph** — `data/actor_data.pt` (822,942 nodes, 5.7M bidirectional
`AddrAddr` edges, 169 time-aggregated features per address). No other model
in this codebase scores wallets this way: model3-gtct's "GAT + wallet" mean-
pools static wallet features into a *transaction*-level classifier and never
runs a GNN layer over the wallet graph itself. Until this model is trained,
`WalletRef.illicit_score` in `agent1_detection/schemas.py` stays honestly `None`.

Architecture is GATv2 (`model.py`), mirroring Balanced-BiEGCN's own ablation
finding (GAT > GIN > GraphSAGE > GCN) — a reasonable starting point, not
re-validated on this graph yet.

Labels: `y ∈ {-1, 0, 1}`, where `0 = illicit`, `1 = licit`, `-1 = unlabeled`
(excluded by `train_mask`/`val_mask`/`test_mask`, which only cover the
265,354 labeled addresses).

## Why mini-batch, not full-batch

A true full-batch forward tries to gather per-edge features for all 5.7M
edges at once inside `GATv2Conv`'s attention step — **~6GB for a single conv
layer alone** (heads=4, hidden=64). That OOMs on an 8GB GPU (and strains
system RAM on CPU once backward-pass activations are added). `train.py` uses
`torch_geometric.loader.NeighborLoader` instead: the full graph stays on
CPU, and each batch samples a bounded k-hop neighborhood, so memory scales
with `batch_size`/fanout, not graph size.

## Config presets (`config.py`)

- **`sanity`** — 1 seed, small batch (512) and fanout (`[10, 5]`), capped at
  20 epochs / patience 5. Meant to run to completion on a small/shared GPU
  as a correctness check, not a real result.
- **`full`** — all 5 seeds, batch 4096, fanout `[25, 15]`, full epoch/patience
  budget (200/15). Sized for a machine with more dedicated GPU memory; raise
  `batch_size`/`num_neighbors` further if VRAM allows.

## Setup

`NeighborLoader` needs a compiled sampling backend:
```bash
pip install pyg-lib -f https://data.pyg.org/whl/torch-<your-torch-version>.html
```
(wheel is tied to your exact torch+CUDA build — can't be pinned in
requirements.txt).

## Run

```bash
python -m agent1_detection.src.models.wallet_gnn.train                 # sanity: 1 seed, ~1 min
python -m agent1_detection.src.models.wallet_gnn.train --preset full    # the real run, all 5 seeds
python -m agent1_detection.src.models.wallet_gnn.train --seed 7 --max_epochs 5 --cpu   # ad-hoc override
```

Checkpoints save to `model_outputs/wallet_gnn_<preset>_seed<seed>.pt`
(`model_state`, `config`, `val_auc`, `test_metrics`).

## Handoff recipe (run on the bigger machine)

```bash
python -m agent1_detection.src.models.wallet_gnn.train --preset full            # 1. train all 5 seeds
python -m agent1_detection.src.models.wallet_gnn.evaluate_ensemble --preset full # 2. report standalone ensemble AUC/F1
python -m agent1_detection.build_wallet_score_cache --preset full                # 3. write data/wallet_scores.json
```

Step 3 is what makes `WalletRef.illicit_score` (and `cluster_membership`'s
`neighbor_mean_illicit_score`) stop being `None` in `agent1_detection/tools.py` — no
other code changes needed, `agent1_detection/graph_store.py` picks the file up
automatically once it exists.

## Current status

**`--preset full` is done** — trained on a RunPod 5090. Five checkpoints
(`model_outputs/wallet_gnn_full_seed{1,7,42,123,999}.pt`), ensemble
evaluation, and score-cache building all complete:

| seed | test AUC | test F1 | precision | recall |
|---|---|---|---|---|
| 1 | 0.6851 | 0.2769 | 0.2435 | 0.3210 |
| 7 | 0.7182 | 0.2699 | 0.2686 | 0.2712 |
| 42 | 0.7322 | 0.2614 | 0.2296 | 0.3034 |
| 123 | 0.7023 | 0.2474 | 0.2043 | 0.3136 |
| 999 | 0.6884 | 0.2059 | 0.1433 | 0.3654 |
| **5-seed ensemble** | **0.7040** | **0.2753** | **0.2412** | **0.3206** |

(full numbers in `eval_output.txt` at the repo root.) `data/wallet_scores.json`
now holds real scores for all 822,942 wallets, and `agent1_detection/tools.py`'s
`wallet_history`/`cluster_membership` were confirmed (live, not just by the
sanity smoke test) to return those real, non-`None` scores.

Earlier on this machine (8GB GPU), only `--preset sanity` had been run (1
seed, heavily capped, throwaway numbers: test AUC 0.71, F1 0.17). That run's
`wallet_scores.json` was deleted after validation so it couldn't be mistaken
for a real result — it's superseded by the full run above.
