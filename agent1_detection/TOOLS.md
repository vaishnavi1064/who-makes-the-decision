# Agent 1 graph-tool suite — the contract Person 2 builds against

This is the frozen interface between Person 1 ("the environment") and
Person 2 ("the investigator"). Person 2 can mock every function here against
`agent1_detection/schemas.py` alone — none of these require the actual graph loaded to
write against, only to run for real.

## Files

| File | Owns |
|---|---|
| `agent1_detection/schemas.py` | Pydantic result models — the actual contract. Nothing here should change without both people agreeing. |
| `agent1_detection/graph_store.py` | `GraphStore` — loads `tx_data.pt` / `actor_data.pt` / `cross_links.pkl` / `id_maps.pkl` / `scalers.pkl` once, exposes O(1)/O(degree) lookups. `get_graph_store()` is a module-level singleton (mirrors `agent2_investigation/retriever.py`'s "never construct per-call" pattern) — call it, don't build `GraphStore()` yourself unless you're testing. |
| `agent1_detection/tools.py` | The 4 tool functions. |
| `agent1_detection/build_score_cache.py` | Run once (or whenever checkpoints change) to populate `data/tx_scores.json`. |
| `agent1_detection/build_wallet_score_cache.py` | Same job for wallets: runs the trained WalletGAT ensemble and writes `data/wallet_scores.json`. Requires `wallet_gnn_<preset>_seed*.pt` checkpoints first (see `agent1_detection/src/models/wallet_gnn/`). |
| `agent1_detection/tests/test_tools.py` | Smoke tests against real data (not mocked) — run these if you touch `graph_store.py`. |

## The 4 tools

```python
from agent1_detection.tools import expand_counterparties, wallet_history, trace_flow, cluster_membership
```

### `expand_counterparties(tx_id: str) -> CounterpartiesResult`
One hop out from a transaction: upstream txs (funded it), downstream txs (it
funded), and linked wallets (via `cross_links`).

### `wallet_history(address: str) -> WalletHistoryResult`
Actor-GNN `illicit_score` (once trained — see below) + activity summary +
every transaction this wallet touched.

### `trace_flow(tx_id: str, k_hops: int = 2, direction: "upstream"|"downstream"|"both" = "downstream") -> FlowTraceResult`
BFS fund-flow trace, hop by hop, up to `k_hops`. Capped at
`MAX_FANOUT_PER_HOP=200` per node per hop (sets `truncated=True` if hit —
treat the result as a lower bound, not exhaustive, when that flag is set).

### `cluster_membership(address: str) -> ClusterMembershipResult`
1-hop wallet-graph proximity to known-illicit addresses.
`neighbor_illicit_fraction` is **label-based and real today**.
`neighbor_mean_illicit_score` is **model-based and None until the Actor GNN
lands** — don't conflate the two when reading results.

## Transaction/wallet identifiers

- Transactions: pass `"node_<idx>"` (what Agent 1's `InvestigationSummary.
  transaction_id` already emits — see `agent1_detection/wrapper.py`) or a real Elliptic++
  `txId` as a string; `GraphStore.resolve_tx_idx` accepts both.
- Wallets: pass the raw address string (e.g.
  `"156nZDyefGDqrx1c7UE5hfko1YyZkJYGsb"`) — this is the natural key in
  `id_maps.pkl`'s `addr_map`, no alternate format.

## Score availability — read this before trusting a `None`

| Score | Status | How to populate |
|---|---|---|
| `TxRef.illicit_score` (Agent 1 / Balanced-BiEGCN) | **Real today.** `data/tx_scores.json` exists, built from the already-trained 5-seed ensemble. | `python -m agent1_detection.build_score_cache` (re-run if checkpoints change) |
| `WalletRef.illicit_score` (Actor/wallet GNN) | **Real today.** Full 5-seed `--preset full` training is done; `data/wallet_scores.json` holds scores for all 822,942 wallets from the trained ensemble (5-seed test AUC 0.7040 — see `eval_output.txt`). | Already populated — re-run `python -m agent1_detection.build_wallet_score_cache --preset full` only if checkpoints change. See `agent1_detection/src/models/wallet_gnn/README.md`. |

Every result carries a `data_quality: DataQuality` block
(`low_reliability_timestep`, `tx_score_available`, `wallet_score_available`)
computed over **every node referenced in that result**, not just the root —
check it before trusting a score is present.

## Data-integrity notes Person 1 owns

- `low_reliability_timestep` fires at `timestep >= 43`
  (`agent1_detection.wrapper.POST_SHIFT_TIMESTEP` — imported, not redefined, so there's
  one definition of this threshold in the whole codebase).
- Wallet feature column names are **not** exposed as semantic names
  (`btc_transacted_total`, etc.) on this branch — `wallets_features.csv` is a
  Git-LFS pointer on `main`/`model3-gtct`, not materialized here, so we can't
  verify the exact 169-column ordering. `WalletActivitySummary.raw_features`
  exposes `feat_0..feat_19` inverse-scaled to original units instead of
  guessing names — same precedent as `agent1_detection/wrapper.py`'s `feat_i`
  placeholders for transaction features.
