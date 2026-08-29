"""
agent1_detection/tools.py
===============
The graph-traversal tool suite the investigator (Agent 2 / Person 2) calls.

Frozen contract: each function takes a plain string id and returns one of
the Pydantic models in agent1_detection/schemas.py — never a raw dict. Person 2 can
mock these against agent1_detection/schemas.py alone, without the actual graph loaded.

    expand_counterparties(tx_id)             -> CounterpartiesResult
    wallet_history(address)                  -> WalletHistoryResult
    trace_flow(tx_id, k_hops, direction)     -> FlowTraceResult
    cluster_membership(address)              -> ClusterMembershipResult

Score honesty:
  - Agent 1 tx `illicit_score` is populated once `data/tx_scores.json` exists
    (`python -m agent1_detection.build_score_cache`). Until then, None.
  - Actor-GNN wallet `illicit_score` is None until `data/wallet_scores.json`
    exists (`python -m agent1_detection.build_wallet_score_cache`, which needs the
    `wallet_gnn` model trained first — see
    agent1_detection/src/models/wallet_gnn/README.md). `cluster_membership`'s
    label-based `neighbor_illicit_fraction` is real today regardless of that.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from agent1_detection.graph_store import GraphStore, get_graph_store
from agent1_detection.schemas import (
    ClusterMembershipResult,
    CounterpartiesResult,
    DataQuality,
    FlowHop,
    FlowTraceResult,
    TxRef,
    WalletActivitySummary,
    WalletHistoryResult,
    WalletRef,
)

# Safety cap so one hairball node can't blow up a trace/expand call.
MAX_FANOUT_PER_HOP = 200


def _tx_ref(store: GraphStore, idx: int) -> TxRef:
    return TxRef(
        transaction_id=store.tx_node_id(idx),
        timestep=store.tx_timestep(idx),
        true_label=store.tx_label(idx),
        illicit_score=store.tx_score(idx),
    )


def _wallet_ref(store: GraphStore, idx: int) -> WalletRef:
    return WalletRef(
        address=store.idx_to_addr[idx],
        true_label=store.wallet_label(idx),
        illicit_score=store.wallet_score(idx),
    )


def expand_counterparties(tx_id: str, *, store: Optional[GraphStore] = None) -> CounterpartiesResult:
    """One hop out from a transaction: upstream/downstream txs + linked wallets."""
    store = store or get_graph_store()
    idx = store.resolve_tx_idx(tx_id)

    upstream_idx = store.tx_upstream(idx)[:MAX_FANOUT_PER_HOP]
    downstream_idx = store.tx_downstream(idx)[:MAX_FANOUT_PER_HOP]
    upstream = [_tx_ref(store, i) for i in upstream_idx]
    downstream = [_tx_ref(store, i) for i in downstream_idx]
    wallets = [_wallet_ref(store, w) for w in store.linked_wallets(idx)]

    all_tx_idx = [idx] + upstream_idx + downstream_idx
    timesteps = [store.tx_timestep(i) for i in all_tx_idx]
    dq = DataQuality(
        low_reliability_timestep=any(store.is_low_reliability(t) for t in timesteps),
        tx_score_available=all(store.tx_score(i) is not None for i in all_tx_idx),
        wallet_score_available=all(w.illicit_score is not None for w in wallets) if wallets else True,
    )

    return CounterpartiesResult(
        transaction_id=store.tx_node_id(idx),
        upstream_transactions=upstream,
        downstream_transactions=downstream,
        linked_wallets=wallets,
        data_quality=dq,
    )


def wallet_history(address: str, *, store: Optional[GraphStore] = None) -> WalletHistoryResult:
    """Actor-GNN score (once available) + activity summary for one wallet."""
    store = store or get_graph_store()
    idx = store.resolve_wallet_idx(address)

    linked = store.linked_txs(idx)
    timesteps = [store.tx_timestep(t) for t in linked]

    unscaled = store.actor_scaler.inverse_transform(store.actor_data.x[idx].numpy().reshape(1, -1))[0]
    raw_features = {f"feat_{i}": float(unscaled[i]) for i in range(min(20, len(unscaled)))}

    activity = WalletActivitySummary(
        raw_features=raw_features,
        n_linked_transactions=len(linked),
        first_timestep_seen=min(timesteps) if timesteps else None,
        last_timestep_seen=max(timesteps) if timesteps else None,
    )

    dq = DataQuality(
        low_reliability_timestep=any(store.is_low_reliability(t) for t in timesteps),
        tx_score_available=all(store.tx_score(t) is not None for t in linked) if linked else True,
        wallet_score_available=store.wallet_score(idx) is not None,
    )

    return WalletHistoryResult(
        address=address,
        true_label=store.wallet_label(idx),
        illicit_score=store.wallet_score(idx),
        activity=activity,
        linked_transactions=[store.tx_node_id(t) for t in linked],
        data_quality=dq,
    )


def trace_flow(
    tx_id: str,
    k_hops: int = 2,
    direction: Literal["upstream", "downstream", "both"] = "downstream",
    *,
    store: Optional[GraphStore] = None,
) -> FlowTraceResult:
    """BFS fund-flow trace, hop by hop, up to k_hops."""
    store = store or get_graph_store()
    root_idx = store.resolve_tx_idx(tx_id)
    if k_hops < 1:
        raise ValueError("k_hops must be >= 1")

    neighbor_fns = []
    if direction in ("downstream", "both"):
        neighbor_fns.append(store.tx_downstream)
    if direction in ("upstream", "both"):
        neighbor_fns.append(store.tx_upstream)

    visited = {root_idx}
    frontier = {root_idx}
    hops: List[FlowHop] = []
    truncated = False
    all_wallets: dict = {}
    max_score: Optional[float] = None
    all_timesteps = [store.tx_timestep(root_idx)]

    for hop in range(1, k_hops + 1):
        next_frontier = set()
        for node in frontier:
            for fn in neighbor_fns:
                neighbors = fn(node)
                if len(neighbors) > MAX_FANOUT_PER_HOP:
                    neighbors = neighbors[:MAX_FANOUT_PER_HOP]
                    truncated = True
                next_frontier.update(neighbors)
        next_frontier -= visited
        if not next_frontier:
            break
        visited |= next_frontier
        hops.append(FlowHop(hop_index=hop, transactions=[_tx_ref(store, i) for i in next_frontier]))

        for i in next_frontier:
            all_timesteps.append(store.tx_timestep(i))
            for w in store.linked_wallets(i):
                if w not in all_wallets:
                    all_wallets[w] = _wallet_ref(store, w)
                score = all_wallets[w].illicit_score
                if score is not None:
                    max_score = score if max_score is None else max(max_score, score)

        frontier = next_frontier

    dq = DataQuality(
        low_reliability_timestep=any(store.is_low_reliability(t) for t in all_timesteps),
        tx_score_available=all(store.tx_score(i) is not None for i in visited),
        wallet_score_available=all(w.illicit_score is not None for w in all_wallets.values()) if all_wallets else True,
    )

    return FlowTraceResult(
        root_transaction_id=store.tx_node_id(root_idx),
        direction=direction,
        k_hops=k_hops,
        hops=hops,
        wallets_encountered=list(all_wallets.values()),
        max_illicit_score_encountered=max_score,
        truncated=truncated,
        data_quality=dq,
    )


def cluster_membership(address: str, *, store: Optional[GraphStore] = None) -> ClusterMembershipResult:
    """1-hop wallet-graph proximity to known-illicit addresses.

    `neighbor_illicit_fraction` is label-based and real today. `neighbor_mean_
    illicit_score` is model-based and stays None until the Actor GNN lands.
    """
    store = store or get_graph_store()
    idx = store.resolve_wallet_idx(address)
    true_label = store.wallet_label(idx)

    neighbors = store.wallet_neighbors(idx)
    neighbor_labels = [store.wallet_label(n) for n in neighbors]
    labeled = [l for l in neighbor_labels if l != "unknown"]
    n_illicit = sum(1 for l in labeled if l == "illicit")
    neighbor_illicit_fraction = (n_illicit / len(labeled)) if labeled else None

    neighbor_scores = [s for n in neighbors if (s := store.wallet_score(n)) is not None]
    neighbor_mean_score = (sum(neighbor_scores) / len(neighbor_scores)) if neighbor_scores else None

    if true_label == "illicit":
        signal = "known_illicit"
    elif neighbor_illicit_fraction is None:
        signal = "insufficient_data"
    elif neighbor_illicit_fraction >= 0.5:
        signal = "high_proximity"
    elif neighbor_illicit_fraction >= 0.15:
        signal = "moderate_proximity"
    else:
        signal = "low_proximity"

    dq = DataQuality(
        low_reliability_timestep=store.is_low_reliability(store.wallet_timestep(idx)),
        tx_score_available=True,
        wallet_score_available=neighbor_mean_score is not None,
    )

    return ClusterMembershipResult(
        address=address,
        true_label=true_label,
        n_neighbors=len(neighbors),
        n_labeled_neighbors=len(labeled),
        neighbor_illicit_fraction=neighbor_illicit_fraction,
        neighbor_mean_illicit_score=neighbor_mean_score,
        proximity_signal=signal,
        data_quality=dq,
    )
