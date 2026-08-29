"""
P3 — Synthetic overlay (Stage 2)
================================
An injectable `graph_tools` dict for ReActInvestigator. For PLANTED ids/addresses
(from synthetic_typologies.SyntheticGraph) it returns fake-but-schema-valid Pydantic
results by traversing the synthetic graph exactly the way agent1_detection.tools traverse the
real store. For any OTHER (real-form) id it DELEGATES to the real agent1_detection.tools
function, passing the shared `store` through — so a mixed investigation still works
and, for pure-synthetic roots, the real 900 MB store is never touched.

Call contract (must match ReActInvestigator._execute -> graph_tools[action](**arguments),
investigator.py:459, args normalized by _validate_arguments:413):
    expand_counterparties(tx_id)
    wallet_history(address)
    trace_flow(tx_id, k_hops, direction)
    cluster_membership(address)
No `store` kwarg is passed by the investigator; the overlay holds the real store by
closure for delegation.

Gold isolation: planted results carry the required true_label (wallets "illicit"),
which the investigator's _sanitize strips before the LLM ever sees it. Detection is
scored only from the gold registry, never from tool output.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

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
from evaluation.synthetic.synthetic_typologies import SyntheticGraph

MAX_FANOUT_PER_HOP = 200  # mirror agent1_detection.tools


# ── synthetic Pydantic builders (mirror agent1_detection.tools._tx_ref / _wallet_ref) ───

def _tx_ref(g: SyntheticGraph, tx_id: str) -> TxRef:
    a = g.tx[tx_id]
    return TxRef(transaction_id=tx_id, timestep=a["timestep"],
                 true_label=a["true_label"], illicit_score=a["illicit_score"])


def _wallet_ref(g: SyntheticGraph, addr: str) -> WalletRef:
    a = g.wallets[addr]
    return WalletRef(address=addr, true_label=a["true_label"], illicit_score=a["illicit_score"])


def _dq(g: SyntheticGraph, tx_ids: List[str], wallet_addrs: List[str]) -> DataQuality:
    ts = [g.tx[t]["timestep"] for t in tx_ids if t in g.tx]
    return DataQuality(
        low_reliability_timestep=any(t is not None and t >= 43 for t in ts),
        tx_score_available=all(g.tx[t]["illicit_score"] is not None for t in tx_ids if t in g.tx),
        wallet_score_available=(all(g.wallets[w]["illicit_score"] is not None
                                    for w in wallet_addrs if w in g.wallets)
                                if wallet_addrs else True),
    )


def _syn_expand(g: SyntheticGraph, tx_id: str) -> CounterpartiesResult:
    up = g.tx_upstream.get(tx_id, [])[:MAX_FANOUT_PER_HOP]
    down = g.tx_downstream.get(tx_id, [])[:MAX_FANOUT_PER_HOP]
    wallets = g.tx_wallets.get(tx_id, [])
    return CounterpartiesResult(
        transaction_id=tx_id,
        upstream_transactions=[_tx_ref(g, t) for t in up],
        downstream_transactions=[_tx_ref(g, t) for t in down],
        linked_wallets=[_wallet_ref(g, w) for w in wallets],
        data_quality=_dq(g, [tx_id] + up + down, wallets),
    )


def _syn_wallet_history(g: SyntheticGraph, address: str) -> WalletHistoryResult:
    a = g.wallets[address]
    linked = g.wallet_txs.get(address, [])
    ts = [g.tx[t]["timestep"] for t in linked if t in g.tx]
    return WalletHistoryResult(
        address=address,
        true_label=a["true_label"],
        illicit_score=a["illicit_score"],
        activity=WalletActivitySummary(
            raw_features={},
            n_linked_transactions=len(linked),
            first_timestep_seen=min(ts) if ts else None,
            last_timestep_seen=max(ts) if ts else None,
        ),
        linked_transactions=list(linked),
        data_quality=_dq(g, linked, [address]),
    )


def _syn_trace_flow(g: SyntheticGraph, tx_id: str, k_hops: int, direction: str) -> FlowTraceResult:
    neigh = []
    if direction in ("downstream", "both"):
        neigh.append(g.tx_downstream)
    if direction in ("upstream", "both"):
        neigh.append(g.tx_upstream)
    visited = {tx_id}
    frontier = {tx_id}
    hops: List[FlowHop] = []
    all_wallets: Dict[str, WalletRef] = {}
    max_score: Optional[float] = None
    all_tx = [tx_id]
    for hop in range(1, k_hops + 1):
        nxt: set = set()
        for node in frontier:
            for adj in neigh:
                nxt.update(adj.get(node, []))
        nxt -= visited
        if not nxt:
            break
        visited |= nxt
        hops.append(FlowHop(hop_index=hop, transactions=[_tx_ref(g, t) for t in nxt]))
        for t in nxt:
            all_tx.append(t)
            for w in g.tx_wallets.get(t, []):
                if w not in all_wallets:
                    all_wallets[w] = _wallet_ref(g, w)
                s = g.wallets[w]["illicit_score"]
                if s is not None:
                    max_score = s if max_score is None else max(max_score, s)
        frontier = nxt
    return FlowTraceResult(
        root_transaction_id=tx_id, direction=direction, k_hops=k_hops, hops=hops,
        wallets_encountered=list(all_wallets.values()),
        max_illicit_score_encountered=max_score, truncated=False,
        data_quality=_dq(g, all_tx, list(all_wallets.keys())),
    )


def _syn_cluster(g: SyntheticGraph, address: str) -> ClusterMembershipResult:
    a = g.wallets[address]
    neighbors = g.wallet_neighbors.get(address, [])
    labels = [g.wallets[n]["true_label"] for n in neighbors if n in g.wallets]
    labeled = [l for l in labels if l != "unknown"]
    n_illicit = sum(1 for l in labeled if l == "illicit")
    frac = (n_illicit / len(labeled)) if labeled else None
    scores = [g.wallets[n]["illicit_score"] for n in neighbors
              if n in g.wallets and g.wallets[n]["illicit_score"] is not None]
    mean_score = (sum(scores) / len(scores)) if scores else None
    # mirror agent1_detection.tools.cluster_membership signal logic exactly
    if a["true_label"] == "illicit":
        signal = "known_illicit"
    elif frac is None:
        signal = "insufficient_data"
    elif frac >= 0.5:
        signal = "high_proximity"
    elif frac >= 0.15:
        signal = "moderate_proximity"
    else:
        signal = "low_proximity"
    return ClusterMembershipResult(
        address=address, true_label=a["true_label"],
        n_neighbors=len(neighbors), n_labeled_neighbors=len(labeled),
        neighbor_illicit_fraction=frac, neighbor_mean_illicit_score=mean_score,
        proximity_signal=signal, data_quality=_dq(g, [], neighbors),
    )


# ── overlay factory ───────────────────────────────────────────────────────────

def build_overlay(graph: SyntheticGraph,
                  real_store: Any = None) -> Dict[str, Callable[..., Any]]:
    """graph_tools dict: planted ids -> synthetic Pydantic; real-form ids -> delegate."""
    def _real(name: str) -> Callable[..., Any]:
        from agent1_detection import tools as _t          # lazy: no store load unless a real id is hit
        return getattr(_t, name)

    def expand_counterparties(tx_id: str, **_) -> CounterpartiesResult:
        if graph.is_planted_tx(tx_id):
            return _syn_expand(graph, tx_id)
        return _real("expand_counterparties")(tx_id, store=real_store)

    def wallet_history(address: str, **_) -> WalletHistoryResult:
        if graph.is_planted_wallet(address):
            return _syn_wallet_history(graph, address)
        return _real("wallet_history")(address, store=real_store)

    def trace_flow(tx_id: str, k_hops: int = 2, direction: str = "downstream", **_) -> FlowTraceResult:
        if graph.is_planted_tx(tx_id):
            return _syn_trace_flow(graph, tx_id, k_hops, direction)
        return _real("trace_flow")(tx_id, k_hops=k_hops, direction=direction, store=real_store)

    def cluster_membership(address: str, **_) -> ClusterMembershipResult:
        if graph.is_planted_wallet(address):
            return _syn_cluster(graph, address)
        return _real("cluster_membership")(address, store=real_store)

    return {
        "expand_counterparties": expand_counterparties,
        "wallet_history": wallet_history,
        "trace_flow": trace_flow,
        "cluster_membership": cluster_membership,
    }
