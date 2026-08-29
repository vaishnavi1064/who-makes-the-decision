"""
Pydantic result schemas for Agent 1's graph-tool suite (agent1_detection/tools.py).

This is the frozen contract Person 2 (the investigator) builds against —
follows the same pattern as agent2_investigation/schemas.py: every tool returns one of
these models, never a raw dict, so P2 can mock these tools from day 1
without the actual graph loaded.

Score availability (be honest about what's real today, not aspirational):
  - `TxRef.illicit_score` — Agent 1 (Balanced-BiEGCN) is already trained.
    Populated once `data/tx_scores.json` exists
    (`python -m agent1_detection.build_score_cache`); None until then.
  - `WalletRef.illicit_score` — the Actor/wallet GNN (agent1_detection/src/models/
    wallet_gnn/) has now completed full 5-seed training (`--preset full`)
    and is populated from `data/wallet_scores.json` (all 822,942 wallets,
    5-seed ensemble test AUC 0.7040) — see
    agent1_detection/src/models/wallet_gnn/README.md. `cluster_membership`'s
    `neighbor_illicit_fraction` is label-based and real regardless.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

LabelStr = Literal["illicit", "licit", "unknown"]


class DataQuality(BaseModel):
    """Every tool result carries this — the data-integrity flags Person 1 owns."""

    low_reliability_timestep: bool = Field(
        default=False,
        description=(
            "True if any node in this result has timestep >= 43 "
            "(post-Silk-Road-shutdown; Agent 1's F1 collapses to ~0 there — "
            "see agent1_detection/wrapper.py POST_SHIFT_TIMESTEP)."
        ),
    )
    tx_score_available: bool = Field(
        default=True,
        description="False if Agent 1's cached illicit_score is missing for a node in this result.",
    )
    wallet_score_available: bool = Field(
        default=True,
        description="False if the Actor-GNN's cached illicit_score is missing for a node in this result.",
    )


class TxRef(BaseModel):
    """One transaction, as referenced from a tool result."""

    transaction_id: str = Field(..., description="Canonical 'node_<idx>' form (matches Agent 1's InvestigationSummary.transaction_id).")
    timestep: Optional[int] = Field(None, description="Elliptic++ timestep, 1-49.")
    true_label: LabelStr
    illicit_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Agent 1's P(illicit); None if not yet cached.")


class WalletRef(BaseModel):
    """One wallet address, as referenced from a tool result."""

    address: str
    true_label: LabelStr
    illicit_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Actor-GNN's P(illicit); None until the wallet GNN is trained.")


# ---------- tool 1: expand_counterparties ----------

class CounterpartiesResult(BaseModel):
    transaction_id: str
    upstream_transactions: List[TxRef] = Field(default_factory=list, description="Transactions one hop upstream (funded this tx).")
    downstream_transactions: List[TxRef] = Field(default_factory=list, description="Transactions one hop downstream (this tx funded them).")
    linked_wallets: List[WalletRef] = Field(default_factory=list, description="Wallets linked to this tx via cross_links (AddrTx/TxAddr).")
    data_quality: DataQuality


# ---------- tool 2: wallet_history ----------

class WalletActivitySummary(BaseModel):
    """Wallet feature snapshot.

    Column semantics for actor_data.x are not recoverable on this branch
    (raw wallets_features.csv is a Git-LFS pointer on main/model3-gtct, not
    materialized here) — values are exposed positionally as feat_0..feat_19,
    inverse-scaled to original units. This mirrors the existing precedent in
    agent1_detection/wrapper.py's feat_i placeholders for transaction features rather
    than fabricating column names we can't verify.
    """

    raw_features: Dict[str, float] = Field(default_factory=dict)
    n_linked_transactions: int
    first_timestep_seen: Optional[int]
    last_timestep_seen: Optional[int]


class WalletHistoryResult(BaseModel):
    address: str
    true_label: LabelStr
    illicit_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    activity: WalletActivitySummary
    linked_transactions: List[str] = Field(default_factory=list, description="node_<idx> ids of transactions this wallet touched.")
    data_quality: DataQuality


# ---------- tool 3: trace_flow ----------

class FlowHop(BaseModel):
    hop_index: int
    transactions: List[TxRef]


class FlowTraceResult(BaseModel):
    root_transaction_id: str
    direction: Literal["upstream", "downstream", "both"]
    k_hops: int
    hops: List[FlowHop] = Field(default_factory=list)
    wallets_encountered: List[WalletRef] = Field(default_factory=list)
    max_illicit_score_encountered: Optional[float] = Field(None, ge=0.0, le=1.0)
    truncated: bool = Field(
        default=False,
        description="True if a per-hop fan-out cap (MAX_FANOUT_PER_HOP) was hit; result is a lower bound, not exhaustive.",
    )
    data_quality: DataQuality


# ---------- tool 4: cluster_membership ----------

class ClusterMembershipResult(BaseModel):
    address: str
    true_label: LabelStr
    n_neighbors: int
    n_labeled_neighbors: int
    neighbor_illicit_fraction: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Fraction of labeled 1-hop wallet neighbors that are illicit. None if n_labeled_neighbors == 0.",
    )
    neighbor_mean_illicit_score: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Mean Actor-GNN score across all 1-hop neighbors. None until the wallet GNN is trained.",
    )
    proximity_signal: Literal["known_illicit", "high_proximity", "moderate_proximity", "low_proximity", "insufficient_data"]
    data_quality: DataQuality
