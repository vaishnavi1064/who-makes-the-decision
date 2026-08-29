"""
GraphStore — the single shared loader for Agent 1's processed graph data.

Loads tx_data.pt, actor_data.pt, cross_links.pkl, id_maps.pkl, scalers.pkl
ONCE (mirrors agent2_investigation/retriever.py's "never construct per-call" pattern) and
exposes fast neighbor/label/score lookups for agent1_detection/tools.py.

Owns the data-integrity responsibilities from the RA brief:
  - tx <-> wallet joins via cross_links, read verbatim (never re-derived)
  - temporal train/val/test masks, exposed as loaded
  - the ts>=43 post-shift unreliability flag, imported from agent1_detection.wrapper
    so POST_SHIFT_TIMESTEP has exactly one definition in the codebase
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from agent1_detection.wrapper import POST_SHIFT_TIMESTEP  # noqa: F401 - re-exported, single source of truth

_HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = _HERE.parent / "data"

LABEL_NAMES = {0: "illicit", 1: "licit", -1: "unknown"}


def _build_csr(edge_index: torch.Tensor, num_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised CSR adjacency: neighbors of node i = dst[indptr[i]:indptr[i+1]].

    Built once at load time (sort + searchsorted, O(E log E)); every
    per-call neighbor lookup afterwards is an O(degree) array slice.
    """
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    order = np.argsort(src, kind="stable")
    src_sorted = src[order]
    dst_sorted = dst[order]
    indptr = np.searchsorted(src_sorted, np.arange(num_nodes + 1))
    return indptr, dst_sorted


class GraphStore:
    """Loads all of Agent 1's processed graph artifacts once; cheap to query after."""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)

        self.tx_data = torch.load(self.data_dir / "tx_data.pt", weights_only=False)
        self.actor_data = torch.load(self.data_dir / "actor_data.pt", weights_only=False)

        with open(self.data_dir / "cross_links.pkl", "rb") as f:
            cl = pickle.load(f)
        self.tx_to_wallets: Dict[int, List[int]] = cl["tx_to_wallets"]
        self.wallet_to_txs: Dict[int, List[int]] = cl["wallet_to_txs"]

        with open(self.data_dir / "id_maps.pkl", "rb") as f:
            id_maps = pickle.load(f)
        self.tx_id_map: Dict[int, int] = id_maps["tx_id_map"]  # real txId -> idx
        self.addr_map: Dict[str, int] = id_maps["addr_map"]  # address -> idx
        self.idx_to_addr: Dict[int, str] = {v: k for k, v in self.addr_map.items()}

        with open(self.data_dir / "scalers.pkl", "rb") as f:
            scalers = pickle.load(f)
        self.tx_scaler = scalers["tx_scaler"]
        self.actor_scaler = scalers["actor_scaler"]

        self.n_tx = self.tx_data.x.shape[0]
        self.n_wallets = self.actor_data.x.shape[0]

        # Directed money-flow adjacency: forward = downstream, reverse = upstream.
        self._tx_fwd_indptr, self._tx_fwd_dst = _build_csr(self.tx_data.edge_index, self.n_tx)
        rev_edge_index = self.tx_data.edge_index[[1, 0]]
        self._tx_rev_indptr, self._tx_rev_dst = _build_csr(rev_edge_index, self.n_tx)

        # Bidirectional wallet-wallet adjacency (AddrAddr) for proximity queries.
        self._wallet_indptr, self._wallet_dst = _build_csr(self.actor_data.edge_index_bi, self.n_wallets)

        # Lazily-loaded score caches (populated by agent1_detection/build_score_cache.py).
        self._tx_scores: Optional[Dict[int, float]] = None
        self._wallet_scores: Optional[Dict[int, float]] = None

    # ---- id resolution ----

    def resolve_tx_idx(self, tx_ref: str) -> int:
        """Accepts 'node_<idx>' (what agent1_detection/wrapper.py emits today) or a real txId."""
        if tx_ref.startswith("node_"):
            idx = int(tx_ref[len("node_") :])
        else:
            try:
                idx = self.tx_id_map[int(tx_ref)]
            except (KeyError, ValueError) as e:
                raise ValueError(f"Unrecognised transaction id: {tx_ref!r}") from e
        if not (0 <= idx < self.n_tx):
            raise ValueError(f"Transaction index {idx} out of range for tx_ref={tx_ref!r}")
        return idx

    def tx_node_id(self, idx: int) -> str:
        """Canonical string form — matches Agent 1's InvestigationSummary.transaction_id."""
        return f"node_{idx}"

    def resolve_wallet_idx(self, address: str) -> int:
        try:
            return self.addr_map[address]
        except KeyError as e:
            raise ValueError(f"Unknown wallet address: {address!r}") from e

    # ---- labels / timesteps ----

    def tx_timestep(self, idx: int) -> Optional[int]:
        return int(self.tx_data.time_step[idx].item())

    def tx_label(self, idx: int) -> str:
        return LABEL_NAMES[int(self.tx_data.y[idx].item())]

    def wallet_label(self, idx: int) -> str:
        return LABEL_NAMES[int(self.actor_data.y[idx].item())]

    def wallet_timestep(self, idx: int) -> Optional[int]:
        return int(self.actor_data.time_step[idx].item())

    def is_low_reliability(self, timestep: Optional[int]) -> bool:
        return timestep is not None and timestep >= POST_SHIFT_TIMESTEP

    # ---- cross-links ----

    def linked_wallets(self, tx_idx: int) -> List[int]:
        return self.tx_to_wallets.get(tx_idx, [])

    def linked_txs(self, wallet_idx: int) -> List[int]:
        return self.wallet_to_txs.get(wallet_idx, [])

    # ---- neighbors (CSR slice — O(degree), no python loop) ----

    def tx_downstream(self, idx: int) -> List[int]:
        s, e = self._tx_fwd_indptr[idx], self._tx_fwd_indptr[idx + 1]
        return self._tx_fwd_dst[s:e].tolist()

    def tx_upstream(self, idx: int) -> List[int]:
        s, e = self._tx_rev_indptr[idx], self._tx_rev_indptr[idx + 1]
        return self._tx_rev_dst[s:e].tolist()

    def wallet_neighbors(self, idx: int) -> List[int]:
        s, e = self._wallet_indptr[idx], self._wallet_indptr[idx + 1]
        return self._wallet_dst[s:e].tolist()

    # ---- scores (Agent 1 tx scores exist today; wallet scores land once the
    #      Actor GNN is trained) ----

    def tx_score(self, idx: int) -> Optional[float]:
        if self._tx_scores is None:
            self._tx_scores = self._load_score_cache("tx_scores.json")
        return self._tx_scores.get(idx)

    def wallet_score(self, idx: int) -> Optional[float]:
        if self._wallet_scores is None:
            self._wallet_scores = self._load_score_cache("wallet_scores.json")
        return self._wallet_scores.get(idx)

    def _load_score_cache(self, filename: str) -> Dict[int, float]:
        path = self.data_dir / filename
        if not path.exists():
            return {}
        with open(path) as f:
            raw = json.load(f)
        return {int(k): float(v) for k, v in raw.items()}


_shared_store: Optional[GraphStore] = None


def get_graph_store() -> GraphStore:
    """Module-level singleton — loaded once, shared by every tool call."""
    global _shared_store
    if _shared_store is None:
        _shared_store = GraphStore()
    return _shared_store
