"""
P3 — Synthetic typology generators (Stage 1)
============================================
Pure data. NO Ollama, NO graph store. Emits gold-labeled synthetic laundering
subgraphs as a SyntheticGraph (the overlay in Stage 2 serves Pydantic tool
results by traversing this), plus a separate gold registry (list[PlantedCase]).

Elliptic is a TRANSACTION DAG: nodes = transactions, edges = fund flow. Patterns
are directed tx→tx chains, never wallet→wallet. Elliptic features are anonymized —
there is NO amount field — so pattern signal is expressed via:
  - illicit_score gradient on linked wallets (GT-illicit counterparties, mirroring
    data/hard_cases.json: low-score root tx + high-score GT-illicit linked wallets),
  - fan-out / fan-in structure,
  - timestep clustering,
NOT dollars.

Gold isolation:
  - synthetic tx ids are namespaced `node_SYN_*` (real ids are `node_<int>`),
    wallets `SYNW_*` (real are base58) — cannot collide.
  - the illicit gold is by construction, kept ONLY in PlantedCase; never derived
    from tool output (and true_label is stripped by the investigator's _sanitize).
  - planted tx carry true_label="unknown" (we make no tx-level gold claim); planted
    wallets carry true_label="illicit" (the GT-illicit counterparties under test).

Honesty note (surfaced in docs/results.md): the STRUCTURING typology is a weaker proxy
than peel/layering — its canonical "many deposits just below a reporting threshold"
is dollar-based and inexpressible in Elliptic, so it is proxied by sibling count +
shared-timestep + repeated-wallet reuse. Peel and layering map more faithfully.
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

TX_PREFIX = "node_SYN"
WALLET_PREFIX = "SYNW"
TYPOLOGIES = ("peel_chain", "layering", "structuring")

LabelStr = str  # "illicit" | "licit" | "unknown" (validated against agent1_detection.schemas in tests)


@dataclass
class SyntheticGraph:
    """Minimal graph the Stage-2 overlay traverses like agent1_detection.tools traverse the real store."""
    tx: Dict[str, Dict] = field(default_factory=dict)              # tx_id -> {timestep, illicit_score, true_label}
    wallets: Dict[str, Dict] = field(default_factory=dict)         # addr  -> {timestep, illicit_score, true_label}
    tx_downstream: Dict[str, List[str]] = field(default_factory=dict)
    tx_upstream: Dict[str, List[str]] = field(default_factory=dict)
    tx_wallets: Dict[str, List[str]] = field(default_factory=dict)  # tx_id -> [addr]
    wallet_txs: Dict[str, List[str]] = field(default_factory=dict)  # addr  -> [tx_id]
    wallet_neighbors: Dict[str, List[str]] = field(default_factory=dict)

    def is_planted_tx(self, tx_id: str) -> bool:
        return tx_id in self.tx

    def is_planted_wallet(self, address: str) -> bool:
        return address in self.wallets

    def finalize(self) -> "SyntheticGraph":
        """Derive upstream (reverse of downstream) and wallet_txs (reverse of tx_wallets)."""
        up: Dict[str, List[str]] = {t: [] for t in self.tx}
        for src, dsts in self.tx_downstream.items():
            for d in dsts:
                up.setdefault(d, [])
                if src not in up[d]:
                    up[d].append(src)
        self.tx_upstream = up
        w_txs: Dict[str, List[str]] = {w: [] for w in self.wallets}
        for t, addrs in self.tx_wallets.items():
            for a in addrs:
                w_txs.setdefault(a, [])
                if t not in w_txs[a]:
                    w_txs[a].append(t)
        self.wallet_txs = w_txs
        return self


@dataclass
class PlantedCase:
    root_id: str
    typology: str
    variation: Dict
    planted_tx_ids: List[str]
    planted_wallet_ids: List[str]
    expected_signal: str
    gold_label: str = "illicit"   # by construction


def _add_tx(g: SyntheticGraph, tx_id: str, timestep: int, score: float, label: str = "unknown"):
    g.tx[tx_id] = {"timestep": timestep, "illicit_score": round(score, 4), "true_label": label}
    g.tx_downstream.setdefault(tx_id, [])
    g.tx_wallets.setdefault(tx_id, [])


def _add_wallet(g: SyntheticGraph, addr: str, timestep: int, score: float, label: str = "illicit"):
    g.wallets[addr] = {"timestep": timestep, "illicit_score": round(score, 4), "true_label": label}


def _link_tx(g: SyntheticGraph, src: str, dst: str):
    g.tx_downstream[src].append(dst)


def _link_wallet(g: SyntheticGraph, tx_id: str, addr: str):
    g.tx_wallets[tx_id].append(addr)


# ── peel chain ────────────────────────────────────────────────────────────────

def _gen_peel(i: int, t0: int) -> Tuple[SyntheticGraph, PlantedCase]:
    g = SyntheticGraph()
    L = 4 + (i % 4)                              # chain length 4..7 (within-typology variation)
    chain = [f"{TX_PREFIX}_peel{i}_h{j}" for j in range(L)]
    wallets = [f"{WALLET_PREFIX}_peel{i}_{j}" for j in range(L)]
    for j, tx_id in enumerate(chain):
        ts = t0 + (0 if j < L / 2 else 1)         # tight 2-timestep window
        _add_tx(g, tx_id, ts, 0.2 + 0.05 * j)     # low-scored txs (root ~0.2)
    for j in range(L - 1):
        _link_tx(g, chain[j], chain[j + 1])       # directed downstream chain
    for j, w in enumerate(wallets):               # monotone illicit_score gradient 0.60 -> 0.99
        frac = j / (L - 1)
        _add_wallet(g, w, g.tx[chain[j]]["timestep"], 0.60 + 0.39 * frac, "illicit")
        _link_wallet(g, chain[j], w)              # peel: each hop sheds to a wallet (root h0 sheds w0)
    for w in wallets:
        g.wallet_neighbors[w] = [x for x in wallets if x != w]
    case = PlantedCase(
        root_id=chain[0], typology="peel_chain",
        variation={"chain_length": L},
        planted_tx_ids=chain, planted_wallet_ids=wallets,
        expected_signal=(f"directed downstream chain len {L}; peel-wallet illicit_score "
                         f"gradient 0.60->0.99; timesteps {t0}-{t0+1}"),
    )
    return g.finalize(), case


# ── layering ──────────────────────────────────────────────────────────────────

def _gen_layering(i: int, t0: int) -> Tuple[SyntheticGraph, PlantedCase]:
    g = SyntheticGraph()
    K = 4 + (i % 5)                               # fan-out 4..8
    root = f"{TX_PREFIX}_layer{i}_h0"
    collector = f"{TX_PREFIX}_layer{i}_collector"
    mids = [f"{TX_PREFIX}_layer{i}_m{k}" for k in range(K)]
    _add_tx(g, root, t0, 0.2)
    _add_tx(g, collector, t0, 0.5)
    for m in mids:
        _add_tx(g, m, t0, 0.45)
        _link_tx(g, root, m)                      # fan-out
        _link_tx(g, m, collector)                 # fan-in (reconvergence)
    root_w = f"{WALLET_PREFIX}_layer{i}_root"
    _add_wallet(g, root_w, t0, 0.80, "illicit")
    _link_wallet(g, root, root_w)                 # root surfaces a wallet (chaining precondition)
    mid_ws = []
    for k, m in enumerate(mids):
        w = f"{WALLET_PREFIX}_layer{i}_m{k}"
        _add_wallet(g, w, t0, 0.70 + 0.02 * k, "illicit")
        _link_wallet(g, m, w)
        mid_ws.append(w)
    all_w = [root_w] + mid_ws
    for w in all_w:
        g.wallet_neighbors[w] = [x for x in all_w if x != w]
    case = PlantedCase(
        root_id=root, typology="layering",
        variation={"fan_out": K},
        planted_tx_ids=[root, collector] + mids,
        planted_wallet_ids=all_w,
        expected_signal=(f"fan-out {K} then fan-in to 1 collector; wallet illicit_score "
                         f"0.70-0.80; single timestep {t0}"),
    )
    return g.finalize(), case


# ── structuring (WEAKER PROXY — no amount field) ──────────────────────────────

def _gen_structuring(i: int, t0: int) -> Tuple[SyntheticGraph, PlantedCase]:
    g = SyntheticGraph()
    N = 6 + 2 * (i % 4)                           # sibling count 6,8,10,12
    src = f"{TX_PREFIX}_struct{i}_h0"
    sibs = [f"{TX_PREFIX}_struct{i}_s{k}" for k in range(N)]
    _add_tx(g, src, t0, 0.2)
    for s in sibs:
        _add_tx(g, s, t0, 0.45)                   # uniform mid score, SAME timestep (structuring signature)
        _link_tx(g, src, s)
    rw = [f"{WALLET_PREFIX}_struct{i}_r0", f"{WALLET_PREFIX}_struct{i}_r1"]  # repeated wallets
    for w in rw:
        _add_wallet(g, w, t0, 0.70, "illicit")
    _link_wallet(g, src, rw[0])                    # root surfaces a repeated wallet
    for k, s in enumerate(sibs):
        _link_wallet(g, s, rw[k % 2])              # each sibling reuses one of the 2 wallets
    for w in rw:
        g.wallet_neighbors[w] = [x for x in rw if x != w]
    case = PlantedCase(
        root_id=src, typology="structuring",
        variation={"n_siblings": N},
        planted_tx_ids=[src] + sibs,
        planted_wallet_ids=rw,
        expected_signal=(f"{N} same-timestep sibling txs from one source; 2 repeated illicit "
                         f"wallets reused across siblings; timestep {t0} (WEAKER PROXY: no amount field)"),
    )
    return g.finalize(), case


_GENERATORS = {"peel_chain": _gen_peel, "layering": _gen_layering, "structuring": _gen_structuring}


def _merge_into(dst: SyntheticGraph, src: SyntheticGraph) -> None:
    dst.tx.update(src.tx)
    dst.wallets.update(src.wallets)
    dst.tx_downstream.update(src.tx_downstream)
    dst.tx_upstream.update(src.tx_upstream)
    dst.tx_wallets.update(src.tx_wallets)
    dst.wallet_txs.update(src.wallet_txs)
    dst.wallet_neighbors.update(src.wallet_neighbors)


def build_benchmark(seed: int = 42, n_per: int = 10) -> Tuple[SyntheticGraph, List[PlantedCase]]:
    """n_per planted cases per typology (default 10 -> 30 roots), deterministic."""
    rng = random.Random(seed)
    graph = SyntheticGraph()
    cases: List[PlantedCase] = []
    for typ in TYPOLOGIES:
        gen = _GENERATORS[typ]
        for i in range(n_per):
            t0 = 5 + rng.randint(0, 30)           # pre-shift (< 43), deterministic per seed
            frag, case = gen(i, t0)
            _merge_into(graph, frag)
            cases.append(case)
    return graph, cases


def _print_summary(graph: SyntheticGraph, cases: List[PlantedCase]) -> None:
    from collections import Counter
    by = Counter(c.typology for c in cases)
    print(f"synthetic benchmark: {len(cases)} planted roots  "
          f"({dict(by)})")
    print(f"  graph nodes: {len(graph.tx)} tx, {len(graph.wallets)} wallets")
    for typ in TYPOLOGIES:
        ex = next(c for c in cases if c.typology == typ)
        print(f"\n  [{typ}] example root {ex.root_id}  variation={ex.variation}")
        print(f"    planted: {len(ex.planted_tx_ids)} tx, {len(ex.planted_wallet_ids)} wallets, gold={ex.gold_label}")
        print(f"    signal : {ex.expected_signal}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-per", type=int, default=10)
    args = ap.parse_args()
    g, cs = build_benchmark(seed=args.seed, n_per=args.n_per)
    _print_summary(g, cs)
