"""Offline unit tests for evaluation/synthetic/synthetic_typologies.py — NO Ollama, NO graph store."""
import re

import pytest

from agent1_detection.schemas import TxRef, WalletRef  # prove emitted data builds valid Pydantic
from evaluation.synthetic.synthetic_typologies import (
    TYPOLOGIES,
    build_benchmark,
)

REAL_TX_RE = re.compile(r"^node_\d+$")     # real Elliptic tx id form
POST_SHIFT = 43


def test_determinism():
    g1, c1 = build_benchmark(seed=42, n_per=10)
    g2, c2 = build_benchmark(seed=42, n_per=10)
    assert g1.tx == g2.tx and g1.wallets == g2.wallets
    assert [c.root_id for c in c1] == [c.root_id for c in c2]


def test_counts_10_per_typology():
    _, cases = build_benchmark(seed=42, n_per=10)
    assert len(cases) == 30
    for typ in TYPOLOGIES:
        assert sum(c.typology == typ for c in cases) == 10


def test_id_isolation_no_real_collision():
    g, cases = build_benchmark()
    for tx_id in g.tx:
        assert tx_id.startswith("node_SYN_"), tx_id
        assert not REAL_TX_RE.match(tx_id), f"collides with real tx id form: {tx_id}"
    for addr in g.wallets:
        assert addr.startswith("SYNW_"), addr
    # gold registry references only planted ids
    for c in cases:
        assert c.root_id in c.planted_tx_ids
        assert all(t in g.tx for t in c.planted_tx_ids)
        assert all(w in g.wallets for w in c.planted_wallet_ids)


def test_gold_by_construction():
    _, cases = build_benchmark()
    for c in cases:
        assert c.gold_label == "illicit"
        assert c.planted_tx_ids and c.planted_wallet_ids


def test_schema_validity_of_emitted_nodes():
    """Every planted tx/wallet must build a valid agent1_detection.schemas model (de-risks Stage 2)."""
    g, _ = build_benchmark()
    for tx_id, a in g.tx.items():
        TxRef(transaction_id=tx_id, timestep=a["timestep"],
              true_label=a["true_label"], illicit_score=a["illicit_score"])
    for addr, a in g.wallets.items():
        WalletRef(address=addr, true_label=a["true_label"], illicit_score=a["illicit_score"])


def test_all_planted_tx_preshift():
    g, _ = build_benchmark()
    for a in g.tx.values():
        assert a["timestep"] < POST_SHIFT


def test_root_surfaces_a_wallet_for_chaining():
    """expand(root) must reveal >=1 wallet address so _wallets_from can enable wallet tools."""
    g, cases = build_benchmark()
    for c in cases:
        assert g.tx_wallets.get(c.root_id), f"{c.root_id} surfaces no wallet -> wallet tools unreachable"


def test_peel_chain_is_directed_path_with_monotone_gradient():
    g, cases = build_benchmark()
    for c in (c for c in cases if c.typology == "peel_chain"):
        chain = c.planted_tx_ids
        for j in range(len(chain) - 1):
            assert chain[j + 1] in g.tx_downstream[chain[j]], "chain not directed"
        scores = [g.wallets[w]["illicit_score"] for w in c.planted_wallet_ids]
        assert scores == sorted(scores), "peel wallet score gradient not monotone"
        assert scores[0] >= 0.60 and scores[-1] >= 0.98
        ts = [g.tx[t]["timestep"] for t in chain]
        assert max(ts) - min(ts) <= 2, "peel not timestep-clustered"


def test_layering_has_fanout_then_fanin():
    g, cases = build_benchmark()
    for c in (c for c in cases if c.typology == "layering"):
        root = c.root_id
        K = c.variation["fan_out"]
        downstream = g.tx_downstream[root]
        assert len(downstream) == K, "root fan-out mismatch"
        collector = next(t for t in c.planted_tx_ids if t.endswith("_collector"))
        for m in downstream:
            assert collector in g.tx_downstream[m], "intermediate does not fan in to collector"
        assert {g.tx[t]["timestep"] for t in c.planted_tx_ids} == {g.tx[root]["timestep"]}


def test_structuring_siblings_share_timestep_and_reuse_wallets():
    g, cases = build_benchmark()
    for c in (c for c in cases if c.typology == "structuring"):
        src = c.root_id
        sibs = g.tx_downstream[src]
        assert len(sibs) == c.variation["n_siblings"]
        assert len({g.tx[s]["timestep"] for s in sibs}) == 1, "siblings not same-timestep"
        # each repeated wallet is reused across >= 2 sibling txs
        for w in c.planted_wallet_ids:
            reusing = [s for s in sibs if w in g.tx_wallets[s]]
            assert len(reusing) >= 2, "structuring wallet not reused across siblings"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
