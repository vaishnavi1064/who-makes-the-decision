"""
Offline mechanism test for evaluation/synthetic/synthetic_overlay.py — ZERO Ollama, NO real graph store.

Uses the project's injection harness (SequenceController + FakeRetriever + a stub
reason_fn) exactly like agent2_investigation/tests/test_investigator.py, so the whole ReActInvestigator
path runs deterministically without any LLM. Verifies the two Stage-2 requirements:
  1. expand(root) surfaces BOTH the downstream next hop AND linked wallets, and the
     planted graph is traversable hop->hop to a DEEP node.
  2. A non-planted (real-form) id delegates to the real agent1_detection.tools function, exercised
     against a STUB store (offline; the 900 MB store is never loaded).
"""
from __future__ import annotations

import pytest

from agent1_detection.schemas import CounterpartiesResult
from agent2_investigation.investigator import InvestigatorConfig, ReActInvestigator
from agent2_investigation.schemas import (
    ComplianceAssessment,
    InvestigationSummary,
    RetrievedClause,
)
from evaluation.synthetic.synthetic_typologies import build_benchmark
from evaluation.synthetic.synthetic_overlay import build_overlay


# ── injection-harness doubles (mirror agent2_investigation/tests/test_investigator.py) ──────

class SequenceController:
    def __init__(self, decisions): self.decisions = iter(decisions)
    def decide(self, system_prompt, user_prompt):
        assert "true_label" not in user_prompt          # gold-isolation guard
        return next(self.decisions)


class FakeRetriever:
    def search(self, query, k, use_mmr=True):
        return [RetrievedClause(source="FATF [query: agent_search]", document="fatf.pdf",
                                page=1, text="Institutions shall examine unusual transaction patterns.",
                                score=0.9)]


def stub_reason(inv, clauses, **kwargs):
    assert "true_label" not in (inv.notes or "")        # graph evidence must be sanitized
    return ComplianceAssessment(
        transaction_id=inv.transaction_id,
        verdict="violation_likely" if clauses else "insufficient_evidence",
        confidence=0.9 if clauses else 0.0, citations=[],
        reasoning="stub", retrieved_clauses_used=clauses, retrieval_metadata={})


class StubStore:
    """Minimal GraphStore double: enough for real expand_counterparties, offline."""
    def __init__(self): self.calls = []
    def resolve_tx_idx(self, tx_id): self.calls.append(tx_id); return 0
    def tx_upstream(self, idx): return []
    def tx_downstream(self, idx): return []
    def linked_wallets(self, idx): return []
    def tx_node_id(self, idx): return "node_999"
    def tx_timestep(self, idx): return 10
    def tx_label(self, idx): return "unknown"
    def tx_score(self, idx): return 0.1
    def is_low_reliability(self, ts): return False


# ── requirement 1a: expand(root) surfaces BOTH next-hop tx AND wallet ─────────

def test_expand_root_surfaces_next_hop_and_wallet():
    graph, cases = build_benchmark()
    overlay = build_overlay(graph)
    for typ in ("peel_chain", "layering"):
        case = next(c for c in cases if c.typology == typ)
        res = overlay["expand_counterparties"](tx_id=case.root_id)
        assert isinstance(res, CounterpartiesResult)
        assert res.downstream_transactions, f"{typ}: expand(root) shows no next hop"
        assert res.linked_wallets, f"{typ}: expand(root) shows no linked wallet"


# ── requirement 1b: multi-hop traversal reaches a DEEP planted node ───────────

def test_multihop_traversal_reaches_deep_node():
    graph, cases = build_benchmark()
    overlay = build_overlay(graph)
    peel = next(c for c in cases if c.typology == "peel_chain")
    deep_node = peel.planted_tx_ids[-1]           # last hop of the chain
    # walk hop -> hop purely through overlay.expand output
    current, seen, guard = peel.root_id, [], 0
    while guard < 20:
        guard += 1
        res = overlay["expand_counterparties"](tx_id=current)
        seen.append(current)
        if not res.downstream_transactions:
            break
        current = res.downstream_transactions[0].transaction_id
    assert deep_node in seen, f"did not reach deep node {deep_node}; visited {seen}"
    assert len(seen) >= 3, "traversal too shallow"
    # and trace_flow reaches it in one call
    tr = overlay["trace_flow"](tx_id=peel.root_id, k_hops=3, direction="downstream")
    reached = {t.transaction_id for h in tr.hops for t in h.transactions}
    assert tr.max_illicit_score_encountered is not None and tr.max_illicit_score_encountered >= 0.9


# ── requirement 2: delegation to real tools via a STUB store (offline) ────────

def test_delegation_to_real_tool_with_stub_store():
    graph, _ = build_benchmark()
    stub = StubStore()
    overlay = build_overlay(graph, real_store=stub)
    # planted id must NOT hit the stub
    overlay["expand_counterparties"](tx_id="node_SYN_peel0_h0")
    assert stub.calls == [], "planted id wrongly delegated to the real store"
    # real-form id delegates to real agent1_detection.tools.expand_counterparties(store=stub)
    res = overlay["expand_counterparties"](tx_id="node_999")
    assert isinstance(res, CounterpartiesResult)
    assert res.transaction_id == "node_999"
    assert stub.calls == ["node_999"], "delegation did not reach the real tool with the stub store"


# ── full ReActInvestigator path, ZERO Ollama (overlay + chaining + sanitize) ──

def test_investigator_runs_over_overlay_no_ollama():
    graph, cases = build_benchmark()
    overlay = build_overlay(graph)
    peel = next(c for c in cases if c.typology == "peel_chain")
    root = peel.root_id
    first_wallet = graph.tx_wallets[root][0]      # surfaced by expand(root) -> discoverable

    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {}, "thought": "map root", "confidence": 0.2},
        {"action": "wallet_history", "arguments": {"address": first_wallet},
         "thought": "inspect surfaced wallet", "confidence": 0.5},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to layered rapid movement?", "k": 3},
         "thought": "ground in law", "confidence": 0.7},
        {"action": "finish", "arguments": {}, "thought": "done", "confidence": 0.9},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller, graph_tools=overlay,
        config=InvestigatorConfig(max_steps=6, max_tool_calls=5), reason_fn=stub_reason,
    )
    summary = InvestigationSummary(
        transaction_id=root, suspicion_score=0.2, confidence="low", timestep=10,
        patterns=[], transaction_features={"illicit_score": 0.2, "timestep": 10}, notes=None,
    )
    result = investigator.investigate(summary)

    tools = result.trace.unique_tools_used
    assert "expand_counterparties" in tools
    assert "wallet_history" in tools, "wallet chaining failed (synthetic wallet not discovered)"
    # wallet_history step must have executed OK (proves discovered_wallets accepted the synthetic addr)
    wh = next(s for s in result.trace.steps if s.tool == "wallet_history")
    assert wh.status == "ok"
    # gold isolation: true_label never leaks into the serialized trace
    assert "true_label" not in str(result.trace.model_dump())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
