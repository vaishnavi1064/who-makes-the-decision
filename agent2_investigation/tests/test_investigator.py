from __future__ import annotations

from agent2_investigation.investigator import InvestigatorConfig, ReActInvestigator
from agent2_investigation.schemas import (
    ComplianceAssessment,
    InvestigationSummary,
    RegulationCitation,
    RetrievedClause,
)


class SequenceController:
    def __init__(self, decisions):
        self.decisions = iter(decisions)

    def decide(self, system_prompt, user_prompt):
        assert "true_label" not in user_prompt
        return next(self.decisions)


class FakeRetriever:
    def search(self, query, k, use_mmr=True):
        assert len(query) >= 12
        return [RetrievedClause(
            source="FATF [query: agent_search]",
            document="fatf.pdf",
            page=1,
            text="Institutions shall examine unusual transaction patterns.",
            score=0.9,
        )]


def summary(score=0.9):
    return InvestigationSummary(
        transaction_id="node_1",
        suspicion_score=score,
        confidence="high",
        timestep=10,
        transaction_features={"amount": 50, "true_label": "illicit"},
    )


def grounded_reason(inv, clauses, **kwargs):
    assert "true_label" not in inv.transaction_features
    assert "true_label" not in (inv.notes or "")
    citations = []
    if clauses:
        citations = [RegulationCitation(
            regulation="FATF",
            document="fatf.pdf",
            quoted_clause="Institutions shall examine unusual transaction patterns.",
            why_it_applies="Observed rapid movement requires examination.",
            matched_patterns=["agent_search"],
            faithfulness_verified=True,
            faithfulness_method="exact",
        )]
    return ComplianceAssessment(
        transaction_id=inv.transaction_id,
        verdict="violation_likely" if clauses else "insufficient_evidence",
        confidence=0.9 if clauses else 0.0,
        citations=citations,
        reasoning="Grounded test assessment.",
        retrieved_clauses_used=clauses,
        retrieval_metadata=kwargs.get("retrieval_metadata", {}),
    )


def test_multistep_investigation_emits_trace_and_route():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover adjacent activity and linked wallets.", "confidence": 0.2},
        {"action": "wallet_history", "arguments": {"address": "wallet-a"},
         "thought": "Inspect the discovered wallet's history.", "confidence": 0.5},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to rapid fund movement?", "k": 5},
         "thought": "Find law matching the observed rapid movement.", "confidence": 0.7},
        {"action": "finish", "arguments": {},
         "thought": "Graph and legal evidence are sufficient.", "confidence": 0.9},
    ])
    graph_tools = {
        "expand_counterparties": lambda tx_id: {
            "transaction_id": tx_id,
            "linked_wallets": [{"address": "wallet-a", "true_label": "illicit"}],
        },
        "wallet_history": lambda address: {
            "address": address, "illicit_score": 0.8, "true_label": "illicit"
        },
        "trace_flow": lambda **kwargs: {},
        "cluster_membership": lambda **kwargs: {},
    }
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller, graph_tools=graph_tools,
        config=InvestigatorConfig(max_steps=6, max_tool_calls=5),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary())

    assert result.trace.stop_reason == "policy_confident"
    assert result.trace.tool_calls_used == 3
    assert [step.tool for step in result.trace.steps] == [
        "expand_counterparties", "wallet_history", "search_regulations", "finish"
    ]
    assert "true_label" not in str(result.trace.model_dump())
    assert result.disposition == "sar"
    assert result.router_decision["path"] == "A"
    assert "[query: agent_regulation_search]" in (
        result.assessment.retrieved_clauses_used[0].source
    )


def test_budget_reserves_last_call_for_regulatory_grounding():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Inspect counterparties.", "confidence": 0.2},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {"transaction_id": tx_id},
            "wallet_history": lambda **kwargs: {},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(max_steps=3, max_tool_calls=1),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary())

    assert result.trace.stop_reason == "tool_budget_exhausted"
    assert result.trace.tool_calls_used == 1
    assert result.trace.steps[0].tool == "search_regulations"
    assert result.assessment.verdict == "violation_likely"
    assert result.disposition == "sar"


def test_tx_id_alias_is_accepted_for_followup_expansion():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {"tx_id": "node_71"},
         "thought": "Inspect the downstream transaction.", "confidence": 0.3},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to rapid fund movement?", "k": 2},
         "thought": "Ground the observed activity in law.", "confidence": 0.7},
    ])
    calls = []
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: calls.append(tx_id) or {"transaction_id": tx_id},
            "wallet_history": lambda **kwargs: {},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(max_steps=2, max_tool_calls=2),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.2))

    assert calls == ["node_71"]
    assert result.trace.tool_calls_used == 2


def test_final_controller_step_is_reserved_for_law_after_repeated_proposal():
    repeated = {
        "action": "expand_counterparties", "arguments": {"tx_id": "node_71"},
        "thought": "Inspect the same downstream transaction.", "confidence": 0.3,
    }
    controller = SequenceController([repeated, repeated, repeated])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {"transaction_id": tx_id},
            "wallet_history": lambda **kwargs: {},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(max_steps=3, max_tool_calls=5),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary())

    assert result.trace.steps[-1].tool == "search_regulations"
    assert result.trace.steps[-1].status == "ok"
    assert result.trace.tool_calls_used == 3
    assert "trace_flow" in result.trace.unique_tools_used


def test_high_risk_case_cannot_finish_after_shallow_expansion():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover linked wallets.", "confidence": 0.2},
        {"action": "finish", "arguments": {},
         "thought": "The first hop looks sufficient.", "confidence": 0.95},
        {"action": "finish", "arguments": {},
         "thought": "The wallet evidence is sufficient.", "confidence": 0.95},
        {"action": "finish", "arguments": {},
         "thought": "Graph and law evidence are sufficient.", "confidence": 0.95},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [{"address": "wallet-risky", "illicit_score": 0.91}],
            },
            "wallet_history": lambda address: {"address": address, "illicit_score": 0.91},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.9))

    assert [step.tool for step in result.trace.steps] == [
        "expand_counterparties", "wallet_history", "search_regulations", "finish"
    ]
    assert result.trace.stop_reason == "policy_confident"
    react = result.assessment.retrieval_metadata["react"]
    assert react["depth_required"] is True
    assert react["depth_complete"] is True
    assert react["shallow_stop"] is False


def test_risky_discovered_wallet_triggers_depth_for_low_score_transaction():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover linked wallets.", "confidence": 0.2},
        {"action": "finish", "arguments": {},
         "thought": "Stop after expansion.", "confidence": 0.95},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to this wallet risk?", "k": 2},
         "thought": "Ground the wallet evidence.", "confidence": 0.8},
        {"action": "finish", "arguments": {},
         "thought": "Evidence is complete.", "confidence": 0.95},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [{"address": "wallet-a", "illicit_score": 0.85}],
            },
            "wallet_history": lambda address: {"address": address, "illicit_score": 0.85},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(observation_char_limit=50),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.2))

    assert result.trace.steps[1].tool == "wallet_history"
    assert result.assessment.retrieval_metadata["react"]["depth_required"] is True


def test_repeated_expansion_is_redirected_to_highest_risk_wallet():
    repeated = {"action": "expand_counterparties", "arguments": {},
                "thought": "Expand another time.", "confidence": 0.3}
    controller = SequenceController([
        repeated, repeated,
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to the observed graph risk?", "k": 2},
         "thought": "Search relevant law.", "confidence": 0.8},
        {"action": "finish", "arguments": {},
         "thought": "Evidence is complete.", "confidence": 0.95},
    ])
    wallet_calls = []
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [
                    {"address": "wallet-low", "illicit_score": 0.2},
                    {"address": "wallet-high", "illicit_score": 0.9},
                ],
            },
            "wallet_history": lambda address: wallet_calls.append(address) or {"address": address},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(max_counterparty_expansions=1),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.9))

    assert wallet_calls == ["wallet-high"]
    assert [step.tool for step in result.trace.steps].count("expand_counterparties") == 1
    assert result.trace.stop_reason == "policy_confident"


def test_cluster_membership_alone_does_not_complete_depth_requirement():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover linked wallets.", "confidence": 0.2},
        {"action": "cluster_membership", "arguments": {"address": "wallet-a"},
         "thought": "Check network proximity.", "confidence": 0.5},
        {"action": "finish", "arguments": {},
         "thought": "The cluster evidence is sufficient.", "confidence": 0.95},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to the observed wallet history?", "k": 2},
         "thought": "Search relevant law.", "confidence": 0.8},
        {"action": "finish", "arguments": {},
         "thought": "Evidence is complete.", "confidence": 0.95},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [{"address": "wallet-a", "illicit_score": 0.8}],
            },
            "wallet_history": lambda address: {"address": address},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda address: {"address": address, "proximity_signal": "high_proximity"},
        },
        config=InvestigatorConfig(max_steps=7, max_tool_calls=6),
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.9))

    tools = [step.tool for step in result.trace.steps]
    assert tools[:3] == ["expand_counterparties", "cluster_membership", "wallet_history"]
    assert result.assessment.retrieval_metadata["react"]["depth_complete"] is True


def test_low_risk_case_can_finish_without_deep_tool():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Check the first hop.", "confidence": 0.3},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to this low risk transaction?", "k": 2},
         "thought": "Search relevant law.", "confidence": 0.8},
        {"action": "finish", "arguments": {},
         "thought": "No deeper risk signal was found.", "confidence": 0.95},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {"transaction_id": tx_id},
            "wallet_history": lambda **kwargs: {},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.2))

    assert result.trace.stop_reason == "policy_confident"
    assert not ({"wallet_history", "trace_flow"} & set(result.trace.unique_tools_used))
    assert result.assessment.retrieval_metadata["react"]["depth_required"] is False


def test_controller_failure_falls_back_to_depth_and_law():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover linked wallets.", "confidence": 0.2},
        # The sequence is then exhausted, simulating malformed/no controller output.
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [{"address": "wallet-a", "illicit_score": 0.6}],
            },
            "wallet_history": lambda address: {"address": address, "illicit_score": 0.6},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        reason_fn=grounded_reason,
    )

    result = investigator.investigate(summary(score=0.2))

    assert [step.tool for step in result.trace.steps[:3]] == [
        "expand_counterparties", "wallet_history", "search_regulations"
    ]
    react = result.assessment.retrieval_metadata["react"]
    assert react["depth_required"] is True
    assert react["depth_complete"] is True
    assert react["shallow_stop"] is False


def test_low_confidence_case_with_wallet_path_requires_depth_below_score_threshold():
    controller = SequenceController([
        {"action": "expand_counterparties", "arguments": {},
         "thought": "Discover linked wallets.", "confidence": 0.2},
        {"action": "finish", "arguments": {},
         "thought": "The low scores look sufficient.", "confidence": 0.95},
        {"action": "search_regulations",
         "arguments": {"query": "What law applies to this wallet activity?", "k": 2},
         "thought": "Search relevant law.", "confidence": 0.8},
        {"action": "finish", "arguments": {},
         "thought": "Evidence is complete.", "confidence": 0.95},
    ])
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=controller,
        graph_tools={
            "expand_counterparties": lambda tx_id: {
                "transaction_id": tx_id,
                "linked_wallets": [{"address": "wallet-low", "illicit_score": 0.1}],
            },
            "wallet_history": lambda address: {"address": address, "illicit_score": 0.1},
            "trace_flow": lambda **kwargs: {},
            "cluster_membership": lambda **kwargs: {},
        },
        config=InvestigatorConfig(observation_char_limit=50),
        reason_fn=grounded_reason,
    )
    inv = summary(score=0.2).model_copy(update={"confidence": "low"})

    result = investigator.investigate(inv)

    assert result.trace.steps[1].tool == "wallet_history"
    assert result.assessment.retrieval_metadata["react"]["depth_complete"] is True


def test_single_pass_ablation_has_zero_tool_calls():
    investigator = ReActInvestigator(
        retriever=FakeRetriever(), controller=SequenceController([]),
        graph_tools={}, reason_fn=grounded_reason,
    )
    assessment = grounded_reason(
        summary(score=0.2).model_copy(update={"transaction_features": {"amount": 50}}),
        [],
    )

    result = investigator.baseline_result(summary(score=0.2), assessment)

    assert result.trace.mode == "single_pass"
    assert result.trace.stop_reason == "single_pass_baseline"
    assert result.trace.tool_calls_used == 0
    assert result.disposition == "clear"
