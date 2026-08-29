from agent2_investigation.reasoner import _graph_evidence_assessment
from agent2_investigation.schemas import InvestigationSummary


def _inv(score=0.2, evidence=None):
    return InvestigationSummary(
        transaction_id="tx", suspicion_score=score, confidence="low",
        graph_evidence=evidence or [],
    )


def _item(tool, observation):
    return {"step": 1, "tool": tool, "arguments": {}, "observation": observation}


def test_wallet_score_at_threshold_overrides_without_second_signal():
    result = _graph_evidence_assessment(_inv(evidence=[
        _item("expand_counterparties", {
            "linked_wallets": [{"address": "w1", "illicit_score": 0.90}],
        })
    ]))
    assert result["eligible"] is True


def test_wallet_below_threshold_does_not_override_even_with_flow():
    result = _graph_evidence_assessment(_inv(evidence=[
        _item("expand_counterparties", {
            "linked_wallets": [{"address": "w1", "illicit_score": 0.89}],
        }),
        _item("trace_flow", {"k_hops": 2, "wallets_encountered": []}),
    ]))
    assert result["eligible"] is False
    assert result["flow_strength"] == 1.0


def test_structural_route_is_disabled():
    result = _graph_evidence_assessment(_inv(evidence=[
        _item("trace_flow", {
            "k_hops": 2,
            "wallets_encountered": [
                {"address": "w1", "illicit_score": 0.80},
                {"address": "w2", "illicit_score": 0.76},
            ],
        }),
    ]))
    assert result["structural_route"] is False
    assert result["eligible"] is False


def test_high_root_uses_same_point_nine_threshold():
    result = _graph_evidence_assessment(_inv(score=0.8, evidence=[
        _item("wallet_history", {
            "address": "w1", "illicit_score": 0.95, "n_linked_transactions": 10,
        }),
    ]))
    assert result["wallet_threshold"] == 0.90
    assert result["eligible"] is True


def test_wallet_history_reads_real_nested_activity_schema():
    result = _graph_evidence_assessment(_inv(evidence=[
        _item("wallet_history", {
            "address": "w1", "illicit_score": 0.99,
            "activity": {"n_linked_transactions": 8},
        }),
    ]))
    assert result["history_strength"] == 1.0
    assert result["eligible"] is True


def test_ground_truth_proximity_fields_are_ignored():
    result = _graph_evidence_assessment(_inv(evidence=[
        _item("cluster_membership", {
            "true_label": "illicit", "proximity_signal": "known_illicit",
            "neighbor_illicit_fraction": 1.0,
        }),
    ]))
    assert result["max_wallet_illicit"] is None
    assert result["eligible"] is False
