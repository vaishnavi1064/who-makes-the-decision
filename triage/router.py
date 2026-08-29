"""
Triage Router.

Public API
----------
    decision = route(investigation_summary, compliance_assessment)

Deterministic — no LLM call here. Takes an InvestigationSummary (Agent 1)
and a ComplianceAssessment (Agent 2) as plain parameters (duck-typed; this
module does NOT import agent1_detection/agent2_investigation, so it stays unit-testable with mocks
that only need to expose the same attribute names).

What happens inside route()
----------------------------
  1. Count citations where faithfulness_verified is True.
  2. Decide rule_match via schemas.is_rule_match() — the one place that
     definition lives.
  3. Decide high vs. low suspicion_score against HIGH_SCORE_THRESHOLD.
  4. Cross the two into one of four paths (A/B/C/D) — see schemas.py.
  5. Flag low_reliability if timestep is in the post-shift collapse region.
  6. Log and return a RouterDecision for Agent 3.
"""

from __future__ import annotations

import logging

from .schemas import (
    HIGH_SCORE_THRESHOLD,
    POST_SHIFT_TIMESTEP,
    Path,
    ReportKind,
    RouterDecision,
    is_rule_match,
)

logger = logging.getLogger("triage_router")


# ─────────────────────────────────────────────────────────────────────────────
# Path → (report_kind, needs_report)
# ─────────────────────────────────────────────────────────────────────────────

_PATH_TABLE = {
    Path.A: (ReportKind.full_sar, True),
    Path.B: (ReportKind.gap_alert, True),
    Path.C: (ReportKind.reeval_note, True),
    Path.D: (ReportKind.audit_log_only, False),
}


def route(summary, assessment) -> RouterDecision:
    """
    Route one transaction to a path + report kind.

    Parameters
    ----------
    summary    : InvestigationSummary (or anything duck-typing it) — needs
                 .transaction_id, .suspicion_score, .timestep
    assessment : ComplianceAssessment (or anything duck-typing it) — needs
                 .verdict, .citations (each citation needs
                 .faithfulness_verified, defaulting to True if absent)
    """
    n_verified = sum(
        1 for c in assessment.citations
        if getattr(c, "faithfulness_verified", True)
    )

    match = is_rule_match(assessment.verdict, n_verified)
    high = summary.suspicion_score >= HIGH_SCORE_THRESHOLD

    if high and match:
        path = Path.A
    elif high and not match:
        path = Path.B
    elif not high and match:
        path = Path.C
    else:
        path = Path.D

    low_reliability = (summary.timestep or -1) >= POST_SHIFT_TIMESTEP

    report_kind, needs_report = _PATH_TABLE[path]

    rationale = (
        f"score={summary.suspicion_score:.4f} "
        f"({'>=' if high else '<'} {HIGH_SCORE_THRESHOLD} threshold), "
        f"verdict={assessment.verdict}, "
        f"n_verified_citations={n_verified} "
        f"(rule_match={match}) "
        f"=> path {path.value} -> {report_kind.value}"
        + (" [LOW RELIABILITY: post-shift timestep]" if low_reliability else "")
    )

    logger.info(
        "transaction_id=%s %s", summary.transaction_id, rationale
    )

    return RouterDecision(
        transaction_id=summary.transaction_id,
        path=path,
        report_kind=report_kind,
        needs_report=needs_report,
        low_reliability=low_reliability,
        rule_match=match,
        suspicion_score=summary.suspicion_score,
        verdict=assessment.verdict,
        n_citations=n_verified,
        rationale=rationale,
    )

