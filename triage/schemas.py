"""
Schemas for the Triage Router.

RouterDecision — what the router (this module's sibling, router.py) hands to
Agent 3 (report writer). Built from an InvestigationSummary (Agent 1) and a
ComplianceAssessment (Agent 2) taken together — neither object alone carries
enough information to route (suspicion_score/timestep live on
InvestigationSummary, verdict/citations live on ComplianceAssessment).

Path definitions (suspicion_score vs. HIGH_SCORE_THRESHOLD, crossed with
whether Agent 2 found grounded regulatory support):

  A = high score + rule match      → full SAR
  B = high score + no rule match   → gap alert (GNN flags it, Agent 2 can't ground it)
  C = low score  + rule match      → re-evaluation note (Agent 2 found something Agent 1 didn't score highly)
  D = low score  + no rule match   → audit log only, no report generated
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


# ---------- thresholds ----------

HIGH_SCORE_THRESHOLD = 0.70
POST_SHIFT_TIMESTEP = 43


# ---------- enums ----------

class Path(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


class ReportKind(str, Enum):
    full_sar = "full_sar"
    gap_alert = "gap_alert"
    reeval_note = "reeval_note"
    audit_log_only = "audit_log_only"


# ---------- output of the router ----------

class RouterDecision(BaseModel):
    """Output from the Triage Router → input to Agent 3 (report writer)."""
    transaction_id: str
    path: Path
    report_kind: ReportKind
    needs_report: bool
    low_reliability: bool
    rule_match: bool
    suspicion_score: float
    verdict: str
    n_citations: int
    rationale: str


# ---------- the one place "rule match" is defined ----------

def is_rule_match(verdict: str, n_verified_citations: int) -> bool:
    """
    The single source of truth for what counts as a "rule match" (Agent 2
    found grounded regulatory support for a violation).

    True only when:
      - verdict is "violation_likely" or "violation_possible", AND
      - n_verified_citations > 0 (at least one faithfulness-verified citation)

    Everything else — verdict == "no_clear_violation", verdict ==
    "insufficient_evidence", or a violation verdict with zero verified
    citations — is a non-match. A non-match on a high-suspicion-score
    transaction is exactly the Path B signal (GNN flags it, Agent 2 can't
    ground it in any regulation).

    Do not duplicate this logic elsewhere; import and call this function.
    """
    return verdict in ("violation_likely", "violation_possible") and n_verified_citations > 0

