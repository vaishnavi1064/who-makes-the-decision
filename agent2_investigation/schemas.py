"""
Schemas for inter-agent communication.

InvestigationSummary  — what Agent 1 (Balanced-BiEGCN) hands to Agent 2.
ComplianceAssessment  — what Agent 2 (this agent) hands to Agent 3.
RetrievedClause       — internal: a single regulation snippet pulled from FAISS.

Note on Agent 1 (Balanced-BiEGCN):
  - outputs illicit_score  (float, P(illicit) per node)
  - outputs prediction     (int,   0=illicit / 1=licit)
  - does NOT produce named graph patterns — patterns defaults to [] here
  - timesteps >= 43 are in the post-shift region; model F1 collapses to ~0
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field


# ---------- input from Agent 1 ----------

class GraphPattern(BaseModel):
    """A pattern the GNN / Agent 1 spotted in the transaction graph."""
    name: str = Field(..., description="e.g. 'fan-out', 'structuring', 'rapid-movement'")
    description: str = Field(..., description="plain-english description of what was seen")
    contributing_features: List[str] = Field(default_factory=list,
        description="which graph features supported this pattern")


class InvestigationSummary(BaseModel):
    """Output from Agent 1 → input to Agent 2."""
    transaction_id: str
    suspicion_score: float = Field(..., ge=0.0, le=1.0,
        description="GNN's probability that this transaction is illicit")
    confidence: Literal["low", "medium", "high"]
    timestep: Optional[int] = Field(None, description="Elliptic++ timestep (1-49). Used to flag post-shift collapse (>= 43).")
    patterns: List[GraphPattern] = Field(default_factory=list,
        description="Named AML patterns from Agent 1. Balanced-BiEGCN leaves this empty; Agent 2 falls back to generic SAR/CDD queries.")
    transaction_features: dict = Field(default_factory=dict,
        description="raw features (amount, time, counterparties, etc.)")
    notes: Optional[str] = None
    graph_evidence: List[Dict] = Field(default_factory=list,
        description="Structured tool observations from the ReAct loop (raw dicts, not text).")
    graph_evidence_summary: Dict[str, Any] = Field(default_factory=dict,
        description="Compact, label-free summary of graph-tool evidence for audit and evaluation.")


# ---------- internal ----------

class RetrievedClause(BaseModel):
    """A regulatory snippet retrieved from the FAISS index."""
    source: str            # e.g. "FATF Recommendation 10"
    document: str          # e.g. "FATF_40_Recommendations.pdf"
    page: Optional[int]
    text: str
    score: float           # relevance score (0–1, min-max normalised within its rerank batch)
    raw_relevance: Optional[float] = Field(
        default=None,
        description=(
            "Raw cross-encoder logit before min-max normalization; an absolute "
            "match-quality signal (strongly negative = genuinely poor match). "
            "Unlike `score` (batch-relative, top clause ~1.0), this is comparable "
            "across retrievals. None if the clause never passed through "
            "cross-encoder re-ranking (e.g. dense-only / hybrid-no-rerank paths)."
        ),
    )


# ---------- output to Agent 3 ----------

class RegulationCitation(BaseModel):
    """One regulation that Agent 2 thinks applies to this transaction."""
    regulation: str                  # e.g. "FATF Recommendation 10 — CDD"
    document: str                    # e.g. "FATF_40_Recommendations.pdf"
    quoted_clause: str               # the exact sentence(s) the model relied on
    why_it_applies: str              # the agent's reasoning, in plain english
    matched_patterns: List[str]      # which of Agent 1's patterns triggered this

    # [7] Audit trail — faithfulness verification metadata
    faithfulness_verified: bool = Field(
        default=True,
        description="True if quoted_clause was found in retrieved text (exact or normalised match).",
    )
    faithfulness_method: Optional[Literal["exact", "normalised"]] = Field(
        default=None,
        description="Which matching method passed: 'exact' (verbatim substring) or 'normalised' (whitespace/punctuation-tolerant).",
    )


class ComplianceAssessment(BaseModel):
    """Output from Agent 2 → input to Agent 3."""
    transaction_id: str
    verdict: Literal["violation_likely", "violation_possible",
                     "no_clear_violation", "insufficient_evidence"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    citations: List[RegulationCitation]
    reasoning: str  # overall narrative the model produced
    retrieved_clauses_used: List[RetrievedClause]  # for audit trail

    # [7] Retrieval metadata for full observability
    retrieval_metadata: Dict = Field(
        default_factory=dict,
        description=(
            "Observability fields: n_queries_run, use_hyde, use_mmr, "
            "n_samples (self-consistency), source_boost_active, "
            "n_candidates_before_rerank."
        ),
    )


# ---------- agentic investigation trace ----------

InvestigationToolName = Literal[
    "expand_counterparties",
    "wallet_history",
    "trace_flow",
    "cluster_membership",
    "search_regulations",
    "finish",
]


class InvestigationStep(BaseModel):
    """One auditable ReAct decision and its resulting observation.

    ``thought`` is a short operational rationale, not hidden chain-of-thought:
    it records why the selected tool was useful given already observed facts.
    """

    step_index: int = Field(..., ge=1)
    thought: str
    tool: InvestigationToolName
    arguments: Dict[str, Any] = Field(default_factory=dict)
    observation: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error", "stopped"] = "ok"
    policy_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class InvestigationTrace(BaseModel):
    """Ordered explainability artifact emitted by the investigator."""

    transaction_id: str
    mode: Literal["agent", "single_pass"]
    steps: List[InvestigationStep] = Field(default_factory=list)
    stop_reason: Literal[
        "policy_confident",
        "tool_budget_exhausted",
        "step_limit_reached",
        "single_pass_baseline",
        "controller_failure",
    ]
    max_steps: int = Field(..., ge=0)
    max_tool_calls: int = Field(..., ge=0)
    tool_calls_used: int = Field(..., ge=0)
    unique_tools_used: List[str] = Field(default_factory=list)


class InvestigationResult(BaseModel):
    """Person 2 output contract consumed by triage/Agent 3."""

    transaction_id: str
    assessment: ComplianceAssessment
    trace: InvestigationTrace
    disposition: Literal["sar", "monitor", "rule_gap", "clear"]
    router_decision: Optional[Dict[str, Any]] = None
