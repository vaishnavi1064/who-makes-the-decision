"""
Compliance Agent (Agent 2 in the three-agent system).

Public API
----------
    agent = ComplianceAgent()
    assessment = agent.assess(investigation_summary)

    # With all research improvements enabled:
    assessment = agent.assess(
        investigation_summary,
        use_hyde=True,          # [8]  HyDE hypothetical-doc query
        self_consistency=True,  # [11] 3-sample majority-vote on verdict
        use_mmr=True,           # [2*] MMR diversity re-ranking
        apply_source_boost=True,# [3*] FATF/OFAC source boosting
    )

What happens inside .assess()
------------------------------
  1. Build a score-adaptive set of labelled queries from QUERY_BANK.
  2. (Optional) Generate a HyDE hypothetical regulatory document via Ollama.
  3. Delegate retrieval to RegulationRetriever.multi_query_retrieve():
       – hybrid dense+BM25 per query  [9]
       – global RRF fusion            [5]
       – cross-encoder re-ranking     [4] (sigmoid normalised + source boost [3*])
       – MMR diversity pass           [2*]
  4. Ask the LLM (via reasoner.reason()) to produce a ComplianceAssessment.
     Self-consistency sampling is controlled by the n_samples arg. [11]
  5. Return the assessment (with retrieval_metadata audit trail) for Agent 3.

Query strategy
--------------
  QUERY_BANK has 12 curated, regulation-vocabulary-rich queries in 3 tiers.
  The tier(s) activated depend on the transaction's suspicion_score and
  confidence label — no pattern names from Agent 1 are used.
  See QUERY_BANK docstring below for full details.
"""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Set, Tuple

import ollama

from .schemas import InvestigationResult, InvestigationSummary, ComplianceAssessment
from .retriever import RegulationRetriever
from .reasoner import DEFAULT_MODEL
from .planner import (
    RoutingPlanner,
    Plan,
    RAW_RELEVANCE_WEAK,
    TIER_CORE,
    TIER_ELEVATED,
    TIER_HIGH,
)
from .skills import (
    FaithfulnessAuditSkill,
    QueryConstructionSkill,
    ReasoningSkill,
    RetrievalSkill,
    Skill,
    SkillContext,
)


# ─────────────────────────────────────────────────────────────────────────────
# QUERY BANK
# ─────────────────────────────────────────────────────────────────────────────
# Each entry: (label, query_text, tier)
#
# Query text is written for maximum semantic overlap with FATF, EU AML, and
# FinCEN vocabulary. Full sentences outperform keyword bags for sentence-
# transformer bi-encoders trained on MS MARCO question-passage pairs.
#
# Tiers
# -----
#   TIER_CORE     always run — broad SAR + CDD obligations
#   TIER_ELEVATED suspicion_score >= 0.60 OR confidence in {medium, high}
#   TIER_HIGH     suspicion_score >= 0.80 OR confidence == high
#
# The tier name constants are defined in planner.py (single source of truth for
# the routing vocabulary) and imported above.
# ─────────────────────────────────────────────────────────────────────────────

QUERY_BANK: List[Tuple[str, str, str]] = [

    # ── TIER 1: CORE ────────────────────────────────────────────────────────
    (
        "sar_reporting_obligation",
        "What is the legal obligation for a financial institution to file a "
        "Suspicious Activity Report (SAR) when a transaction is suspected of "
        "money laundering or terrorist financing under the Bank Secrecy Act?",
        TIER_CORE,
    ),
    (
        "customer_due_diligence_baseline",
        "What customer due diligence (CDD) measures must obliged entities apply "
        "to identify and verify customers and beneficial owners under a "
        "risk-based AML compliance programme?",
        TIER_CORE,
    ),

    # ── TIER 2: ELEVATED ────────────────────────────────────────────────────
    (
        "transaction_monitoring_alert",
        "What are an institution's obligations when its automated transaction "
        "monitoring system generates an alert for unusual activity patterns, "
        "and how should it report findings to a financial intelligence unit?",
        TIER_ELEVATED,
    ),
    (
        "layering_integration_typology",
        "How do AML regulations address the layering and integration phases of "
        "money laundering, where complex transaction chains through multiple "
        "accounts are used to obscure the origin of illicit funds?",
        TIER_ELEVATED,
    ),
    (
        "structuring_threshold_evasion",
        "What regulations prohibit structuring transactions just below mandatory "
        "currency transaction report (CTR) thresholds to deliberately evade "
        "legal reporting obligations?",
        TIER_ELEVATED,
    ),
    (
        "beneficial_ownership_concealment",
        "What obligations apply when beneficial ownership is concealed through "
        "shell companies or nominee directors, and how must institutions identify "
        "the ultimate beneficial owner (UBO)?",
        TIER_ELEVATED,
    ),
    (
        "enhanced_due_diligence_trigger",
        "When must a financial institution apply enhanced due diligence (EDD) "
        "measures, such as for politically exposed persons (PEPs), high-risk "
        "customers, or correspondent banking relationships?",
        TIER_ELEVATED,
    ),

    # ── TIER 3: HIGH-RISK ───────────────────────────────────────────────────
    (
        "rapid_fund_movement_short_holding",
        "What AML obligations apply to accounts showing rapid movement of funds "
        "with very short holding periods and no apparent business purpose, "
        "indicative of pass-through or velocity-based suspicious activity?",
        TIER_HIGH,
    ),
    (
        "virtual_asset_crypto_aml",
        "What AML obligations apply to virtual asset service providers (VASPs) "
        "under the FATF Travel Rule, and how should cryptocurrency transactions "
        "involving mixing, tumbling, or darknet activity be reported?",
        TIER_HIGH,
    ),
    (
        "sanctions_screening_prohibited",
        "What are a financial institution's obligations when a transaction "
        "involves a party on the OFAC SDN list or other sanctions lists, "
        "and what asset freeze and reporting duties apply?",
        TIER_HIGH,
    ),
    (
        "high_risk_jurisdiction_correspondent",
        "What enhanced scrutiny and countermeasures must institutions apply to "
        "transactions involving high-risk or non-cooperative jurisdictions on "
        "the FATF grey or black list?",
        TIER_HIGH,
    ),
    (
        "record_keeping_audit_trail",
        "What record-keeping obligations require financial institutions to retain "
        "transaction records and identity documents for five years, and how must "
        "these be made available to competent authorities?",
        TIER_HIGH,
    ),
]

BASE_QUOTA = {
    TIER_CORE:     2,
    TIER_ELEVATED: 2,
    TIER_HIGH:     3,
}


def _quota_scale(confidence: str) -> int:
    """High-confidence transactions get +1 extra FAISS slot per query."""
    return 1 if confidence == "high" else 0


def _select_tiers(suspicion_score: float, confidence: str) -> set:
    """Return the set of tier names active for this transaction."""
    tiers = {TIER_CORE}
    if suspicion_score >= 0.60 or confidence in ("medium", "high"):
        tiers.add(TIER_ELEVATED)
    if suspicion_score >= 0.80 or confidence == "high":
        tiers.add(TIER_HIGH)
    return tiers


def _build_rerank_query(inv: InvestigationSummary) -> str:
    """
    Natural-language master query used by the cross-encoder re-ranking stage.

    The cross-encoder needs a single coherent query to score all candidates
    against. This function converts the investigation summary into a question
    that captures the key risk dimensions.
    """
    return (
        f"What AML regulations and financial crime compliance obligations apply "
        f"to a cryptocurrency transaction flagged with an illicit probability "
        f"score of {inv.suspicion_score:.2f} (confidence: {inv.confidence})? "
        f"Consider suspicious activity reporting, customer due diligence, "
        f"beneficial ownership, transaction monitoring, and sanctions screening."
    )


def _generate_hyde_document(inv: InvestigationSummary, model: str) -> Optional[str]:
    """
    [8] HyDE — Hypothetical Document Embeddings (Gao et al. 2022).

    Ask the LLM to write a short hypothetical regulatory clause that would
    apply to this investigation, then embed *that* instead of the raw query.
    The hypothetical clause is in regulatory vocabulary, improving alignment
    with the corpus at retrieval time.

    Returns None silently on Ollama error so the pipeline degrades gracefully.
    """
    prompt = (
        f"A financial transaction has been flagged with a suspicion score of "
        f"{inv.suspicion_score:.2f} (confidence: {inv.confidence}). "
        f"Write 2-3 sentences of regulatory text, in the style of a FATF "
        f"Recommendation or EU AML Directive article, that a compliance officer "
        f"would cite when assessing whether this transaction violates AML "
        f"obligations. Write ONLY the regulatory clause — no preamble."
    )
    try:
        resp = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3},
        )
        return resp["message"]["content"].strip()
    except Exception as e:
        print(f"[HyDE] generation failed (non-fatal): {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ComplianceAgent
# ─────────────────────────────────────────────────────────────────────────────

class ComplianceAgent:
    def __init__(
        self,
        model:     str = DEFAULT_MODEL,
        retriever: RegulationRetriever | None = None,
        investigator: Any | None = None,
    ) -> None:
        self.model     = model
        self.retriever = retriever or RegulationRetriever()
        self._investigator = investigator

    def investigate(
        self,
        inv: InvestigationSummary,
        investigator_mode: Literal["agent", "single_pass"] = "agent",
        max_steps: int = 6,
        max_tool_calls: int = 5,
        stop_confidence: float = 0.80,
        max_clauses: int = 12,
    ) -> InvestigationResult:
        """Run the headline ReAct investigator or its single-pass ablation.

        ``assess()`` remains backward compatible and returns only a
        ``ComplianceAssessment``. This method publishes the richer Person 2
        trace + verdict contract consumed by triage/Agent 3.
        """
        from .investigator import InvestigatorConfig, ReActInvestigator

        investigator = self._investigator or ReActInvestigator(
            retriever=self.retriever,
            model=self.model,
            config=InvestigatorConfig(
                max_steps=max_steps,
                max_tool_calls=max_tool_calls,
                stop_confidence=stop_confidence,
                max_clauses=max_clauses,
            ),
        )
        if investigator_mode == "agent":
            return investigator.investigate(inv)
        if investigator_mode == "single_pass":
            assessment = self.assess(inv, max_clauses=max_clauses, mode="fixed")
            return investigator.baseline_result(inv, assessment)
        raise ValueError("investigator_mode must be 'agent' or 'single_pass'")

    # ── Query construction ────────────────────────────────────────────────────

    def _build_labelled_queries(
        self,
        inv:   InvestigationSummary,
        tiers: Optional[Set[str]] = None,
    ) -> List[Tuple[str, str, int]]:
        """
        Return [(label, query_text, quota), ...] ordered high-risk → core.

        Quota = BASE_QUOTA[tier] + confidence_bonus.
        Only queries whose tier is active for this transaction are included.

        `tiers` override
        ----------------
        When `tiers is None` (the default, used by FIXED mode) the active tier
        set is computed by the legacy `_select_tiers(score, confidence)` — this
        preserves today's behavior byte-for-byte. The DYNAMIC/CHEAP planner
        passes an explicit tier set to override the selection; the rest of the
        construction (quota, ordering, dedup) is unchanged.
        """
        active_tiers = tiers if tiers is not None else _select_tiers(
            inv.suspicion_score, inv.confidence
        )
        extra        = _quota_scale(inv.confidence)
        tier_order   = [TIER_HIGH, TIER_ELEVATED, TIER_CORE]

        labelled: List[Tuple[str, str, int]] = []
        seen: set = set()

        for tier in tier_order:
            if tier not in active_tiers:
                continue
            quota = BASE_QUOTA[tier] + extra
            for label, qtext, q_tier in QUERY_BANK:
                if q_tier != tier or qtext in seen:
                    continue
                seen.add(qtext)
                labelled.append((label, qtext, quota))

        return labelled

    # ── Main entry point ──────────────────────────────────────────────────────

    def assess(
        self,
        inv:              InvestigationSummary,
        max_clauses:      int  = 12,
        use_hyde:         bool = False,
        self_consistency: bool = False,
        use_mmr:          bool = True,
        apply_source_boost: bool = True,
        mode:             Literal["fixed", "dynamic", "cheap"] = "fixed",
    ) -> ComplianceAssessment:
        """
        Run the retrieve → reason pipeline for one investigation.

        Parameters
        ----------
        inv                : InvestigationSummary from Agent 1
        max_clauses        : hard cap on clauses sent to the LLM (context protection)
        use_hyde           : [8] if True, generate + embed a hypothetical regulatory
                             document and add it as an extra retrieval pass.
                             (Honored in FIXED mode only; in dynamic/cheap the
                             planner owns HyDE.)
        self_consistency   : [11] if True, sample the LLM 3 times and majority-vote.
                             (Honored in FIXED mode only; in dynamic/cheap the
                             planner owns self-consistency.)
        use_mmr            : [2*] if True (default), apply MMR diversity re-ranking
        apply_source_boost : [3*] if True (default), apply source-aware score boost
        mode               : orchestration mode —
                               "fixed"   : today's default pipeline (byte-identical),
                                           caller flags honored. The honest baseline.
                               "dynamic" : rule-based planner chooses tiers / HyDE /
                                           self-consistency per transaction, plus a
                                           weak-retrieval re-retrieval overlay.
                               "cheap"   : control — every transaction takes the
                                           cheapest path regardless of signals.
        """
        if mode == "fixed":
            ctx = self._run_fixed(
                inv, max_clauses, use_hyde, self_consistency, use_mmr, apply_source_boost
            )
        elif mode in ("dynamic", "cheap"):
            ctx = self._run_planned(inv, mode, max_clauses, use_mmr, apply_source_boost)
        else:  # pragma: no cover - defensive
            raise ValueError(
                f"Unknown mode {mode!r}; choose 'fixed', 'dynamic', or 'cheap'."
            )
        return ctx.assessment

    # ── FIXED mode (byte-identical to the pre-planner default) ─────────────────

    def _run_fixed(
        self,
        inv:              InvestigationSummary,
        max_clauses:      int,
        use_hyde:         bool,
        self_consistency: bool,
        use_mmr:          bool,
        apply_source_boost: bool,
    ) -> SkillContext:
        """
        Current behavior: build a shared context (single shared retriever + caller
        flags), run the four skills in fixed order:
          query construction → retrieval → reasoning → faithfulness audit.
        Nothing about queries / clauses / n_samples changes; no planner is
        consulted; no audit metadata is injected — so the returned assessment is
        byte-identical to the pre-planner default assess().
        """
        ctx = SkillContext(
            inv                = inv,
            retriever          = self.retriever,   # SINGLE shared instance
            model              = self.model,
            max_clauses        = max_clauses,
            use_hyde           = use_hyde,
            self_consistency   = self_consistency,
            use_mmr            = use_mmr,
            apply_source_boost = apply_source_boost,
        )
        for skill in self._build_pipeline():
            ctx = skill.run(ctx)
        return ctx

    def _build_pipeline(self) -> List[Skill]:
        """
        Return the fixed-order skill pipeline: query construction → retrieval →
        reasoning → faithfulness audit, always in this order, nothing skipped.

        The RegulationRetriever is injected via SkillContext (single shared
        instance). The query builders live in this module and are passed into
        the QueryConstructionSkill so skills.py stays decoupled from this class.
        `_build_labelled_queries` is called with no tier override, so the legacy
        `_select_tiers` logic runs unchanged.
        """
        return [
            QueryConstructionSkill(
                build_labelled_queries = self._build_labelled_queries,
                build_rerank_query     = _build_rerank_query,
                generate_hyde_document = _generate_hyde_document,
            ),
            RetrievalSkill(),
            ReasoningSkill(),
            FaithfulnessAuditSkill(),
        ]

    # ── DYNAMIC / CHEAP modes (planner-orchestrated) ────────────────────────────

    def _run_planned(
        self,
        inv:              InvestigationSummary,
        mode:             str,
        max_clauses:      int,
        use_mmr:          bool,
        apply_source_boost: bool,
    ) -> SkillContext:
        """
        Planner-driven orchestration for dynamic / cheap modes.

        The RoutingPlanner decides effort (tiers, self-consistency, base HyDE)
        from the transaction's signals. Query construction + retrieval run once;
        in DYNAMIC mode a weak-retrieval signal may then raise a low-reliability
        audit FLAG (no HyDE, no re-retrieval — audit-only). The same shared
        retriever and the same existing skills are used throughout — the planner
        only orchestrates them.
        """
        planner = RoutingPlanner()
        plan    = planner.initial_plan(inv, mode)

        ctx = SkillContext(
            inv                = inv,
            retriever          = self.retriever,   # SINGLE shared instance
            model              = self.model,
            max_clauses        = max_clauses,
            use_hyde           = plan.use_hyde,
            self_consistency   = plan.self_consistency,
            use_mmr            = use_mmr,
            apply_source_boost = apply_source_boost,
        )

        # Record the routing rationale in the decision log.
        ctx.log(
            f"[mode={mode}] signals: score={inv.suspicion_score:.4f} "
            f"confidence={inv.confidence} timestep={inv.timestep}"
        )
        for r in plan.rules_fired:
            ctx.log(f"[planner] rule fired -> {r}")
        for r in plan.rationale:
            ctx.log(f"[planner] rationale -> {r}")
        ctx.log(
            f"[planner] PLAN: effort={plan.effort} tiers={sorted(plan.tiers)} "
            f"self_consistency={plan.self_consistency} use_hyde(base)={plan.use_hyde} "
            f"low_reliability={plan.low_reliability}"
        )

        # Query construction + retrieval with the planner-chosen tiers. The tier
        # override is baked into the injected builder; the skill is unchanged.
        qc = QueryConstructionSkill(
            build_labelled_queries = lambda i: self._build_labelled_queries(i, tiers=plan.tiers),
            build_rerank_query     = _build_rerank_query,
            generate_hyde_document = _generate_hyde_document,
        )
        ctx = qc.run(ctx)
        ctx = RetrievalSkill().run(ctx)

        # Weak-retrieval signal — DYNAMIC only (cheap always takes the cheapest path).
        # PURE AUDIT ANNOTATION: when the top clause's raw_relevance is below the
        # calibrated floor we flag the assessment for review. We do NOT run HyDE /
        # re-retrieve and do NOT change retrieval, verdict, confidence, or
        # reasoning — the pipeline proceeds exactly as it would without the flag.
        # (Calibration study: HyDE left top raw_relevance unchanged and slightly
        # reduced gold-relevant recall, so it no longer earns its extra LLM call.)
        weak_flag = False
        weak_note: Optional[str] = None
        if mode == "dynamic":
            top_raw = ctx.clauses[0].raw_relevance if ctx.clauses else None
            weak_flag, why = planner.weak_retrieval_decision(top_raw)
            ctx.log(f"[planner] {why}")
            if weak_flag:
                weak_note = (
                    f"top raw_relevance {top_raw:.3f} below floor "
                    f"{RAW_RELEVANCE_WEAK} — possible corpus-coverage gap, flagged "
                    f"for review (audit-only; retrieval/verdict unchanged)."
                )
                ctx.log(f"[planner] WEAK-RETRIEVAL FLAG set: {weak_note}")
        elif mode == "cheap":
            ctx.log(
                "[planner] cheap control: weak-retrieval signal skipped "
                "(cheapest path always)."
            )

        ctx = ReasoningSkill().run(ctx)
        ctx = FaithfulnessAuditSkill().run(ctx)

        self._attach_planner_audit(ctx, mode, plan, weak_flag, weak_note)
        return ctx

    @staticmethod
    def _attach_planner_audit(
        ctx:       SkillContext,
        mode:      str,
        plan:      Plan,
        weak_flag: bool,
        weak_note: Optional[str] = None,
    ) -> None:
        """
        Carry the routing decision + full decision log into the assessment's
        retrieval_metadata so every dynamic/cheap verdict is auditable per
        transaction. (FIXED mode intentionally does NOT do this, to stay
        byte-identical to the pre-planner default.)
        """
        a = ctx.assessment
        if a is None:
            return
        meta = dict(a.retrieval_metadata or {})
        meta["mode"] = mode
        meta["planner"] = {
            "effort":              plan.effort,
            "tiers":               sorted(plan.tiers),
            "self_consistency":    ctx.self_consistency,
            "use_hyde":            ctx.use_hyde,
            "low_reliability":     plan.low_reliability,
            "weak_retrieval_flag": weak_flag,
            "weak_retrieval_note": weak_note,
            "rules_fired":         plan.rules_fired,
        }
        meta["decision_log"] = list(ctx.decision_log)
        a.retrieval_metadata = meta
