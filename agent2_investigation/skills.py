"""
Skill scaffolding for Agent 2 (fixed-mode).

This is step 1 of the fixed-vs-dynamic adaptive-routing experiment. It carves
`ComplianceAgent.assess()` into its four natural sequential steps and wraps each
as a Skill, WITHOUT changing any behavior:

    (1) QueryConstructionSkill   – build labelled queries + rerank query (+ HyDE)
    (2) RetrievalSkill           – call retriever.multi_query_retrieve(...)
    (3) ReasoningSkill           – call reasoner.reason(...)
    (4) FaithfulnessAuditSkill   – read-only audit of the verification reason()
                                   already performed (see note below)

Design constraints honored here:
  * Skills CALL existing functions/methods; they do not reimplement them.
  * The RegulationRetriever is a SINGLE shared instance, injected via the
    context (never constructed per-skill).
  * schemas.py / reasoner.py / retriever.py are untouched.

Note on the faithfulness seam
-----------------------------
Faithfulness verification currently lives INSIDE reasoner.reason() and cannot
be pulled out into a behavior-affecting skill without editing reasoner.py
(forbidden this step) or duplicating its logic (would risk drift). So the
ReasoningSkill returns the fully-verified assessment, and FaithfulnessAuditSkill
is a READ-ONLY placeholder that records what reason() already did — it does NOT
modify the assessment, so output stays byte-identical. This marks the seam where
a real, planner-toggleable faithfulness skill will live in a later step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .reasoner import reason
from .retriever import RegulationRetriever
from .schemas import ComplianceAssessment, InvestigationSummary, RetrievedClause


# ─────────────────────────────────────────────────────────────────────────────
# Shared context
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SkillContext:
    """
    Shared state threaded through the skill pipeline.

    Carries the InvestigationSummary, the injected shared retriever + model, the
    per-transaction config flags (mirrors ComplianceAgent.assess() params), the
    accumulated intermediate outputs, and a decision log.
    """
    # ── inputs (injected) ────────────────────────────────────────────────────
    inv:       InvestigationSummary
    retriever: RegulationRetriever          # SINGLE shared instance — never per-skill
    model:     str

    # ── config (mirrors ComplianceAgent.assess() parameters/defaults) ─────────
    max_clauses:        int  = 12
    use_hyde:           bool = False
    self_consistency:   bool = False
    use_mmr:            bool = True
    apply_source_boost: bool = True

    # ── accumulated intermediate outputs ──────────────────────────────────────
    labelled_queries:   Optional[List[Tuple[str, str, int]]] = None
    rerank_query:       Optional[str] = None
    hyde_text:          Optional[str] = None
    clauses:            Optional[List[RetrievedClause]] = None
    retrieval_metadata: Optional[Dict] = None
    assessment:         Optional[ComplianceAssessment] = None

    # ── audit trail ────────────────────────────────────────────────────────────
    decision_log: List[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.decision_log.append(message)


class Skill:
    """Minimal skill interface: a name and a run(context) -> context method."""
    name: str = "skill"

    def run(self, ctx: SkillContext) -> SkillContext:  # pragma: no cover - interface
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# (1) Query construction
# ─────────────────────────────────────────────────────────────────────────────

class QueryConstructionSkill(Skill):
    """
    Build the labelled query set + the cross-encoder rerank query, and (if
    requested) generate the HyDE hypothetical document.

    The three builders are injected (they live in compliance_agent.py) so this
    module stays decoupled from ComplianceAgent. The logic is unchanged: this
    skill only calls them, in the same order the original assess() did.
    """
    name = "query_construction"

    def __init__(
        self,
        build_labelled_queries: Callable[[InvestigationSummary], List[Tuple[str, str, int]]],
        build_rerank_query:     Callable[[InvestigationSummary], str],
        generate_hyde_document: Callable[[InvestigationSummary, str], Optional[str]],
    ) -> None:
        self._build_labelled_queries = build_labelled_queries
        self._build_rerank_query     = build_rerank_query
        self._generate_hyde_document = generate_hyde_document

    def run(self, ctx: SkillContext) -> SkillContext:
        inv = ctx.inv
        ctx.labelled_queries = self._build_labelled_queries(inv)
        ctx.rerank_query     = self._build_rerank_query(inv)
        ctx.log(
            f"[{self.name}] built {len(ctx.labelled_queries)} labelled queries; "
            f"rerank query constructed."
        )

        # [8] Optional HyDE pass — preserved verbatim from the original assess().
        ctx.hyde_text = None
        if ctx.use_hyde:
            print(f"  [HyDE] Generating hypothetical document for {inv.transaction_id} ...")
            ctx.hyde_text = self._generate_hyde_document(inv, ctx.model)
            if ctx.hyde_text:
                print(f"  [HyDE] ✓  ({len(ctx.hyde_text.split())} words)")
            ctx.log(
                f"[{self.name}] HyDE requested; "
                f"{'document generated' if ctx.hyde_text else 'generation failed/none'}."
            )
        else:
            ctx.log(f"[{self.name}] HyDE disabled.")
        return ctx


# ─────────────────────────────────────────────────────────────────────────────
# (2) Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class RetrievalSkill(Skill):
    """
    Multi-query hybrid retrieval. Calls the SHARED retriever's
    multi_query_retrieve() with exactly the arguments the original assess() used.
    """
    name = "retrieval"

    def run(self, ctx: SkillContext) -> SkillContext:
        clauses, ret_meta = ctx.retriever.multi_query_retrieve(
            labelled_queries   = ctx.labelled_queries,
            rerank_query       = ctx.rerank_query,
            max_output         = ctx.max_clauses,
            use_hyde           = ctx.use_hyde and ctx.hyde_text is not None,
            hyde_text          = ctx.hyde_text,
            use_mmr            = ctx.use_mmr,
            apply_source_boost = ctx.apply_source_boost,
        )
        ctx.clauses            = clauses
        ctx.retrieval_metadata = ret_meta
        ctx.log(
            f"[{self.name}] retrieved {len(clauses)} clauses "
            f"(candidates_before_rerank={ret_meta.get('n_candidates_before_rerank')})."
        )
        return ctx


# ─────────────────────────────────────────────────────────────────────────────
# (3) Reasoning
# ─────────────────────────────────────────────────────────────────────────────

class ReasoningSkill(Skill):
    """
    LLM reasoning. Calls reasoner.reason() with the same self-consistency
    mapping (self_consistency -> n_samples=3, else 1). Faithfulness verification
    runs INSIDE reason() (reasoner.py is frozen this step) — see module docstring.
    """
    name = "reasoning"

    def run(self, ctx: SkillContext) -> SkillContext:
        n_samples = 3 if ctx.self_consistency else 1
        ctx.assessment = reason(
            ctx.inv,
            ctx.clauses,
            model=ctx.model,
            n_samples=n_samples,
            retrieval_metadata=ctx.retrieval_metadata,
        )
        ctx.log(
            f"[{self.name}] reason() called with n_samples={n_samples}; "
            f"faithfulness verification performed inside reason()."
        )
        return ctx


# ─────────────────────────────────────────────────────────────────────────────
# (4) Faithfulness audit (read-only placeholder seam)
# ─────────────────────────────────────────────────────────────────────────────

class FaithfulnessAuditSkill(Skill):
    """
    Read-only audit of the faithfulness verification that reason() already
    performed. Does NOT modify ctx.assessment — output stays byte-identical.
    Marks the seam for a future behavior-affecting faithfulness skill.
    """
    name = "faithfulness_audit"

    def run(self, ctx: SkillContext) -> SkillContext:
        a = ctx.assessment
        if a is None:
            ctx.log(f"[{self.name}] no assessment to audit.")
            return ctx
        verified = sum(1 for c in a.citations if c.faithfulness_verified)
        methods  = [c.faithfulness_method for c in a.citations]
        ctx.log(
            f"[{self.name}] {verified}/{len(a.citations)} citations verified "
            f"inside reason(); methods={methods}. (read-only, no mutation)"
        )
        return ctx

