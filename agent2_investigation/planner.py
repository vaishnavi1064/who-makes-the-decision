"""
Rule-based adaptive routing planner for Agent 2.

This is the "brain" of the fixed-vs-dynamic orchestration experiment. It is a
pure, deterministic decision layer: given a transaction's signals (and, for the
weak-retrieval overlay, the raw cross-encoder relevance of the top clause after
an initial retrieval) it returns a `Plan` describing how much effort to spend.
It performs NO I/O and makes NO LLM calls — ComplianceAgent consumes the Plan
and orchestrates the existing skills accordingly.

Three modes are supported by the surrounding agent:
  * fixed   — bypasses this planner entirely; runs today's default pipeline.
  * dynamic — uses `initial_plan(inv, "dynamic")` + `weak_retrieval_decision(...)`.
  * cheap   — uses `initial_plan(inv, "cheap")`: forces the cheapest path always.

All calibratable knobs live in the ONE constants block below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from .schemas import InvestigationSummary


# Tier vocabulary. Canonical home is here (the routing layer maps effort levels
# onto these tiers); compliance_agent.py imports these names for QUERY_BANK so
# there is a single source of truth and no import cycle.
TIER_CORE     = "core"
TIER_ELEVATED = "elevated"
TIER_HIGH     = "high_risk"


# ══════════════════════════════════════════════════════════════════════════════
# ROUTING CONSTANTS — PLACEHOLDER VALUES, CALIBRATE LATER
# ------------------------------------------------------------------------------
# Every knob the dynamic planner uses lives in this ONE block so the thresholds
# are trivially tunable and never scattered across the codebase. These are
# deliberately un-tuned placeholders chosen to mirror the existing tier logic;
# a later calibration step will set them from data.
# ══════════════════════════════════════════════════════════════════════════════

# Score / confidence / timestep decision thresholds
HIGH_SCORE_THRESHOLD = 0.80   # score >= this AND confidence == "high"  -> LOW effort
LOW_SCORE_THRESHOLD  = 0.45   # LOW <= score < HIGH  -> HIGH effort;  score < LOW -> MINIMAL
POST_SHIFT_TIMESTEP  = 43     # timestep >= this -> MINIMAL effort + low-reliability flag

# Weak-retrieval signal: top clause's raw cross-encoder logit below this floor
# marks a genuinely poor / out-of-domain retrieval.
# CALIBRATED FROM DATA (not a placeholder): on the live multi-query rerank path,
# real in-domain AML retrievals cluster in [-1.7, -0.3]; genuinely off-domain
# retrievals sit near -11. -5.0 is mid-gap, so the signal fires ONLY on genuinely
# off-domain / corpus-coverage-gap retrieval, NOT on normal transactions (at 0.0
# it over-fired on 100% of real transactions). When it trips (dynamic mode) it
# sets a low-reliability audit FLAG only — it does NOT alter retrieval, verdict,
# or run HyDE (HyDE was measured to leave top raw_relevance unchanged and to
# slightly reduce gold-relevant clause recall, so it no longer earns its cost).
RAW_RELEVANCE_WEAK   = -5.0

# Effort levels
EFFORT_LOW     = "low"
EFFORT_HIGH    = "high"
EFFORT_MINIMAL = "minimal"

# Effort -> which QUERY_BANK tiers to query
EFFORT_TIERS = {
    EFFORT_LOW:     {TIER_HIGH},                            # confident illicit: high-risk regs only
    EFFORT_HIGH:    {TIER_CORE, TIER_ELEVATED, TIER_HIGH},  # uncertain: cast a wide net
    EFFORT_MINIMAL: {TIER_CORE},                            # low signal / unreliable: bare minimum
}
# Effort -> self-consistency (3-sample majority vote) on/off
EFFORT_SELF_CONSISTENCY = {
    EFFORT_LOW:     False,
    EFFORT_HIGH:    True,
    EFFORT_MINIMAL: False,
}
# Effort -> HyDE at the BASE plan (the weak-retrieval overlay may still enable it)
EFFORT_HYDE = {
    EFFORT_LOW:     False,
    EFFORT_HIGH:    False,
    EFFORT_MINIMAL: False,
}
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Plan:
    """The routing decision for one transaction (pre-retrieval)."""
    mode:             str
    effort:           str
    tiers:            Set[str]
    self_consistency: bool
    use_hyde:         bool          # base HyDE (weak-retrieval overlay may flip this on)
    low_reliability:  bool
    rules_fired:      List[str] = field(default_factory=list)
    rationale:        List[str] = field(default_factory=list)


class RoutingPlanner:
    """Deterministic, rule-based per-transaction router. No I/O, no LLM."""

    def initial_plan(self, inv: InvestigationSummary, mode: str) -> Plan:
        """Return the pre-retrieval Plan for `mode` ('dynamic' or 'cheap')."""
        if mode == "cheap":
            return self._cheap_plan(inv)
        if mode == "dynamic":
            return self._dynamic_plan(inv)
        raise ValueError(
            f"RoutingPlanner has no plan for mode {mode!r} "
            "(fixed mode bypasses the planner by design)."
        )

    # ── cheap control ─────────────────────────────────────────────────────────
    def _cheap_plan(self, inv: InvestigationSummary) -> Plan:
        eff = EFFORT_MINIMAL
        low_rel = inv.timestep is not None and inv.timestep >= POST_SHIFT_TIMESTEP
        return Plan(
            mode="cheap", effort=eff, tiers=set(EFFORT_TIERS[eff]),
            self_consistency=EFFORT_SELF_CONSISTENCY[eff], use_hyde=EFFORT_HYDE[eff],
            low_reliability=low_rel,
            rules_fired=["cheap_control: force MINIMAL effort regardless of signals"],
            rationale=[
                f"CHEAP control: every transaction routed to minimal tier "
                f"({sorted(EFFORT_TIERS[eff])}), single reasoning pass, no HyDE, "
                f"no self-consistency — regardless of score/confidence/timestep."
            ],
        )

    # ── dynamic router ──────────────────────────────────────────────────────────
    def _dynamic_plan(self, inv: InvestigationSummary) -> Plan:
        score = inv.suspicion_score
        conf  = inv.confidence
        ts    = inv.timestep
        rules: List[str] = []
        why:   List[str] = []

        # (highest precedence) post-shift override — known-unreliable region.
        if ts is not None and ts >= POST_SHIFT_TIMESTEP:
            eff = EFFORT_MINIMAL
            rules.append(f"post_shift_override: timestep {ts} >= {POST_SHIFT_TIMESTEP}")
            why.append(
                f"Timestep {ts} is in the post-shift region (Agent 1 F1 collapses "
                f"here); force MINIMAL effort + low-reliability flag regardless of "
                f"score {score:.2f}."
            )
            return Plan("dynamic", eff, set(EFFORT_TIERS[eff]),
                        EFFORT_SELF_CONSISTENCY[eff], EFFORT_HYDE[eff],
                        low_reliability=True, rules_fired=rules, rationale=why)

        if score >= HIGH_SCORE_THRESHOLD and conf == "high":
            eff = EFFORT_LOW
            rules.append(
                f"high_confident_illicit: score {score:.2f} >= {HIGH_SCORE_THRESHOLD} "
                f"AND confidence == high"
            )
            why.append(
                "Confidently illicit -> LOW effort: high-risk tier only, single pass, "
                "no HyDE / no self-consistency (don't overspend on the obvious)."
            )
        elif (LOW_SCORE_THRESHOLD <= score < HIGH_SCORE_THRESHOLD) or conf == "medium":
            eff = EFFORT_HIGH
            band = (f"{LOW_SCORE_THRESHOLD} <= score {score:.2f} < {HIGH_SCORE_THRESHOLD}"
                    if LOW_SCORE_THRESHOLD <= score < HIGH_SCORE_THRESHOLD
                    else f"confidence == medium (score {score:.2f})")
            rules.append(f"borderline_or_medium: {band}")
            why.append(
                "Borderline / uncertain -> HIGH effort: wider tiers "
                f"({sorted(EFFORT_TIERS[EFFORT_HIGH])}) + self-consistency (3-sample vote)."
            )
        elif score < LOW_SCORE_THRESHOLD:
            eff = EFFORT_MINIMAL
            rules.append(f"low_score: score {score:.2f} < {LOW_SCORE_THRESHOLD}")
            why.append(
                "Low suspicion -> MINIMAL effort: minimal tier, single pass, "
                "no self-consistency."
            )
        else:
            # Gap: score >= HIGH but confidence not high (and not medium), ts < 43.
            eff = EFFORT_HIGH
            rules.append(
                f"fallback_high: ambiguous signals (score {score:.2f}, "
                f"confidence {conf}) matched no explicit rule"
            )
            why.append(
                "Ambiguous (high score but non-high confidence) -> default to HIGH "
                "effort (scrutinize rather than under-spend)."
            )

        return Plan("dynamic", eff, set(EFFORT_TIERS[eff]),
                    EFFORT_SELF_CONSISTENCY[eff], EFFORT_HYDE[eff],
                    low_reliability=False, rules_fired=rules, rationale=why)

    # ── weak-retrieval overlay (dynamic only, post initial retrieval) ───────────
    def weak_retrieval_decision(
        self, top_raw_relevance: Optional[float]
    ) -> Tuple[bool, str]:
        """
        Decide whether to raise the weak-retrieval FLAG based on the top clause's
        raw cross-encoder logit. Returns (flag, rationale).

        This is a pure detection signal — the caller uses it as an audit-only
        low-reliability flag (it no longer triggers HyDE / re-retrieval).

        Handles None gracefully: no cross-encoder signal means we CANNOT assess
        match quality, so we do NOT flag (treated as "cannot assess", not
        "weak") — this avoids misfiring when raw_relevance is unavailable.
        """
        if top_raw_relevance is None:
            return False, (
                "weak-retrieval signal: top clause raw_relevance is None "
                "(no cross-encoder signal) -> cannot assess match quality; "
                "NOT flagging (treated as 'cannot assess', not 'weak')."
            )
        if top_raw_relevance < RAW_RELEVANCE_WEAK:
            return True, (
                f"weak-retrieval signal: top raw_relevance {top_raw_relevance:.3f} "
                f"< {RAW_RELEVANCE_WEAK} -> genuinely weak / out-of-domain match; "
                f"raise low-reliability flag (audit-only)."
            )
        return False, (
            f"weak-retrieval signal: top raw_relevance {top_raw_relevance:.3f} "
            f">= {RAW_RELEVANCE_WEAK} -> retrieval adequate; not flagging."
        )

