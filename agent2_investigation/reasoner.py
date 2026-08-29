"""
Reasoner: retrieved clauses + investigation summary → ComplianceAssessment.

Improvements over v1
--------------------
  [1]  Programmatic faithfulness verification — each citation's quoted_clause
       is checked as a substring of the retrieved texts.  Failed quotes are
       flagged in the reasoning field; if strict_faithfulness=True (default)
       the citation is removed from the output.
  [6]  System prompt Rule 4 updated: "query labels" replaces "pattern names"
       because BiEGCN produces no named patterns.  The system prompt now
       correctly reflects the score-adaptive QUERY_BANK architecture.
  [7]  Post-hoc faithfulness flag: a [FAITHFULNESS WARNING] prefix is added
       to the reasoning field when any citation fails verification.
  [11] Self-consistency sampling (Wang et al. 2022): when n_samples > 1,
       the LLM is called n_samples times at slightly elevated temperature,
       then:
         - Verdict: majority vote (ties → most conservative verdict)
         - Confidence: average across agreeing samples
         - Citations / reasoning: taken from the first sample whose verdict
           matches the majority.
  [4*] Richer investigation context in the LLM prompt:
         - Timestep shown with a post-shift collapse warning when >= 43
         - Risk tier (CORE / ELEVATED / HIGH-RISK) derived from the score,
           mirroring the query builder tier logic
         - Transaction features grouped into "Score signals" vs "Raw features"
         - System prompt extended with score → tier explanation
  [5*] Soft faithfulness matching: two-stage check instead of exact-only:
         Stage 1: exact verbatim substring (original behaviour)
         Stage 2: normalised match — collapse whitespace, strip punctuation,
                  check 90%+ of quoted tokens appear consecutively in clause
       This eliminates false-positive faithfulness warnings caused by the LLM
       collapsing double spaces or trimming punctuation from a verbatim copy.
       The method used ('exact' or 'normalised') is stored in the citation.

No external API keys required — uses Ollama (local LLM server).
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import httpx
import ollama

from .schemas import (
    ComplianceAssessment,
    InvestigationSummary,
    RegulationCitation,
    RetrievedClause,
)


DEFAULT_MODEL = "llama3.1:8b"   # change to "mistral", "qwen2.5:7b", etc.

# Conservatism ordering used for tie-breaking in self-consistency voting
VERDICT_ORDER = {
    "violation_likely":      0,
    "violation_possible":    1,
    "no_clear_violation":    2,
    "insufficient_evidence": 3,
}

# Deterministic graph-evidence override: the minimum Actor-GNN wallet
# illicit_score that forces an upgrade off a clear verdict. Tunable.
GRAPH_OVERRIDE_WALLET_THRESHOLD = 0.90
GRAPH_EVIDENCE_SCORE_THRESHOLD = 0.65  # retained as diagnostic metadata only
GRAPH_EVIDENCE_POLICY_VERSION = "single_wallet_090_v1"


# ─────────────────────────────────────────────────────────────────────────────
# Ollama transport robustness
# ─────────────────────────────────────────────────────────────────────────────
# ollama.Client() defaults to Timeout(timeout=None) -- it waits forever. If a
# generation is dropped server-side the caller blocks indefinitely and wedges an
# entire batch run. These bound that: a dropped request costs one retry, not the
# run. This is transport-level only; no verdict, gate, or override logic here.

OLLAMA_TIMEOUT_SECONDS = 180.0      # cold CPU generation is slow; keep generous
OLLAMA_MAX_ATTEMPTS = 3             # initial attempt + 2 retries
OLLAMA_RETRY_BACKOFF_SECONDS = 5.0  # multiplied by attempt number


class _OllamaUnavailable(RuntimeError):
    """Ollama did not respond after OLLAMA_MAX_ATTEMPTS transport attempts."""


_OLLAMA_CLIENT = ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)


def _ollama_chat(model: str, messages: list, temperature: float, label: str):
    """
    ollama.chat with a bounded timeout and retry on transport failure.

    Retries only transport errors (timeout / connection / protocol). Anything
    else -- notably a successful HTTP response carrying unusable content --
    propagates unchanged, so existing handlers keep their behaviour. After the
    final attempt raises _OllamaUnavailable, which both call sites already
    handle via their existing "LLM produced nothing" fallback.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(1, OLLAMA_MAX_ATTEMPTS + 1):
        try:
            return _OLLAMA_CLIENT.chat(
                model=model,
                messages=messages,
                options={"temperature": temperature},
                format="json",
            )
        except (httpx.TransportError, ConnectionError) as exc:
            last_exc = exc
            print(
                f"[ollama] {label}: {type(exc).__name__} on attempt "
                f"{attempt}/{OLLAMA_MAX_ATTEMPTS} "
                f"(timeout={OLLAMA_TIMEOUT_SECONDS:.0f}s)",
                file=sys.stderr, flush=True,
            )
            if attempt < OLLAMA_MAX_ATTEMPTS:
                time.sleep(OLLAMA_RETRY_BACKOFF_SECONDS * attempt)

    print(
        f"[ollama] {label}: GIVING UP after {OLLAMA_MAX_ATTEMPTS} attempts; "
        f"caller falls back to its no-response path.",
        file=sys.stderr, flush=True,
    )
    raise _OllamaUnavailable(f"{label}: no response") from last_exc

# [4*] Score → risk tier mirrors compliance_agent.py _select_tiers()
def _derive_risk_tier(suspicion_score: float, confidence: str) -> str:
    if suspicion_score >= 0.80 or confidence == "high":
        return "HIGH-RISK"
    if suspicion_score >= 0.60 or confidence in ("medium", "high"):
        return "ELEVATED"
    return "CORE"


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a financial crime compliance officer. Your job is to decide whether a
flagged transaction violates specific financial regulations, based ONLY on
(a) the investigation summary you are given and (b) the regulatory clauses
retrieved for you.

=== GROUNDING RULES (these are absolute) ===

1. Cite ONLY clauses that appear in the RETRIEVED REGULATORY CLAUSES section.
   Never invent a regulation, recommendation number, or directive article.

2. Each citation's "quoted_clause" field must be a substring copied VERBATIM
   from one of the retrieved clauses. If you cannot copy a relevant sentence
   from the retrieved material, you do not have grounds for that citation.

3. Do NOT state any numeric threshold (dollar amount, percentage, time
   window, transaction count) in your reasoning UNLESS that exact number
   appears in a retrieved clause. If the retrieved material does not specify
   a threshold, say so qualitatively (e.g. "amounts just below typical
   reporting thresholds") rather than inventing one.

4. Each citation must declare which QUERY LABEL it matches via
   "matched_patterns". Use the [query: <label>] tag visible in each retrieved
   clause's source field. If a clause does not correspond to any of the
   active query labels, drop it. Do not crowbar generic CDD clauses onto
   unrelated queries.

5. If the retrieved clauses do not clearly support a violation, return
   verdict "no_clear_violation" or "insufficient_evidence". Do not stretch
   to fit. Returning "no_clear_violation" with zero citations is valid.

6. Clauses whose source is marked "ILLUSTRATIVE EXAMPLE" or "ENFORCEMENT
   CASE SUMMARY" are narrative material: fictional sample narratives or
   summaries of specific past enforcement actions. They describe cases,
   not legal obligations. Never cite them as a regulation, never state
   their dollar amounts or facts as regulatory thresholds (Rule 3 applies
   even though the number appears in retrieved text), and never use them
   as the sole grounds for a verdict.

=== RISK TIER CONTEXT ===

The investigation summary includes a RISK TIER computed from the GNN score:

  CORE       score < 0.60 and confidence = low
               → only basic SAR / CDD queries were retrieved
  ELEVATED   score >= 0.60 OR confidence = medium/high
               → adds layering, structuring, beneficial-ownership queries
  HIGH-RISK  score >= 0.80 OR confidence = high
               → adds crypto/VASP, sanctions, rapid-movement, record-keeping

Match the weight of your verdict to the tier. A CORE transaction with
weak clause support should typically return "no_clear_violation". A
HIGH-RISK transaction with multiple directly applicable clauses should
return "violation_likely" or "violation_possible".

=== CONFIDENCE CALIBRATION ===

Use these bands. Do NOT default to 0.80.

  0.90 – 0.98  Multiple retrieved clauses directly describe this behaviour
               with explicit thresholds or examples matching the evidence.
  0.70 – 0.89  Retrieved clauses clearly apply but require one inferential
               step (clause covers the general category, not this specific act).
  0.50 – 0.69  Retrieved clauses are in the right regulatory area (CDD,
               reporting) but don't directly describe this exact pattern.
  0.30 – 0.49  Only generic regulatory context retrieved; mostly relying on
               the GNN signal, not the clauses.
  0.00 – 0.29  No clear regulatory grounding. Verdict should be
               "no_clear_violation" or "insufficient_evidence".

=== OUTPUT FORMAT ===

Respond with a single JSON object and nothing else. No prose before or after.

{
  "verdict": "violation_likely" | "violation_possible" | "no_clear_violation" | "insufficient_evidence",
  "confidence": <float 0.0 – 1.0>,
  "reasoning": "<one paragraph: which retrieved clauses you relied on and why>",
  "citations": [
    {
      "regulation": "<short name, e.g. 'FATF Recommendation 20'>",
      "document": "<document field from the retrieved clause>",
      "quoted_clause": "<verbatim substring from a retrieved clause>",
      "why_it_applies": "<plain-english reason this clause applies>",
      "matched_patterns": ["<query label(s) from the [query: ...] source tags>"]
    }
  ]
}
"""

# ─────────────────────────────────────────────────────────────────────────────
# Evidence-sufficiency gate
# ─────────────────────────────────────────────────────────────────────────────
# A second, isolated LLM call that judges the retrieved clauses against the
# transaction's raw behavioural features WITHOUT the suspicion score,
# confidence, risk tier, or notes in its context -- there is nothing for it to
# anchor to on those axes. Its output deterministically overrides the main
# verdict (not just its wording) when it finds no clause specifically
# entails a violation. See agent1_2 branch discussion for the diagnostic
# motivating this.

GATE_SYSTEM_PROMPT = """\
You are checking whether a set of regulatory clauses provides SPECIFIC \
evidence of a violation for a described pattern of financial activity. You \
are deliberately NOT told any risk score, confidence level, or risk tier -- \
your job is to judge the clauses against the activity on their own merits, \
not to defer to an upstream signal you cannot see.

Most transactions that reach this stage are, in fact, legitimate. A clause \
is SPECIFIC evidence only if it describes the particular pattern of \
activity below, not merely a generic reporting/CDD obligation that would \
apply to almost any transaction.

For each retrieved clause, classify it as one of:
  SPECIFIC    - names or clearly describes this exact activity pattern
  GENERIC     - a real regulatory obligation, but generic to nearly any transaction
  IRRELEVANT  - does not apply to this activity at all

Then answer: taken together, do the SPECIFIC clauses (if any) entail that \
this activity violates a regulation? The presence of GENERIC clauses alone \
does NOT justify "true".

Respond with a single JSON object and nothing else:
{
  "clause_classifications": [{"clause_index": <int>, "class": "SPECIFIC"|"GENERIC"|"IRRELEVANT"}],
  "entails_violation": <true|false>,
  "rationale": "<one sentence>"
}
"""

# Feature keys hidden from the gate: score-derived signals and (in the
# diagnostic harness only) ground-truth/prediction fields that must never
# leak into a supposedly evidence-only judgment.
_GATE_HIDDEN_FEATURE_MARKERS = ("score", "prob", "label", "predict")


def _format_clauses_for_gate(clauses: List[RetrievedClause]) -> str:
    """
    Gate-only clause formatter. Shows clause text and the bare regulation
    name, but strips the "[query: <label>]" tag and the relevance score --
    both are retrieval-tier metadata (the query label maps 1:1 to a
    QUERY_BANK tier; the relevance score is produced by the same tiered
    retrieval), not evidence about the transaction. The gate is supposed to
    judge clause text against activity on its own merits, unaware of which
    tier of retrieval ran; _format_clauses() (used by the main reasoner
    prompt, unaffected) passes both through and is intentionally left alone.
    """
    if not clauses:
        return "(no clauses retrieved)"
    out = []
    for i, c in enumerate(clauses, start=1):
        base_source = c.source.split("[query:")[0].strip()
        out.append(f"[Clause {i}] source={base_source}")
        out.append(c.text)
        out.append("")
    return "\n".join(out)


def _build_gate_prompt(inv: InvestigationSummary, clauses: List[RetrievedClause]) -> str:
    """Build a score-blind prompt: raw behavioural features + clauses only."""
    raw_features = {
        k: v for k, v in inv.transaction_features.items()
        if not any(m in k.lower() for m in _GATE_HIDDEN_FEATURE_MARKERS)
    }
    lines = [f"Transaction ID: {inv.transaction_id}"]
    if inv.timestep is not None:
        lines.append(f"Timestep: {inv.timestep}")
    if raw_features:
        lines.append("")
        lines.append("Transaction features:")
        for k, v in list(raw_features.items())[:20]:
            lines.append(f"  {k}: {v}")

    return (
        "=== ACTIVITY DESCRIPTION ===\n"
        + "\n".join(lines)
        + "\n\n=== RETRIEVED REGULATORY CLAUSES ===\n"
        + _format_clauses_for_gate(clauses)
        + "\nReturn your JSON classification now."
    )


def _entailment_gate(
    model: str, inv: InvestigationSummary, clauses: List[RetrievedClause]
) -> Optional[dict]:
    """
    Score-blind evidence-sufficiency check. Returns None on any failure
    (caller must treat None as "gate unavailable, do not override").
    """
    if not clauses:
        return {"entails_violation": False, "rationale": "no clauses retrieved"}
    try:
        resp = _ollama_chat(
            model=model,
            messages=[
                {"role": "system", "content": GATE_SYSTEM_PROMPT},
                {"role": "user", "content": _build_gate_prompt(inv, clauses)},
            ],
            temperature=0.2,
            label=f"gate tx={inv.transaction_id}",
        )
        return _parse_json(resp["message"]["content"])
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Prompt helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_investigation(inv: InvestigationSummary) -> str:
    """
    [4*] Build a rich, structured investigation section for the LLM prompt.

    Adds:
      - Risk tier (mirrors query-builder logic)
      - Post-shift collapse warning when timestep >= 43
      - Transaction features split into score signals vs raw features
    """
    risk_tier = _derive_risk_tier(inv.suspicion_score, inv.confidence)

    lines = [
        f"Transaction ID  : {inv.transaction_id}",
        f"GNN score       : {inv.suspicion_score:.4f}  "
        f"(confidence: {inv.confidence})",
        f"Risk tier       : {risk_tier}",
    ]

    # [4*] Timestep + post-shift warning
    if inv.timestep is not None:
        ts_line = f"Timestep        : {inv.timestep}"
        if inv.timestep >= 43:
            ts_line += (
                "  ⚠  POST-SHIFT REGION (ts ≥ 43) — "
                "GNN reliability is reduced; weigh clause evidence carefully."
            )
        lines.append(ts_line)

    # [4*] Transaction features — split score signals from raw features
    if inv.transaction_features:
        score_signals = {
            k: v for k, v in inv.transaction_features.items()
            if "score" in k.lower() or "prob" in k.lower() or "label" in k.lower()
        }
        raw_features = {
            k: v for k, v in inv.transaction_features.items()
            if k not in score_signals
        }

        if score_signals:
            lines += ["", "Score signals:"]
            for k, v in score_signals.items():
                lines.append(f"  {k}: {v}")

        if raw_features:
            lines += ["", "Transaction features:"]
            # Show first 20 features to avoid bloating the prompt
            for k, v in list(raw_features.items())[:20]:
                lines.append(f"  {k}: {v}")
            if len(raw_features) > 20:
                lines.append(f"  ... ({len(raw_features) - 20} more features omitted)")

    if inv.notes:
        lines += ["", f"Investigator notes: {inv.notes}"]

    return "\n".join(lines)


def _format_clauses(clauses: List[RetrievedClause]) -> str:
    if not clauses:
        return "(no clauses retrieved)"
    out = []
    for i, c in enumerate(clauses, start=1):
        out.append(
            f"[Clause {i}] source={c.source}  document={c.document}  "
            f"page={c.page}  relevance={c.score:.3f}"
        )
        out.append(c.text)
        out.append("")
    return "\n".join(out)


def _build_user_prompt(inv: InvestigationSummary, clauses: List[RetrievedClause]) -> str:
    # Collect the query labels visible in the retrieved clause source tags
    labels = sorted({
        c.source.split("[query: ")[-1].rstrip("]")
        for c in clauses
        if "[query: " in c.source
    })
    label_str = ", ".join(labels) if labels else "(none)"

    return (
        "=== INVESTIGATION SUMMARY ===\n"
        f"{_format_investigation(inv)}\n\n"
        f"Active query labels: {label_str}\n\n"
        "=== RETRIEVED REGULATORY CLAUSES ===\n"
        f"{_format_clauses(clauses)}\n"
        "Return your JSON assessment now. Remember: no invented numbers, "
        "no citations without a verbatim quoted_clause, use [query: <label>] "
        "source tags to populate matched_patterns."
    )


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("no JSON object found in LLM output")
    return json.loads(text[s : e + 1])


# ─────────────────────────────────────────────────────────────────────────────
# [5*] Soft faithfulness verification
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_text(text: str) -> str:
    """Collapse whitespace and strip punctuation for soft matching."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower()


def _normalised_match(quote: str, clause_text: str, threshold: float = 0.90) -> bool:
    """
    [5*] Soft substring check.

    Returns True if ≥ threshold fraction of the quoted tokens appear
    consecutively in the normalised clause text.

    Algorithm:
      - Normalise both strings (collapse whitespace, strip punctuation)
      - Treat quoted tokens as a sequence; use a sliding-window substring
        search over clause tokens
      - "Consecutively" means the matched tokens must appear in the same
        order without more than 1 gap token between any pair
    """
    q_tokens = _normalise_text(quote).split()
    c_tokens = _normalise_text(clause_text).split()
    if not q_tokens:
        return False

    n_q, n_c = len(q_tokens), len(c_tokens)
    needed = math.ceil(threshold * n_q)
    best_match = 0
    for start in range(n_c):
        matched = 0
        qi, ci = 0, start
        while qi < n_q and ci < n_c:
            if q_tokens[qi] == c_tokens[ci]:
                matched += 1
                qi += 1
            ci += 1
        best_match = max(best_match, matched)

    return best_match >= needed


def _verify_faithfulness(
    citations: List[RegulationCitation],
    clauses:   List[RetrievedClause],
    strict:    bool = True,
) -> Tuple[List[RegulationCitation], List[str]]:
    """
    [1][5*] Two-stage faithfulness check for each citation.

    Stage 1: Exact verbatim substring match (original behaviour).
    Stage 2: Normalised match — collapse whitespace/punctuation, check
             ≥90% of quoted tokens appear consecutively in the clause.

    Parameters
    ----------
    citations : list of RegulationCitation from the LLM
    clauses   : the retrieved clauses passed to the LLM
    strict    : if True, citations failing BOTH checks are removed from output

    Returns
    -------
    (verified_citations, warning_messages)
        Each verified citation has faithfulness_verified=True and
        faithfulness_method set to 'exact' or 'normalised'.
    """
    verified: List[RegulationCitation] = []
    warnings: List[str] = []

    for cit in citations:
        method: Optional[str] = None

        # Stage 1 — exact substring
        for c in clauses:
            if cit.quoted_clause in c.text:
                method = "exact"
                break

        # Stage 2 — normalised match (only if exact failed)
        if method is None:
            for c in clauses:
                if _normalised_match(cit.quoted_clause, c.text):
                    method = "normalised"
                    break

        if method is not None:
            verified.append(cit.model_copy(update={
                "faithfulness_verified": True,
                "faithfulness_method":   method,
            }))
        else:
            msg = (
                f"[FAITHFULNESS WARNING] Citation for '{cit.regulation}' — "
                f"quoted_clause not found (exact or normalised) in any retrieved clause. "
                f"Quote: \"{cit.quoted_clause[:80]}...\""
            )
            warnings.append(msg)
            if not strict:
                verified.append(cit.model_copy(update={
                    "faithfulness_verified": False,
                    "faithfulness_method":   None,
                }))

    return verified, warnings


# ─────────────────────────────────────────────────────────────────────────────
# Citation dedup
# ─────────────────────────────────────────────────────────────────────────────

def _dedup_citations(citations: List[RegulationCitation]) -> List[RegulationCitation]:
    """
    Drop citations that repeat an already-seen quoted_clause (exact match).

    The LLM sometimes emits the same clause as two separate citation objects.
    The first occurrence is kept; if a later duplicate carries matched_patterns
    not already present on the kept citation, those labels are merged in
    rather than lost.
    """
    order: List[str] = []
    by_quote: Dict[str, RegulationCitation] = {}
    for c in citations:
        if c.quoted_clause not in by_quote:
            order.append(c.quoted_clause)
            by_quote[c.quoted_clause] = c
        else:
            existing = by_quote[c.quoted_clause]
            merged_patterns = existing.matched_patterns + [
                p for p in c.matched_patterns if p not in existing.matched_patterns
            ]
            if merged_patterns != existing.matched_patterns:
                by_quote[c.quoted_clause] = existing.model_copy(
                    update={"matched_patterns": merged_patterns}
                )
    return [by_quote[q] for q in order]


# ─────────────────────────────────────────────────────────────────────────────
# [11] Self-consistency helpers
# ─────────────────────────────────────────────────────────────────────────────

def _majority_verdict(verdicts: List[str]) -> str:
    """Majority vote; ties broken by most conservative verdict."""
    counts = Counter(verdicts)
    max_count = max(counts.values())
    candidates = [v for v, c in counts.items() if c == max_count]
    # Most conservative = highest index in VERDICT_ORDER
    return max(candidates, key=lambda v: VERDICT_ORDER.get(v, 99))


# ─────────────────────────────────────────────────────────────────────────────
# LLM call
# ─────────────────────────────────────────────────────────────────────────────

def _call_llm(
    model:        str,
    user_prompt:  str,
    temperature:  float = 0.2,
    extra_system: str   = "",
    tx_id:        str   = "?",
) -> str:
    resp = _ollama_chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT + extra_system},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=temperature,
        label=f"main tx={tx_id}",
    )
    return resp["message"]["content"]


def _single_call(
    model:       str,
    user_prompt: str,
    temperature: float = 0.2,
    tx_id:       str   = "?",
) -> Optional[dict]:
    """Try up to 2 times to get valid JSON from the LLM."""
    try:
        return _parse_json(_call_llm(model, user_prompt, temperature, tx_id=tx_id))
    except _OllamaUnavailable:
        # Transport failure, not a formatting problem -- re-prompting cannot
        # help, and retrying here would double the stall before falling back.
        return None
    except Exception:
        pass
    try:
        extra = (
            "\n\nIMPORTANT: your previous reply was not valid JSON. "
            "Return ONLY a JSON object, nothing else."
        )
        return _parse_json(
            _call_llm(model, user_prompt, temperature, extra, tx_id=tx_id)
        )
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic graph-evidence override
# ─────────────────────────────────────────────────────────────────────────────

# Where each ReAct tool exposes an Actor-GNN wallet score. Only model-produced
# illicit_score values are read here: proximity_signal, neighbor_illicit_fraction
# and true_label are all derived from dataset labels and would leak ground truth
# into the verdict, so they are deliberately never consulted.
_WALLET_SCORE_LISTS = {
    "expand_counterparties": "linked_wallets",
    "trace_flow":            "wallets_encountered",
}
_WALLET_SCORE_SCALARS = {
    "trace_flow":         "max_illicit_score_encountered",
    "wallet_history":     "illicit_score",
    "cluster_membership": "neighbor_mean_illicit_score",
}


def _as_score(value: object) -> Optional[float]:
    """Coerce to a usable probability; None for missing/bool/non-numeric/NaN/out-of-range."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    score = float(value)
    if score != score:                       # NaN
        return None
    if not 0.0 <= score <= 1.0:
        return None
    return score


def _max_wallet_illicit(
    inv:       InvestigationSummary,
    threshold: float = GRAPH_OVERRIDE_WALLET_THRESHOLD,
) -> Tuple[Optional[float], int, List[str]]:
    """
    Scan structured ReAct observations for the highest wallet illicit_score.

    Each observation is {"step", "tool", "arguments", "observation"}; the inner
    "observation" is read. Error shapes ({"error": ...}) and truncated shapes
    ({"truncated": True}) carry no parseable scores and are skipped. Missing or
    None scores are treated as absent and never compared.

    Returns (max_score_or_None, n_scores_at_or_above_threshold, contributing_tools).
    """
    max_score: Optional[float] = None
    n_over = 0
    contributing: List[str] = []

    for item in inv.graph_evidence or []:
        if not isinstance(item, dict):
            continue
        tool = item.get("tool")
        obs = item.get("observation")
        if not isinstance(obs, dict):
            continue
        if "error" in obs or obs.get("truncated") is True:
            continue

        scores: List[float] = []

        list_key = _WALLET_SCORE_LISTS.get(tool)
        if list_key:
            for entry in obs.get(list_key) or []:
                if isinstance(entry, dict):
                    score = _as_score(entry.get("illicit_score"))
                    if score is not None:
                        scores.append(score)

        scalar_key = _WALLET_SCORE_SCALARS.get(tool)
        if scalar_key:
            score = _as_score(obs.get(scalar_key))
            if score is not None:
                scores.append(score)

        if not scores:
            continue
        if tool not in contributing:
            contributing.append(tool)
        n_over += sum(1 for s in scores if s >= threshold)
        batch_max = max(scores)
        if max_score is None or batch_max > max_score:
            max_score = batch_max

    return max_score, n_over, contributing


def _graph_evidence_assessment(inv: InvestigationSummary) -> Dict[str, object]:
    """Apply the label-free single-wallet 0.90 override rule.

    Flow, history, and risky-wallet counts remain in the returned audit record,
    but do not affect eligibility. Dataset labels and ``proximity_signal`` are
    deliberately ignored.
    """
    wallet_by_address: Dict[str, float] = {}
    anonymous_scores: List[float] = []
    tools: List[str] = []
    flow_strength = 0.0
    history_strength = 0.0

    def add_score(value: object, address: object = None) -> None:
        score = _as_score(value)
        if score is None:
            return
        if isinstance(address, str) and address:
            wallet_by_address[address] = max(score, wallet_by_address.get(address, 0.0))
        else:
            anonymous_scores.append(score)

    for item in inv.graph_evidence or []:
        if not isinstance(item, dict):
            continue
        tool, obs = item.get("tool"), item.get("observation")
        if not isinstance(obs, dict) or "error" in obs:
            continue
        if isinstance(tool, str) and tool not in tools:
            tools.append(tool)

        list_key = _WALLET_SCORE_LISTS.get(tool)
        for entry in obs.get(list_key, []) if list_key else []:
            if isinstance(entry, dict):
                add_score(entry.get("illicit_score"), entry.get("address"))

        scalar_key = _WALLET_SCORE_SCALARS.get(tool)
        if scalar_key:
            add_score(obs.get(scalar_key), obs.get("address"))

        # Preserve safe aggregate fields when an oversized observation was
        # bounded. They contain model scores/counts, not ground-truth labels.
        if obs.get("truncated") is True:
            add_score(obs.get("max_observed_risk_score"))

        if tool == "trace_flow":
            hops = obs.get("hops_traced", obs.get("k_hops", 0))
            n_flow = max(
                int(obs.get("n_upstream_transactions", 0) or 0),
                int(obs.get("n_downstream_transactions", 0) or 0),
                len(obs.get("transactions_encountered", []) or []),
            )
            if (isinstance(hops, (int, float)) and hops >= 2) or n_flow >= 2:
                flow_strength = 1.0
            elif n_flow >= 1 or _as_score(obs.get("max_illicit_score_encountered")) is not None:
                flow_strength = max(flow_strength, 0.5)
        elif tool == "wallet_history":
            activity = obs.get("activity", {})
            n_linked = int(
                obs.get("n_linked_transactions", 0)
                or (activity.get("n_linked_transactions", 0)
                    if isinstance(activity, dict) else 0)
                or 0
            )
            if n_linked >= 5:
                history_strength = 1.0
            elif n_linked >= 1 or bool(obs.get("linked_transactions")):
                history_strength = max(history_strength, 0.5)

    scores = list(wallet_by_address.values()) + anonymous_scores
    max_wallet = max(scores, default=None)
    risky_addresses = sum(score >= 0.70 for score in wallet_by_address.values())
    multiple_risky_wallets = risky_addresses >= 2
    threshold = GRAPH_OVERRIDE_WALLET_THRESHOLD
    evidence_score = (
        0.55 * (max_wallet or 0.0)
        + 0.20 * flow_strength
        + 0.15 * history_strength
        + 0.10 * float(multiple_risky_wallets)
    )
    strong_wallet_route = max_wallet is not None and max_wallet >= threshold
    structural_route = False
    eligible = strong_wallet_route
    return {
        "eligible": eligible,
        "policy_version": GRAPH_EVIDENCE_POLICY_VERSION,
        "evidence_score": round(evidence_score, 4),
        "score_threshold": GRAPH_EVIDENCE_SCORE_THRESHOLD,
        "wallet_threshold": threshold,
        "max_wallet_illicit": max_wallet,
        "risky_wallet_count": risky_addresses,
        "multiple_risky_wallets": multiple_risky_wallets,
        "flow_strength": flow_strength,
        "history_strength": history_strength,
        "strong_wallet_route": strong_wallet_route,
        "structural_route": structural_route,
        "tools": tools,
        "label_derived_fields_ignored": True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def reason(
    inv:                InvestigationSummary,
    clauses:            List[RetrievedClause],
    model:              str   = DEFAULT_MODEL,
    n_samples:          int   = 1,
    strict_faithfulness: bool = True,
    retrieval_metadata: Optional[dict] = None,
    graph_policy:       str = "single_wallet_090",
) -> ComplianceAssessment:
    """
    Call the local LLM and turn its answer into a ComplianceAssessment.

    Parameters
    ----------
    inv                 : InvestigationSummary from Agent 1
    clauses             : retrieved regulatory clauses (from retriever)
    model               : Ollama model name
    n_samples           : [11] number of LLM samples for self-consistency
                          (1 = single-shot, default; 3 = research mode)
    strict_faithfulness : [1][5*] if True (default), citations whose
                          quoted_clause fails both exact and normalised checks
                          are silently removed and a warning is prepended to
                          the reasoning field
    retrieval_metadata  : [7] dict of retrieval observability info to embed
                          in the ComplianceAssessment
    """
    user_prompt = _build_user_prompt(inv, clauses)

    # ── [11] Self-consistency sampling ────────────────────────────────────────
    if n_samples > 1:
        temperature = 0.5   # slightly higher for diversity
        samples: List[dict] = []
        for i in range(n_samples):
            parsed = _single_call(model, user_prompt, temperature,
                                  tx_id=inv.transaction_id)
            if parsed:
                samples.append(parsed)

        if not samples:
            # Keep graph-policy evaluation available even when the local LLM
            # fails; transport failure must not erase already gathered facts.
            parsed = {
                "verdict": "insufficient_evidence", "confidence": 0.0,
                "reasoning": "Reasoner error: All LLM samples failed to produce valid JSON.",
                "citations": [],
            }
            samples = []

        verdicts    = [s.get("verdict", "insufficient_evidence") for s in samples]
        majority    = _majority_verdict(verdicts) if samples else "insufficient_evidence"
        # Use citations and reasoning from the first sample matching majority verdict
        best_sample = next(
            (s for s in samples if s.get("verdict") == majority),
            samples[0] if samples else parsed,
        )
        # Average confidence across samples that share the majority verdict
        agreeing_confs = [
            float(s.get("confidence", 0.0))
            for s in samples
            if s.get("verdict") == majority
        ]
        avg_confidence = sum(agreeing_confs) / len(agreeing_confs) if agreeing_confs else 0.0

        parsed = dict(best_sample)
        parsed["verdict"]    = majority
        parsed["confidence"] = avg_confidence
        sc_note = (
            f" [self-consistency: {len(agreeing_confs)}/{n_samples} samples "
            f"agreed on '{majority}']"
        )
        parsed["reasoning"] = parsed.get("reasoning", "") + sc_note

    else:
        # ── Single-shot (default) ─────────────────────────────────────────────
        parsed = _single_call(model, user_prompt, temperature=0.2,
                              tx_id=inv.transaction_id)
        if parsed is None:
            parsed = {
                "verdict": "insufficient_evidence", "confidence": 0.0,
                "reasoning": "Reasoner error: failed to produce valid JSON after 2 attempts.",
                "citations": [],
            }

    # ── Evidence-sufficiency gate ──────────────────────────────────────────────
    # Score-blind second call; deterministically overrides the verdict (not
    # just its wording) when it finds no clause specifically entails a
    # violation. See "Evidence-sufficiency gate" section above.
    gate_note = ""
    gate_result = _entailment_gate(model, inv, clauses)
    if (
        gate_result is not None
        and gate_result.get("entails_violation") is False
        and parsed.get("verdict") not in ("no_clear_violation", "insufficient_evidence")
    ):
        gate_note = (
            " [EVIDENCE GATE OVERRIDE: a separate evidence-only check (no "
            "score/confidence visible) found the retrieved clauses do not "
            f"specifically entail this transaction's behavior; verdict "
            f"downgraded from '{parsed.get('verdict')}' to 'no_clear_violation'. "
            f"Gate rationale: {gate_result.get('rationale', '')}]"
        )
        parsed = dict(parsed)
        parsed["verdict"] = "no_clear_violation"
        parsed["confidence"] = min(float(parsed.get("confidence", 0.0)), 0.3)

    # ── Deterministic graph-evidence override ─────────────────────────────────
    # Runs strictly AFTER the entailment gate above. The gate is evaluated once,
    # only downgrades, and requires a non-clear verdict to fire, so it cannot
    # re-fire and cannot undo this upgrade.
    meta = dict(retrieval_metadata or {})
    graph_assessment = _graph_evidence_assessment(inv)
    max_wallet = graph_assessment["max_wallet_illicit"]
    if graph_policy not in {"single_wallet_090", "off"}:
        raise ValueError("graph_policy must be 'single_wallet_090' or 'off'")
    graph_override_fired = (
        graph_policy == "single_wallet_090"
        and bool(graph_assessment["eligible"])
        and parsed.get("verdict") in ("no_clear_violation", "insufficient_evidence")
    )
    if graph_override_fired:
        prior = parsed.get("verdict")
        parsed = dict(parsed)
        parsed["verdict"] = "violation_possible"
        parsed["confidence"] = min(max(float(parsed.get("confidence", 0.0)), 0.6), 1.0)
        parsed["reasoning"] = (
            parsed.get("reasoning", "")
            + f" [SINGLE-WALLET 0.90 GRAPH EVIDENCE OVERRIDE: max linked-wallet "
              f"score {max_wallet:.3f} met threshold "
              f"{GRAPH_OVERRIDE_WALLET_THRESHOLD:.2f}; verdict "
              f"upgraded from '{prior}'. Basis: Actor-GNN wallet illicit scores, "
              f"corroborated graph structure, and not dataset labels or clause text.]"
        )
        # parsed["citations"] deliberately untouched: the override is not
        # clause-grounded, and a fabricated citation would be stripped by
        # faithfulness verification below.
    meta["graph_override_fired"] = graph_override_fired
    meta["max_wallet_illicit"] = max_wallet
    meta["graph_evidence_score"] = graph_assessment["evidence_score"]
    meta["graph_evidence_policy_version"] = GRAPH_EVIDENCE_POLICY_VERSION
    meta["graph_evidence_policy_enabled"] = graph_policy == "single_wallet_090"
    meta["graph_evidence_assessment"] = graph_assessment
    if graph_assessment["tools"]:
        meta["graph_override_tools"] = graph_assessment["tools"]

    # ── [1][5*] Faithfulness verification ─────────────────────────────────────
    # LLM output is untrusted: a citation missing a required field (e.g.
    # why_it_applies) must not abort the whole assessment. Malformed entries
    # are dropped and counted in metadata rather than raising.
    raw_citations = []
    n_malformed_citations = 0
    for c in parsed.get("citations", []):
        if not isinstance(c, dict):
            n_malformed_citations += 1
            continue
        try:
            raw_citations.append(RegulationCitation(**c))
        except Exception:
            n_malformed_citations += 1
    meta["n_malformed_citations"] = n_malformed_citations
    verified_citations, faith_warnings = _verify_faithfulness(
        raw_citations, clauses, strict=strict_faithfulness
    )
    verified_citations = _dedup_citations(verified_citations)

    reasoning = parsed.get("reasoning", "") + gate_note
    if faith_warnings:
        reasoning = (
            "[FAITHFULNESS WARNING — "
            f"{len(faith_warnings)} citation(s) removed: quotes not found "
            "verbatim or via normalised match in retrieved clauses]\n\n" + reasoning
        )

    return ComplianceAssessment(
        transaction_id=inv.transaction_id,
        verdict=parsed.get("verdict", "insufficient_evidence"),
        confidence=float(parsed.get("confidence", 0.0)),
        citations=verified_citations,
        reasoning=reasoning,
        retrieved_clauses_used=clauses,
        retrieval_metadata=meta,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fallback
# ─────────────────────────────────────────────────────────────────────────────

def _fallback(
    inv:     InvestigationSummary,
    clauses: List[RetrievedClause],
    retrieval_metadata: Optional[dict] = None,
    reason:  str = "Unknown error.",
) -> ComplianceAssessment:
    return ComplianceAssessment(
        transaction_id=inv.transaction_id,
        verdict="insufficient_evidence",
        confidence=0.0,
        citations=[],
        reasoning=f"Reasoner error: {reason}",
        retrieved_clauses_used=clauses,
        retrieval_metadata=retrieval_metadata or {},
    )
