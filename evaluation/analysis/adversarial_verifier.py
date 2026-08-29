"""
P3 — Adversarial verifier
=========================
A second-pass agent that CHALLENGES the investigator's verdict, to test robustness.

Given an InvestigationResult (verdict + trace + citations) it:

  1. Takes a DECORRELATED evidence view — deliberately NOT the one the investigator
     leaned on, so the verifier can't just echo the same base-model bias:
        investigator used wallet tools (wallet_history/cluster_membership)
              -> verifier weighs the FLOW / COUNTERPARTY view + the citations
        investigator used flow tools (trace_flow/expand_counterparties)
              -> verifier weighs the WALLET view + the citations
        both graph views used, or none (single_pass)
              -> verifier RE-CHECKS the regulatory citations independently
     (See select_counter_view.)
  2. Produces: agree/disagree, a confidence, and a one-line challenge reason.
  3. Records GROUND-TRUTH correlation, NOT raw agreement — two same-base-model agents
     share bias, so raw agreement is uninformative. The hard cases are all GT-illicit,
     so the honest question is: WHEN THE VERIFIER AGREES, IS THE VERDICT ACTUALLY RIGHT?
     compute_metrics reports P(correct | agree) and P(correct | disagree).

Adjudication is an injectable callable (`adjudicate`, like the investigator's reason_fn):
the default calls the LLM (Ollama); tests inject a deterministic stub so the pipeline is
verifiable WITHOUT Ollama. The verifier never sees ground-truth labels.

CONSUMES results/recovery_results.json (Arm A records). NOTE: those records currently store
`verdict` + `tools_used` but NOT `citations`, so the citation-recheck lens degrades on the
batch until evaluation/builders/build_recovery_experiment.py also persists assessment.citations (flagged below).

Usage:
    # batch over Arm A records (needs Ollama for the real adjudicator):
    python -m evaluation.analysis.adversarial_verifier --input results/recovery_results.json --out results/verifier_results.json
    # single full InvestigationResult JSON (run_investigation.py --output):
    python -m evaluation.analysis.adversarial_verifier --investigation some_trace.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, List, Optional

from pydantic import BaseModel

FLAG_VERDICTS = {"violation_likely", "violation_possible"}
WALLET_TOOLS = {"wallet_history", "cluster_membership"}
FLOW_TOOLS = {"trace_flow", "expand_counterparties"}


# ── Verifier output ───────────────────────────────────────────────────────────

class VerifierChallenge(BaseModel):
    transaction_id: str
    investigator_verdict: str
    investigator_flagged: bool               # verdict in FLAG_VERDICTS
    counter_view: str                        # flow_counterparty | wallet | citation_recheck
    examined: List[str]                      # complementary tools / citation regulations weighed
    verifier_agrees: bool
    verifier_confidence: float
    challenge_reason: str
    gt_illicit: Optional[bool] = None        # hard cases: True by construction
    verdict_correct: Optional[bool] = None   # vs GT (illicit) — only when gt known


# ── Decorrelation ─────────────────────────────────────────────────────────────

def select_counter_view(tools_used: List[str]) -> str:
    """Pick the evidence lens the investigator did NOT lean on."""
    t = set(tools_used or [])
    if (t & WALLET_TOOLS) and not (t & FLOW_TOOLS):
        return "flow_counterparty"
    if (t & FLOW_TOOLS) and not (t & WALLET_TOOLS):
        return "wallet"
    return "citation_recheck"   # both graph views, or none (single_pass): decorrelate on law


_VIEW_INSTRUCTION = {
    "flow_counterparty": ("The investigator leaned on WALLET-level tools. Judge this verdict "
                          "instead from the TRANSACTION FLOW and COUNTERPARTY structure and the "
                          "cited regulations. Do NOT defer to any wallet score."),
    "wallet": ("The investigator leaned on FLOW/COUNTERPARTY tools. Judge this verdict instead "
               "from the WALLET behaviour and the cited regulations. Do NOT defer to the flow "
               "narrative."),
    "citation_recheck": ("Re-check the REGULATORY CITATIONS independently: do the quoted clauses "
                         "actually establish a violation for this activity, or are they generic "
                         "obligations? Judge the verdict on the law alone, ignoring any score."),
}


def _citation_lines(citations: List[dict]) -> str:
    if not citations:
        return "(no citations were recorded for this verdict)"
    out = []
    for c in citations[:8]:
        reg = c.get("regulation", "?")
        q = (c.get("quoted_clause") or "")[:180]
        out.append(f"- {reg}: \"{q}\"")
    return "\n".join(out)


# ── Adjudication (injectable; default = LLM) ──────────────────────────────────

ADVERSARIAL_SYSTEM = """\
You are an ADVERSARIAL compliance reviewer. Another agent produced a verdict on a \
financial transaction. Your job is to CHALLENGE it from a different evidence angle, not \
to rubber-stamp it. Assume the first agent may be wrong.

Rules:
- You are NEVER given ground-truth labels; do not guess or invent them.
- Judge ONLY from the evidence view you are told to use, plus the cited regulations.
- Disagree if that independent view does not support the verdict.

Respond with a single JSON object and nothing else:
{"agree": <true|false>, "confidence": <0.0-1.0>, "reason": "<one sentence>"}
"""


def _build_challenge_prompt(verdict: str, counter_view: str, citations: List[dict]) -> str:
    return (
        f"Investigator verdict to challenge: {verdict}\n\n"
        f"Your assigned evidence view: {counter_view}\n{_VIEW_INSTRUCTION[counter_view]}\n\n"
        f"Regulatory citations the investigator relied on:\n{_citation_lines(citations)}\n\n"
        "Return your JSON judgement now."
    )


def llm_adjudicate(model: str) -> Callable[[str, str, List[dict]], dict]:
    """Default adjudicator: one Ollama call. Imported lazily so the module loads w/o ollama."""
    def _adj(verdict: str, counter_view: str, citations: List[dict]) -> dict:
        import ollama
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": ADVERSARIAL_SYSTEM},
                {"role": "user", "content": _build_challenge_prompt(verdict, counter_view, citations)},
            ],
            format="json",
            options={"temperature": 0.2},
        )
        data = json.loads(resp["message"]["content"])
        return {"agree": bool(data.get("agree", True)),
                "confidence": float(data.get("confidence", 0.0)),
                "reason": str(data.get("reason", ""))[:200]}
    return _adj


# ── Normalise inputs (full InvestigationResult, or a recovery Arm-A record) ────

def _extract(obj: Any) -> tuple[str, str, List[str], List[dict]]:
    """Return (tx_id, verdict, tools_used, citations) from any accepted shape."""
    if hasattr(obj, "assessment"):  # pydantic InvestigationResult
        return (obj.transaction_id, obj.assessment.verdict,
                list(obj.trace.unique_tools_used),
                [c.model_dump() for c in obj.assessment.citations])
    if isinstance(obj, dict) and "assessment" in obj:  # InvestigationResult JSON
        a, tr = obj["assessment"], obj.get("trace", {})
        return (obj.get("transaction_id", a.get("transaction_id", "?")),
                a.get("verdict", "insufficient_evidence"),
                list(tr.get("unique_tools_used", [])),
                a.get("citations", []) or [])
    if isinstance(obj, dict) and "verdict" in obj:  # recovery Arm-A record
        return (obj.get("tx_id", "?"), obj["verdict"],
                list(obj.get("tools_used", [])),
                obj.get("citations", []) or [])   # citations absent today -> []
    raise ValueError("unrecognised input shape for adversarial verifier")


# ── Core ──────────────────────────────────────────────────────────────────────

def verify_one(obj: Any, *, gt_illicit: Optional[bool] = None,
               adjudicate: Optional[Callable[[str, str, List[dict]], dict]] = None,
               model: str = "llama3.1:8b") -> VerifierChallenge:
    tx_id, verdict, tools_used, citations = _extract(obj)
    flagged = verdict in FLAG_VERDICTS
    view = select_counter_view(tools_used)
    examined = (sorted(FLOW_TOOLS) if view == "flow_counterparty"
                else sorted(WALLET_TOOLS) if view == "wallet"
                else [c.get("regulation", "?") for c in citations] or ["(no citations)"])

    adj = adjudicate or llm_adjudicate(model)
    out = adj(verdict, view, citations)

    verdict_correct = None
    if gt_illicit is not None:
        # GT illicit -> correct iff the investigator flagged it
        verdict_correct = (flagged == gt_illicit)

    return VerifierChallenge(
        transaction_id=tx_id,
        investigator_verdict=verdict,
        investigator_flagged=flagged,
        counter_view=view,
        examined=examined,
        verifier_agrees=bool(out["agree"]),
        verifier_confidence=float(out["confidence"]),
        challenge_reason=out["reason"],
        gt_illicit=gt_illicit,
        verdict_correct=verdict_correct,
    )


def compute_metrics(challenges: List[VerifierChallenge]) -> dict:
    """
    Honest metric: does verifier agreement track GT correctness?
    (Raw agreement rate is uninformative — shared base-model bias.)
    """
    labelled = [c for c in challenges if c.verdict_correct is not None]
    agree = [c for c in labelled if c.verifier_agrees]
    disagree = [c for c in labelled if not c.verifier_agrees]

    def frac(subset, pred):
        n = len(subset)
        k = sum(1 for c in subset if pred(c))
        return {"n": n, "k": k, "rate": (k / n) if n else None}

    return {
        "n_total": len(challenges),
        "n_gt_labelled": len(labelled),
        "when_agree": {  # of cases the verifier agreed on, how often was the verdict RIGHT?
            **frac(agree, lambda c: c.verdict_correct),
            "meaning": "P(verdict correct | verifier agrees)",
        },
        "when_disagree": {  # of cases it challenged, how often was the verdict WRONG?
            **frac(disagree, lambda c: not c.verdict_correct),
            "meaning": "P(verdict wrong | verifier disagrees) — the challenge's value",
        },
        "raw_agreement_rate_DO_NOT_HEADLINE": (
            sum(1 for c in labelled if c.verifier_agrees) / len(labelled) if labelled else None
        ),
    }


def _print_metrics(m: dict) -> None:
    a, d = m["when_agree"], m["when_disagree"]
    def pct(x): return "n/a" if x["rate"] is None else f"{x['rate']:.0%}"
    print(f"\nADVERSARIAL VERIFIER — GT-conditioned (n={m['n_gt_labelled']} labelled)")
    print(f"  P(verdict correct | verifier AGREES)   : {pct(a)}  ({a['k']}/{a['n']})")
    print(f"  P(verdict wrong   | verifier DISAGREES): {pct(d)}  ({d['k']}/{d['n']})")
    print(f"  (raw agreement rate {m['raw_agreement_rate_DO_NOT_HEADLINE']} is NOT the headline "
          "— shared base-model bias)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None,
                    help="results/recovery_results.json (Arm A records; all GT-illicit hard cases).")
    ap.add_argument("--investigation", default=None,
                    help="A single InvestigationResult JSON (run_investigation.py --output).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="llama3.1:8b")
    args = ap.parse_args()

    challenges: List[VerifierChallenge] = []
    if args.investigation:
        obj = json.loads(Path(args.investigation).read_text())
        challenges.append(verify_one(obj, gt_illicit=None, model=args.model))
    elif args.input:
        payload = json.loads(Path(args.input).read_text())
        records = payload.get("results", payload) if isinstance(payload, dict) else payload
        for rec in records:
            arm = rec.get("arm_A_full_investigation")
            if not arm:
                continue
            # hard cases are GT-illicit by construction of data/hard_cases.json
            challenges.append(verify_one({**arm, "tx_id": rec["tx_id"]},
                                         gt_illicit=True, model=args.model))
    else:
        ap.error("give --input or --investigation")

    metrics = compute_metrics(challenges)
    _print_metrics(metrics)
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"metrics": metrics, "challenges": [c.model_dump() for c in challenges]}, indent=2))
        print(f"\nWrote {len(challenges)} challenges -> {args.out}")


if __name__ == "__main__":
    main()
