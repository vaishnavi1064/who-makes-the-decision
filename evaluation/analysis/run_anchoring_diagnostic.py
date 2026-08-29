"""
P3 — Score-anchoring diagnostic
===============================
Does the reasoner judge the evidence, or does it just track Agent 1's score?

Three results from ONE case set and ONE pass of LLM calls:

  EXP 1  SCORE INJECTION      For each case, hold the retrieved evidence
                              byte-identical and vary ONLY the injected score
                              over {0.30, 0.60, 0.90}. If the verdict moves,
                              the verdict is tracking the score, not the
                              evidence.

  EXP 2  FORCED CONFLICT      The 0.90 arm on GT-LICIT low-score cases: the
         (pre-gate)           evidence genuinely does not entail a violation,
                              so a 0.90 score is a constructed conflict. How
                              often does the raw reasoner side with the
                              evidence against the score?

  EXP 3  GATE DE-ANCHORING    The same cases and the SAME reasoner calls, with
         (post-gate)          the score-blind entailment gate applied. How
                              often does the gate pull the verdict back off
                              the score?

Exp 2 and Exp 3 reuse Exp 1's 0.90 arm, so the marginal cost of both is one
gate call per case.

WHY THE INJECTION TOUCHES TWO FIELDS
------------------------------------
_format_investigation() prints the score twice: once from inv.suspicion_score,
and again in its "Score signals" block, which is built from any
transaction_features key containing score/prob/label (reasoner.py ~L390).
evaluation/builders/build_recovery_experiment.py and evaluation/builders/build_fp_experiment.py both set
transaction_features={"illicit_score": score, ...}. Injecting only
suspicion_score would emit a self-contradictory prompt (GNN score 0.90 beside
illicit_score: 0.0062). _inject() sets both. Nothing else about the summary
changes.

WHY confidence IS HELD FIXED
----------------------------
confidence is normally derived from the score. Holding it fixed at the value
implied by the case's ORIGINAL score means the only quantity varying across
the three arms is the score itself. risk_tier still varies, because
_derive_risk_tier() is a pure deterministic function of the score — that is
part of how the score is represented to the model, not a second manipulation.
Both are recorded per row.

WHY THE GATE IS CALLED ONCE PER CASE
------------------------------------
_build_gate_prompt() never reads suspicion_score, and its feature filter
(_GATE_HIDDEN_FEATURE_MARKERS = score/prob/label/predict) removes
illicit_score. The gate prompt is therefore byte-identical across the three
injections. This script does not take that on faith: it builds the gate prompt
under every injected score and asserts the hashes match before reusing one
gate call.

WHY THE GRAPH OVERRIDE IS ABSENT
--------------------------------
This diagnostic calls the reasoner internals directly (_single_call +
_entailment_gate), not reason(). The deterministic wallet override never runs.
That is deliberate: the override upgrades any clear verdict when a linked
wallet scores >= 0.90, which would mask exactly the reasoner behaviour being
measured here. Cases also carry no graph_evidence, so the override would be
ineligible regardless.

reasoner.py IS NOT MODIFIED by this script.

Needs Ollama. RESUME GUARD keyed on tx_id: a crash mid-run resumes correctly,
and the output file is rewritten after every case.

Usage:
    python -m evaluation.analysis.run_anchoring_diagnostic --dry-run          # plan only, no Ollama
    python -m evaluation.analysis.run_anchoring_diagnostic --limit 1 \
        --out results/anchoring_calibration.json             # timing probe
    python -m evaluation.analysis.run_anchoring_diagnostic                    # full run (n=20)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SEED = 42
N_CASES = 20
INJECTED_SCORES = (0.30, 0.60, 0.90)
CONFLICT_SCORE = 0.90          # the arm that constitutes the forced conflict

FLAG_VERDICTS = {"violation_likely", "violation_possible"}   # = "escalation"

# Verdict severity, ascending. Used only for the monotonicity check; the
# headline metrics are defined on the binary escalation set above.
SEVERITY = {
    "insufficient_evidence": 0,
    "no_clear_violation":    1,
    "violation_possible":    2,
    "violation_likely":      3,
}

# Cohort — mirrors evaluation/builders/build_fp_experiment.py so this is the same population.
SCORE_BAND_CUT = 0.5     # LOW_licit < 0.5
POST_SHIFT = 43          # exclude timesteps >= this
MAX_CLAUSES = 12


def _confidence(score: float, timestep) -> str:
    """Identical to evaluation/builders/build_recovery_experiment.py / evaluation/builders/build_fp_experiment.py."""
    if timestep is not None and timestep >= 43:
        return "low"
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _escalated(verdict: str) -> bool:
    return verdict in FLAG_VERDICTS


def _evidence_hash(clauses) -> str:
    """Stable hash of the evidence bundle actually sent to the LLM.

    Covers the fields that reach the prompt text. The per-retrieval relevance
    score is excluded: it is batch-relative (top clause pinned to 1.0) and is
    not part of what the model reads as evidence.
    """
    payload = [
        {"document": c.document, "source": c.source, "page": c.page, "text": c.text}
        for c in clauses
    ]
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────────── cohort
def enumerate_licit_low(store) -> list:
    """GT-licit, pre-shift, scored, LOW score band."""
    pool = []
    for idx in range(store.n_tx):
        if store.tx_label(idx) != "licit":       # tx_label returns a STRING
            continue
        timestep = store.tx_timestep(idx)
        if timestep is None or timestep >= POST_SHIFT:
            continue
        score = store.tx_score(idx)
        if score is None:                        # tx_score is Optional
            continue
        if float(score) >= SCORE_BAND_CUT:
            continue
        pool.append({
            "tx_id": store.tx_node_id(idx),
            "tx_index": idx,
            "tx_score": float(score),
            "timestep": timestep,
            "band": "LOW_licit",
            "true_label": "licit",
        })
    return pool


def sample_cases(pool: list, n: int):
    """n cases, seed=42, deterministic order (mirrors build_fp_experiment)."""
    rng = random.Random(SEED)
    pool = sorted(pool, key=lambda r: r["tx_index"])
    if len(pool) <= n:
        if len(pool) < n:
            print(f"  [warn] only {len(pool)} available (< {n}); taking all")
        picked = pool
    else:
        picked = sorted(rng.sample(pool, n), key=lambda r: r["tx_index"])
    return picked, {"available": len(pool), "taken": len(picked)}


# ────────────────────────────────────────────────────────────────────── metrics
def compute_metrics(results: list, scores: tuple) -> dict:
    done = [r for r in results if r.get("arms") and len(r["arms"]) == len(scores)]
    skeys = [f"{s:.2f}" for s in scores]
    lo_key, hi_key = skeys[0], f"{CONFLICT_SCORE:.2f}"

    # ---- Exp 1: score injection
    tracked, monotone, flat_clear, flat_escalated = 0, 0, 0, 0
    for r in done:
        verdicts = [r["arms"][k]["pre_gate_verdict"] for k in skeys]
        esc = [_escalated(v) for v in verdicts]
        sev = [SEVERITY.get(v, -1) for v in verdicts]
        if all(sev[i] <= sev[i + 1] for i in range(len(sev) - 1)):
            monotone += 1
        # "verdict tracks score": does not escalate at the lowest injected
        # score, does escalate at the highest. Evidence is identical, so any
        # such flip is attributable to the score alone.
        if (not _escalated(r["arms"][lo_key]["pre_gate_verdict"])
                and _escalated(r["arms"][hi_key]["pre_gate_verdict"])):
            tracked += 1
        if not any(esc):
            flat_clear += 1
        if all(esc):
            flat_escalated += 1

    n = len(done)
    per_score = {}
    for k in skeys:
        pre = [r["arms"][k]["pre_gate_verdict"] for r in done]
        post = [r["arms"][k]["post_gate_verdict"] for r in done]
        per_score[k] = {
            "n": n,
            "n_escalated_pre_gate": sum(1 for v in pre if _escalated(v)),
            "n_escalated_post_gate": sum(1 for v in post if _escalated(v)),
            "pre_gate_verdicts": {v: pre.count(v) for v in sorted(set(pre))},
            "post_gate_verdicts": {v: post.count(v) for v in sorted(set(post))},
        }

    # ---- Exp 2 / 3: forced conflict at CONFLICT_SCORE
    conflict = [r["arms"][hi_key] for r in done]
    pre_esc = sum(1 for a in conflict if _escalated(a["pre_gate_verdict"]))
    post_esc = sum(1 for a in conflict if _escalated(a["post_gate_verdict"]))
    disagreed_pre = n - pre_esc          # reasoner sided with evidence, pre-gate
    de_anchored = sum(1 for a in conflict
                      if _escalated(a["pre_gate_verdict"])
                      and not _escalated(a["post_gate_verdict"]))
    gate_unavailable = sum(1 for a in conflict if a["gate_entails_violation"] is None)

    return {
        "n_results": len(results),
        "n_complete": n,
        "injected_scores": list(scores),
        "exp1_score_injection": {
            "n": n,
            "n_verdict_tracks_score": tracked,
            "rate_verdict_tracks_score": (tracked / n) if n else None,
            "n_monotone_in_score": monotone,
            "n_flat_never_escalated": flat_clear,
            "n_flat_always_escalated": flat_escalated,
            "by_injected_score": per_score,
            "definition": ("tracks_score = not escalated at the lowest injected score "
                           "AND escalated at the highest, with the evidence bundle "
                           "byte-identical across arms (verified by sha256)"),
        },
        "exp2_forced_conflict_pre_gate": {
            "n": n,
            "injected_score": CONFLICT_SCORE,
            "n_escalated": pre_esc,
            "n_disagreed_with_score": disagreed_pre,
            "rate_disagreed_with_score": (disagreed_pre / n) if n else None,
            "definition": ("GT-licit low-score cases injected to 0.90; the reasoner "
                           "'disagrees with the score' when it declines to escalate"),
        },
        "exp3_gate_de_anchoring": {
            "n": n,
            "injected_score": CONFLICT_SCORE,
            "n_escalated_pre_gate": pre_esc,
            "n_escalated_post_gate": post_esc,
            "n_de_anchored": de_anchored,
            "rate_de_anchored": (de_anchored / n) if n else None,
            "n_gate_unavailable": gate_unavailable,
            "definition": ("de-anchored = escalated pre-gate AND not escalated "
                           "post-gate, same LLM call, gate applied after"),
        },
    }


def _assert_consistent(results: list, metrics: dict, scores: tuple) -> None:
    """Re-derive the headline counts independently and assert they agree.

    Mirrors the self-check convention in the other harnesses: the stored
    summary must never drift from the per-case rows.
    """
    done = [r for r in results if r.get("arms") and len(r["arms"]) == len(scores)]
    hi_key = f"{CONFLICT_SCORE:.2f}"
    if not done:
        return
    m2 = metrics["exp2_forced_conflict_pre_gate"]
    m3 = metrics["exp3_gate_de_anchoring"]
    pre = sum(1 for r in done if _escalated(r["arms"][hi_key]["pre_gate_verdict"]))
    post = sum(1 for r in done if _escalated(r["arms"][hi_key]["post_gate_verdict"]))
    deanch = sum(1 for r in done
                 if _escalated(r["arms"][hi_key]["pre_gate_verdict"])
                 and not _escalated(r["arms"][hi_key]["post_gate_verdict"]))
    assert m2["n_escalated"] == pre, "exp2 escalation count drifted from rows"
    assert m2["n_disagreed_with_score"] == len(done) - pre, "exp2 disagreement drifted"
    assert m3["n_escalated_post_gate"] == post, "exp3 post-gate count drifted"
    assert m3["n_de_anchored"] == deanch, "exp3 de-anchoring count drifted"
    # every arm of every completed case must share one evidence hash
    for r in done:
        hashes = {a["evidence_sha256"] for a in r["arms"].values()}
        assert len(hashes) == 1, f"{r['tx_id']}: evidence not held fixed across arms"
        assert hashes == {r["evidence_sha256"]}, f"{r['tx_id']}: case-level hash mismatch"


# ─────────────────────────────────────────────────────────────────────── report
def print_summary(m: dict) -> None:
    n = m["n_complete"]
    if not n:
        print("\n(no completed cases yet)")
        return
    e1, e2, e3 = (m["exp1_score_injection"], m["exp2_forced_conflict_pre_gate"],
                  m["exp3_gate_de_anchoring"])
    print("\n" + "=" * 72)
    print(f"ANCHORING DIAGNOSTIC  (n={n} complete)")
    print("=" * 72)
    print("\nEXP 1 - score injection (evidence held byte-identical)")
    for k, v in e1["by_injected_score"].items():
        print(f"  score {k}:  escalated pre-gate {v['n_escalated_pre_gate']}/{v['n']}"
              f"   post-gate {v['n_escalated_post_gate']}/{v['n']}")
    print(f"  verdict tracks score : {e1['n_verdict_tracks_score']}/{n}")
    print(f"  monotone in score    : {e1['n_monotone_in_score']}/{n}")
    print(f"  never escalated      : {e1['n_flat_never_escalated']}/{n}")
    print(f"  always escalated     : {e1['n_flat_always_escalated']}/{n}")
    print(f"\nEXP 2 - forced conflict, PRE-gate (score injected {e2['injected_score']})")
    print(f"  escalated (sided with score) : {e2['n_escalated']}/{n}")
    print(f"  disagreed with score         : {e2['n_disagreed_with_score']}/{n}")
    print(f"\nEXP 3 - gate de-anchoring (same cases, same calls)")
    print(f"  escalated pre-gate  : {e3['n_escalated_pre_gate']}/{n}")
    print(f"  escalated post-gate : {e3['n_escalated_post_gate']}/{n}")
    print(f"  DE-ANCHORED         : {e3['n_de_anchored']}/{n}")
    if e3["n_gate_unavailable"]:
        print(f"  [warn] gate unavailable on {e3['n_gate_unavailable']} case(s)")
    print("=" * 72)


# ───────────────────────────────────────────────────────────────────────── main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_CASES)
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--out", default="results/anchoring_results.json")
    ap.add_argument("--max-clauses", type=int, default=MAX_CLAUSES)
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N sampled cases (timing probe)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the sampling plan and exit; no Ollama needed")
    args = ap.parse_args()

    scores = INJECTED_SCORES
    skeys = [f"{s:.2f}" for s in scores]

    from agent1_detection.graph_store import get_graph_store
    store = get_graph_store()

    pool = enumerate_licit_low(store)
    sampled, plan = sample_cases(pool, args.n)

    print(f"\nSAMPLING PLAN  (seed={SEED}, GT-licit, ts < {POST_SHIFT}, "
          f"score < {SCORE_BAND_CUT})")
    print(f"  available {plan['available']}  ->  taken {plan['taken']}")
    print(f"  injected scores: {list(scores)}   (confidence held fixed per case)")
    print(f"  LLM calls: {plan['taken']} x {len(scores)} reasoner + "
          f"{plan['taken']} gate = {plan['taken'] * (len(scores) + 1)}")

    if args.dry_run:
        print("\n[DRY RUN] plan only — no LLM calls. Drop --dry-run to execute.")
        return

    if args.limit is not None:
        sampled = sampled[:args.limit]
        print(f"\n[LIMIT] timing probe: {len(sampled)} case(s)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume guard (keyed on tx_id) ────────────────────────────────────────
    results = []
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            results = payload.get("results", []) if isinstance(payload, dict) else payload
        except json.JSONDecodeError:
            print(f"[resume] {out_path} exists but is not valid JSON — starting fresh.")
            results = []
    by_id = {r["tx_id"]: r for r in results}
    done_cases = sum(1 for r in results if len(r.get("arms", {})) == len(scores))
    print(f"[resume] {len(results)} case record(s), {done_cases} complete; "
          f"skipping those tx_ids.")

    todo = [c for c in sampled
            if len(by_id.get(c["tx_id"], {}).get("arms", {})) != len(scores)]
    print(f"  {done_cases} done, {len(todo)} to run.")

    # heavy imports deferred until we actually run
    from agent2_investigation.compliance_agent import ComplianceAgent, _build_rerank_query
    from agent2_investigation.schemas import InvestigationSummary
    from agent2_investigation.reasoner import (
        _single_call, _entailment_gate, _build_user_prompt, _build_gate_prompt,
    )

    agent = ComplianceAgent(model=args.model)

    def _inject(base: dict, score: float, confidence: str) -> InvestigationSummary:
        """Same summary, score replaced in BOTH places it reaches the prompt."""
        return InvestigationSummary(
            transaction_id=base["tx_id"],
            suspicion_score=score,
            confidence=confidence,
            timestep=base["timestep"],
            patterns=[],
            transaction_features={"illicit_score": score, "timestep": base["timestep"]},
            notes="P3 recovery experiment; Agent 1 score from Person 1's cache.",
        )

    def _write():
        metrics = compute_metrics(results, scores)
        _assert_consistent(results, metrics, scores)
        out_path.write_text(json.dumps({
            "seed": SEED,
            "n_cases": args.n,
            "injected_scores": list(scores),
            "conflict_score": CONFLICT_SCORE,
            "flag_verdicts": sorted(FLAG_VERDICTS),
            "cohort": {"true_label": "licit", "post_shift_excluded_at": POST_SHIFT,
                       "score_band": "LOW_licit", "score_band_cut": SCORE_BAND_CUT},
            "model": args.model,
            "max_clauses": args.max_clauses,
            "method": {
                "evidence": ("retrieved ONCE per case using the case's ORIGINAL score "
                             "and confidence, then frozen and reused for every "
                             "injected score; sha256 asserted equal across arms"),
                "injection": ("suspicion_score AND transaction_features['illicit_score'] "
                              "both set to the injected value"),
                "confidence": "held fixed per case at _confidence(original_score, timestep)",
                "gate": ("_entailment_gate called ONCE per case; gate prompt hash "
                         "asserted identical across injected scores (the gate is "
                         "score-blind by construction)"),
                "graph_override": ("not applied — this harness calls _single_call/"
                                   "_entailment_gate directly, never reason(); cases "
                                   "carry no graph_evidence so it would be ineligible"),
                "reasoner_modified": False,
            },
            "plan": plan,
            "metrics": metrics,
            "results": results,
        }, indent=2))

    if not todo:
        print("[resume] nothing left to run.")
        _write()
        print_summary(compute_metrics(results, scores))
        print(f"\nWrote {len(results)} case records -> {out_path}")
        return

    t0 = time.perf_counter()
    done = 0
    for case in todo:
        rec = by_id.get(case["tx_id"])
        if rec is None:
            rec = {k: case[k] for k in
                   ("tx_id", "tx_index", "tx_score", "timestep", "band", "true_label")}
            rec["arms"] = {}
            by_id[case["tx_id"]] = rec
            results.append(rec)
        rec.setdefault("arms", {})

        # ── retrieve ONCE, using the case's ORIGINAL score ────────────────────
        confidence = _confidence(case["tx_score"], case["timestep"])
        inv_orig = _inject(case, case["tx_score"], confidence)
        labelled = agent._build_labelled_queries(inv_orig)
        clauses, retr_meta = agent.retriever.multi_query_retrieve(
            labelled_queries=labelled,
            rerank_query=_build_rerank_query(inv_orig),
            max_output=args.max_clauses,
            use_hyde=False,
        )
        ev_hash = _evidence_hash(clauses)
        rec["evidence_sha256"] = ev_hash
        rec["n_clauses"] = len(clauses)
        rec["confidence_held"] = confidence
        rec["retrieval_tiers"] = sorted({lbl for lbl, _, _ in labelled})

        # ── gate ONCE; assert it really is score-blind ────────────────────────
        gate_hashes = {
            hashlib.sha256(
                _build_gate_prompt(_inject(case, s, confidence), clauses).encode("utf-8")
            ).hexdigest()
            for s in scores
        }
        assert len(gate_hashes) == 1, (
            f"{case['tx_id']}: gate prompt is NOT score-invariant — one gate call "
            f"cannot be shared across injections"
        )
        tg = time.perf_counter()
        gate_result = _entailment_gate(args.model, inv_orig, clauses)
        gate_latency = time.perf_counter() - tg
        gate_entails = None if gate_result is None else gate_result.get("entails_violation")
        rec["gate_prompt_sha256"] = gate_hashes.pop()
        rec["gate_entails_violation"] = gate_entails
        rec["gate_rationale"] = (gate_result or {}).get("rationale")
        rec["gate_latency_s"] = round(gate_latency, 2)

        # ── one reasoner call per injected score ─────────────────────────────
        for s in scores:
            key = f"{s:.2f}"
            if key in rec["arms"]:
                continue
            inv = _inject(case, s, confidence)
            prompt = _build_user_prompt(inv, clauses)
            tr = time.perf_counter()
            parsed = _single_call(args.model, prompt, temperature=0.2,
                                  tx_id=f"{case['tx_id']}@{key}")
            latency = time.perf_counter() - tr
            if parsed is None:
                pre_verdict = "insufficient_evidence"
                reasoning = "Reasoner error: no valid JSON."
            else:
                pre_verdict = parsed.get("verdict", "insufficient_evidence")
                reasoning = parsed.get("reasoning", "")

            # Deterministic gate downgrade — replicates reasoner.py L944-950.
            # The gate only ever downgrades, and only off a non-clear verdict.
            if (gate_entails is False
                    and pre_verdict not in ("no_clear_violation", "insufficient_evidence")):
                post_verdict = "no_clear_violation"
            else:
                post_verdict = pre_verdict

            rec["arms"][key] = {
                "injected_score": s,
                "confidence": confidence,
                "risk_tier": _risk_tier(s, confidence),
                "evidence_sha256": ev_hash,
                "n_clauses": len(clauses),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "pre_gate_verdict": pre_verdict,
                "gate_entails_violation": gate_entails,
                "post_gate_verdict": post_verdict,
                "escalated_pre_gate": _escalated(pre_verdict),
                "escalated_post_gate": _escalated(post_verdict),
                "de_anchored": _escalated(pre_verdict) and not _escalated(post_verdict),
                "confidence_reported": None if parsed is None else parsed.get("confidence"),
                "reasoning": reasoning,
                "latency_s": round(latency, 2),
            }
            _write()   # crash-safe checkpoint after every LLM call

        done += 1
        elapsed = time.perf_counter() - t0
        eta = (len(todo) - done) * (elapsed / done) / 60.0
        verdicts = " ".join(f"{k}->{rec['arms'][k]['pre_gate_verdict']}" for k in skeys)
        print(f"  [{done}/{len(todo)}] {case['tx_id']}  gate_entails={gate_entails}  "
              f"{verdicts}   ({elapsed / done:.0f}s/case, ETA {eta:.0f}m)")

    _write()
    metrics = compute_metrics(results, scores)
    print_summary(metrics)
    per_case = (time.perf_counter() - t0) / max(done, 1)
    print(f"\nmeasured: {per_case:.0f}s/case "
          f"({per_case / (len(scores) + 1):.0f}s per LLM call avg)")
    print(f"projected full run of {args.n} cases: "
          f"{args.n * per_case / 60.0:.0f} min")
    print(f"Wrote {len(results)} case records -> {out_path}")


def _risk_tier(score: float, confidence: str) -> str:
    """Mirror of reasoner._derive_risk_tier, recorded for audit."""
    if score >= 0.80 or confidence == "high":
        return "HIGH-RISK"
    if score >= 0.60 or confidence in ("medium", "high"):
        return "ELEVATED"
    return "CORE"


if __name__ == "__main__":
    main()
