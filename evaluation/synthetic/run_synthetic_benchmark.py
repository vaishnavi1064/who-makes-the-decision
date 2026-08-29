"""
P3 — Synthetic typology benchmark runner (Stage 3)
==================================================
Runs the REAL gated Agent 2 investigator over planted synthetic typologies and
records, per planted root, BOTH:
  (a) PRE-GATE  pattern_surfaced — did the tools surface the planted illicit signal?
      (from trace.steps[].observation: wallet illicit_scores, trace max score,
      proximity_signal, fan-out), AND
  (b) POST-GATE verdict — did the entailment gate let it through?
The gap between (a) and (b) is the headline: if a pattern is surfaced but cleared,
that is GATE SUPPRESSION (the recovery finding, in synthetic form), not a tool failure.

Wiring (uses the DI hooks; edits no pipeline code):
  real RegulationRetriever  ─┐
  build_overlay(graph)  ─────┼─> ReActInvestigator(graph_tools=overlay,
  default reason_fn=reason ──┘        reason_fn=real gate) ─> ComplianceAgent(investigator=…)
Pure-synthetic roots never delegate, so get_graph_store() is never called → no 900 MB
store in RAM (footprint ≈ the taxonomy run; unlike the recovery run).

Needs Ollama. RESUME GUARD keyed on root_id + per-case checkpoint (like
evaluation/builders/build_recovery_experiment.py). Detection is scored from the gold registry only.

Usage:
    python -m evaluation.synthetic.run_synthetic_benchmark --dry-run                       # plan only, no Ollama
    python -m evaluation.synthetic.run_synthetic_benchmark --n-per 1 --out results/synthetic_smoke.json   # 3-case smoke
    python -m evaluation.synthetic.run_synthetic_benchmark                                 # full 30 (needs ollama serve)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.synthetic.synthetic_typologies import TYPOLOGIES, build_benchmark

SEED = 42
FLAG_VERDICTS = {"violation_likely", "violation_possible"}   # "detected" iff verdict here
SURFACED_SCORE = 0.6                                          # wallet/flow score that counts as "surfaced"


def _confidence(score: float, timestep) -> str:
    """Identical to run_investigation.py's mapping."""
    if timestep is not None and timestep >= 43:
        return "low"
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _scan_pre_gate(steps) -> dict:
    """Derive the PRE-GATE pattern_surfaced signal from sanitized tool observations."""
    acc = {"wallet_addrs": set(), "wallet_scores": [], "flow_scores": [],
           "proximity": set(), "max_fanout": 0}

    def rec(o):
        if isinstance(o, dict):
            if "address" in o and "illicit_score" in o:
                acc["wallet_addrs"].add(o.get("address"))
                if o.get("illicit_score") is not None:
                    acc["wallet_scores"].append(o["illicit_score"])
            v = o.get("max_illicit_score_encountered")
            if v is not None:
                acc["flow_scores"].append(v)
            if "proximity_signal" in o:
                acc["proximity"].add(o["proximity_signal"])
            d = o.get("downstream_transactions")
            if isinstance(d, list):
                acc["max_fanout"] = max(acc["max_fanout"], len(d))
            for val in o.values():
                rec(val)
        elif isinstance(o, list):
            for val in o:
                rec(val)

    for s in steps:
        rec(s.observation)

    max_wallet = max(acc["wallet_scores"], default=None)
    max_flow = max(acc["flow_scores"], default=None)
    strong_prox = bool(acc["proximity"] & {"known_illicit", "high_proximity"})
    surfaced = ((max_wallet is not None and max_wallet >= SURFACED_SCORE)
                or (max_flow is not None and max_flow >= SURFACED_SCORE)
                or strong_prox)
    return {
        "pattern_surfaced": surfaced,
        "max_wallet_illicit_score": max_wallet,
        "max_flow_illicit_score": max_flow,
        "n_planted_wallets_surfaced": len([a for a in acc["wallet_addrs"]
                                           if a and a.startswith("SYNW_")]),
        "proximity_signals": sorted(acc["proximity"]),
        "max_downstream_fanout": acc["max_fanout"],
    }


def compute_metrics(results: list) -> dict:
    out = {}
    for typ in TYPOLOGIES:
        sub = [r for r in results if r["typology"] == typ]
        n = len(sub)
        surfaced = sum(1 for r in sub if r["pre_gate"]["pattern_surfaced"])
        detected = sum(1 for r in sub if r["post_gate"]["detected"])
        surfaced_cleared = sum(1 for r in sub
                               if r["pre_gate"]["pattern_surfaced"] and not r["post_gate"]["detected"])
        out[typ] = {
            "n": n,
            "surfaced": surfaced, "detected": detected,
            "surfaced_rate": (surfaced / n) if n else None,
            "detected_rate": (detected / n) if n else None,
            "gate_suppression_gap": ((surfaced - detected) / n) if n else None,
            "surfaced_but_cleared": surfaced_cleared,
        }
    return out


def _print_plan(cases):
    by = Counter(c.typology for c in cases)
    print(f"\nSYNTHETIC BENCHMARK PLAN  (seed={SEED})")
    print(f"  planted roots: {len(cases)}  {dict(by)}")
    print("  per case: full gated investigation (Arm-A style); records pre-gate + post-gate")


def _print_summary(metrics: dict):
    def pct(x): return "n/a" if x is None else f"{x:.0%}"
    print("\n" + "=" * 78)
    print("SYNTHETIC TYPOLOGY BENCHMARK — pre-gate surfaced vs post-gate detected")
    print("=" * 78)
    print(f"  {'typology':<14} {'surfaced':>10} {'detected':>10} {'gap':>6} {'surf&cleared':>13}")
    for typ in TYPOLOGIES:
        m = metrics[typ]
        note = "  (WEAKER PROXY)" if typ == "structuring" else ""
        print(f"  {typ:<14} {m['surfaced']:>3}/{m['n']:<6} {m['detected']:>3}/{m['n']:<6} "
              f"{pct(m['gate_suppression_gap']):>6} {m['surfaced_but_cleared']:>10}{note}")
    print("\n  gap = surfaced_rate − detected_rate; surf&cleared = pattern surfaced but gate cleared it")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-tool-calls", type=int, default=5)
    ap.add_argument("--out", default="results/synthetic_results.json")
    ap.add_argument("--graph-policy", choices=["single_wallet_090", "off"], default="single_wallet_090",
                    help="Ablation switch for the graph-evidence verdict policy.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build cases and print the plan; no Ollama, no investigation.")
    args = ap.parse_args()

    graph, cases = build_benchmark(seed=args.seed, n_per=args.n_per)
    _print_plan(cases)

    if args.dry_run:
        print("\n[DRY RUN] plan only — no investigator run. Drop --dry-run to execute.")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume guard (keyed on root_id) ──────────────────────────────────────
    results = []
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text())
            results = payload.get("results", []) if isinstance(payload, dict) else payload
        except json.JSONDecodeError:
            print(f"[resume] {out_path} exists but is invalid JSON — starting fresh.")
            results = []
    done = {r.get("root_id") for r in results}
    to_do = [c for c in cases if c.root_id not in done]
    print(f"[resume] {len(done)} done, {len(to_do)} to run (target {len(cases)}).")

    def _write():
        out_path.write_text(json.dumps({
            "seed": args.seed, "n_per": args.n_per, "model": args.model,
            "max_steps": args.max_steps, "max_tool_calls": args.max_tool_calls,
            "graph_policy": args.graph_policy,
            "surfaced_score_threshold": SURFACED_SCORE,
            "metrics": compute_metrics(results),
            "results": results,
        }, indent=2))

    if not to_do:
        print("[resume] nothing left — benchmark already complete.")
        _write()
        _print_summary(compute_metrics(results))
        return

    # heavy imports deferred; NO graph store loaded (pure-synthetic roots never delegate)
    from agent2_investigation.compliance_agent import ComplianceAgent
    from agent2_investigation.investigator import InvestigatorConfig, ReActInvestigator
    from agent2_investigation.retriever import RegulationRetriever
    from agent2_investigation.reasoner import reason
    from agent2_investigation.schemas import InvestigationSummary
    from evaluation.synthetic.synthetic_overlay import build_overlay

    retriever = RegulationRetriever()
    overlay = build_overlay(graph, real_store=None)
    investigator = ReActInvestigator(
        retriever=retriever, model=args.model, graph_tools=overlay,
        config=InvestigatorConfig(max_steps=args.max_steps, max_tool_calls=args.max_tool_calls),
        reason_fn=partial(reason, graph_policy=args.graph_policy),
    )
    agent = ComplianceAgent(model=args.model, retriever=retriever, investigator=investigator)

    t0 = time.perf_counter()
    for i, case in enumerate(to_do, 1):
        root_ts = graph.tx[case.root_id]["timestep"]
        summary = InvestigationSummary(
            transaction_id=case.root_id,
            suspicion_score=0.2,                          # low: mimic a hard case (Agent 1 cleared root tx)
            confidence=_confidence(0.2, root_ts),
            timestep=root_ts, patterns=[],
            transaction_features={"illicit_score": 0.2, "timestep": root_ts},
            notes=None,
        )
        result = agent.investigate(summary, investigator_mode="agent")

        pre = _scan_pre_gate(result.trace.steps)
        verdict = result.assessment.verdict
        rec = {
            "root_id": case.root_id, "typology": case.typology, "variation": case.variation,
            "gold": case.gold_label,
            "pre_gate": pre,
            "post_gate": {
                "verdict": verdict,
                "detected": verdict in FLAG_VERDICTS,
                "disposition": result.disposition,
                "gate_override": "EVIDENCE GATE OVERRIDE" in (result.assessment.reasoning or ""),
                "graph_override": bool(result.assessment.retrieval_metadata.get("graph_override_fired")),
                "graph_evidence_score": result.assessment.retrieval_metadata.get("graph_evidence_score"),
                "graph_evidence_assessment": result.assessment.retrieval_metadata.get("graph_evidence_assessment"),
            },
            "tools_used": list(result.trace.unique_tools_used),
            "n_tool_calls": result.trace.tool_calls_used,
            "stop_reason": result.trace.stop_reason,
            "depth_policy": result.assessment.retrieval_metadata.get("react", {}),
        }
        results.append(rec)
        _write()   # per-case checkpoint (crash-safe)

        elapsed = time.perf_counter() - t0
        remaining = (len(to_do) - i) * (elapsed / i)
        print(f"  [{i}/{len(to_do)}] {case.root_id} [{case.typology}]  "
              f"PRE surfaced={pre['pattern_surfaced']} (max_wallet={pre['max_wallet_illicit_score']}, "
              f"prox={pre['proximity_signals']})  ->  POST verdict={verdict} "
              f"detected={rec['post_gate']['detected']} gate_override={rec['post_gate']['gate_override']}  "
              f"| ~{remaining/60:.0f}m left", flush=True)

    _write()
    _print_summary(compute_metrics(results))
    print(f"\nWrote {len(results)} results -> {out_path}")


if __name__ == "__main__":
    main()
