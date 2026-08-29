"""
P3 — Recovery experiment (WITH ablation)
========================================
Headline question: does wallet-graph INVESTIGATION recover hard cases that
tx-only scoring misses — and specifically because of the wallet tools?

Hard cases (data/hard_cases.json) are, by construction, low-tx-score transactions
whose linked wallet is GROUND-TRUTH illicit — so a tx-only scorer flags 0 of them.
We run TWO arms on the SAME 40 balanced sampled cases:

  Arm A — FULL INVESTIGATION  : ComplianceAgent.investigate(mode="agent")
                              (ReAct loop that can gather wallet-graph evidence via
                              expand_counterparties / wallet_history / trace_flow /
                              cluster_membership)
  Arm B — SINGLE-SHOT TX-ONLY : ComplianceAgent.investigate(mode="single_pass")
                              = plain gated Agent 2 assess() on the tx ALONE (trace
                              has steps=[], tool_calls_used=0), routed through triage
                              for a comparable disposition.

FRAMING (honest): the contrast is "full investigation vs. single-shot tx-only
compliance", NOT "tools on vs off" — the investigator has no true tools-off mode;
Arm B is a separate single-pass code path. Both arms receive the IDENTICAL tx-only
InvestigationSummary (tx score + tx features, NO wallet scores / cluster / counterparty
data); wallet-graph signal enters ONLY through Arm A's tool calls. So the DELTA
(A recovered − B recovered), split by walletgat_caught, is the value the full
investigation adds. Per-case "recovered_by_investigation_only" (A flags, B does not)
isolates it sharply.

Balanced sample (seed=42): 20 walletgat_caught=True + 20 =False.
Needs Ollama. RESUME GUARD keyed on (tx_id, arm): a crash mid-arm resumes correctly.

Usage:
    python -m evaluation.builders.build_recovery_experiment --dry-run     # sampling plan only, no Ollama
    python -m evaluation.builders.build_recovery_experiment               # full run (needs ollama serve)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SEED = 42
N_PER_STRATUM = 20
FLAG_VERDICTS = {"violation_likely", "violation_possible"}   # "recovered" iff verdict here

# Investigator graph tools (names as they appear in trace.unique_tools_used).
WALLET_CENTRIC_TOOLS = {"wallet_history", "cluster_membership"}  # operate on an address

# (record_key, investigator_mode). Arm A = full ReAct investigation; Arm B = single-shot
# tx-only gated Agent 2 (a separate single_pass path, NOT the investigator with tools off).
ARMS = [("arm_A_full_investigation", "agent"), ("arm_B_singleshot_txonly", "single_pass")]


def _confidence(score: float, timestep) -> str:
    """Identical to run_investigation.py's mapping."""
    if timestep is not None and timestep >= 43:
        return "low"
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def sample_balanced(hard_cases: list, n_per: int):
    """20 walletgat_caught=True + 20 =False, seed=42, deterministic order."""
    caught = [h for h in hard_cases if h.get("walletgat_caught") is True]
    missed = [h for h in hard_cases if h.get("walletgat_caught") is False]
    rng = random.Random(SEED)

    def take(pool, name):
        pool = sorted(pool, key=lambda h: h["tx_index"])   # deterministic base order
        if len(pool) <= n_per:
            if len(pool) < n_per:
                print(f"  [warn] stratum walletgat_caught={name}: only {len(pool)} "
                      f"available (< {n_per}); taking all")
            return pool
        return sorted(rng.sample(pool, n_per), key=lambda h: h["tx_index"])

    caught_pick = take(caught, "True")
    missed_pick = take(missed, "False")
    plan = {
        "walletgat_caught_true": {"available": len(caught), "taken": len(caught_pick)},
        "walletgat_caught_false": {"available": len(missed), "taken": len(missed_pick)},
    }
    return caught_pick + missed_pick, plan


def _recov(rec: dict, key: str) -> bool:
    arm = rec.get(key)
    return bool(arm and arm.get("recovered"))


def _arm_stats(subset: list, key: str) -> dict:
    n = len(subset)
    r = sum(1 for x in subset if _recov(x, key))
    return {"n": n, "recovered": r, "rate": (r / n) if n else None}


def _delta_block(subset: list) -> dict:
    A = _arm_stats(subset, "arm_A_full_investigation")
    B = _arm_stats(subset, "arm_B_singleshot_txonly")
    a_only = sum(1 for x in subset
                 if _recov(x, "arm_A_full_investigation") and not _recov(x, "arm_B_singleshot_txonly"))
    b_only = sum(1 for x in subset
                 if _recov(x, "arm_B_singleshot_txonly") and not _recov(x, "arm_A_full_investigation"))
    drate = (A["rate"] - B["rate"]) if (A["rate"] is not None and B["rate"] is not None) else None
    return {
        "n": len(subset),
        "arm_A_full_investigation": A,
        "arm_B_singleshot_txonly": B,
        "delta_recovered": A["recovered"] - B["recovered"],
        "delta_rate": drate,
        "recovered_by_investigation_only": a_only,   # A flags, B misses — full-investigation win
        "lost_by_investigation_only": b_only,        # B flags, A misses — investigation regression
    }


def compute_metrics(results: list) -> dict:
    # delta is only meaningful where BOTH arms are done
    complete = [r for r in results
                if "arm_A_full_investigation" in r and "arm_B_singleshot_txonly" in r]
    caught = [r for r in complete if r["walletgat_caught"] is True]
    missed = [r for r in complete if r["walletgat_caught"] is False]
    return {
        "n_results": len(results),
        "n_complete_both_arms": len(complete),
        "overall": _delta_block(complete),
        "by_walletgat_caught": {"true": _delta_block(caught), "false": _delta_block(missed)},
        "tx_only_baseline_recovered": 0,
        "tx_only_baseline_note": ("all cases are low-tx-score by construction, so a tx-only "
                                  "scorer flags 0 — the comparison floor beneath BOTH arms"),
    }


def print_plan(plan: dict, per_investigation_seconds: float):
    total_cases = plan["walletgat_caught_true"]["taken"] + plan["walletgat_caught_false"]["taken"]
    total_runs = total_cases * len(ARMS)
    print(f"\nSAMPLING PLAN  (seed={SEED}, {N_PER_STRATUM}/stratum, balanced, "
          f"{len(ARMS)} arms/case)")
    print(f"  {'stratum':<26} {'available':>10} {'taken':>7}")
    print(f"  {'walletgat_caught = True':<26} "
          f"{plan['walletgat_caught_true']['available']:>10} "
          f"{plan['walletgat_caught_true']['taken']:>7}")
    print(f"  {'walletgat_caught = False':<26} "
          f"{plan['walletgat_caught_false']['available']:>10} "
          f"{plan['walletgat_caught_false']['taken']:>7}")
    print(f"  {'TOTAL cases':<26} {'':>10} {total_cases:>7}")
    print(f"\n  Arms/case : A=full investigation (agent), B=single-shot tx-only (single_pass)")
    print(f"  Total investigations: {total_cases} cases x {len(ARMS)} arms = {total_runs}")
    eta = total_runs * per_investigation_seconds / 60.0
    print(f"  Estimated runtime: {total_runs} x ~{per_investigation_seconds:.0f}s "
          f"= ~{eta:.0f} min on CPU (Arm A is the slow one; needs Ollama)")
    return total_cases


def print_summary(metrics: dict):
    def pct(x): return "n/a" if x is None else f"{x:.0%}"

    def row(label, blk):
        A, B = blk["arm_A_full_investigation"], blk["arm_B_singleshot_txonly"]
        dr = blk["delta_rate"]
        print(f"  {label:<24} "
              f"A {A['recovered']:>2}/{A['n']:<2} {pct(A['rate']):>4}   "
              f"B {B['recovered']:>2}/{B['n']:<2} {pct(B['rate']):>4}   "
              f"Δ {blk['delta_recovered']:+d} {('' if dr is None else f'({dr:+.0%})'):>7}   "
              f"invest-only +{blk['recovered_by_investigation_only']} / -{blk['lost_by_investigation_only']}")

    print("\n" + "=" * 92)
    print(f"RECOVERY EXPERIMENT — A=full investigation vs B=single-shot tx-only compliance.  "
          f"(complete cases: {metrics['n_complete_both_arms']})")
    print("=" * 92)
    row("walletgat_caught=True", metrics["by_walletgat_caught"]["true"])
    row("walletgat_caught=False", metrics["by_walletgat_caught"]["false"])
    row("OVERALL", metrics["overall"])
    print("\n  Δ = A_recovered − B_recovered (headline: recovered by the FULL INVESTIGATION,")
    print("      not by tools-on-vs-off — Arm B is a separate single-shot tx-only path)")
    print("  invest-only +x/-y = cases A flags but B misses (x) / B flags but A misses (y)")
    print("  tx-only baseline (floor) beneath both arms: 0 recovered by definition")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-cases", default="data/hard_cases.json")
    ap.add_argument("--out", default="results/recovery_results.json")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-tool-calls", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the sampling plan and exit (no store, no models, no Ollama).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Run only the first N cases, BALANCED across walletgat_caught strata "
                         "(e.g. --limit 2 -> 1 caught + 1 missed). For a quick sanity check.")
    ap.add_argument(
        "--rerun-shallow",
        action="store_true",
        help=("On resume, discard completed Arm-A records that used neither "
              "wallet_history nor trace_flow, then rerun only those arms."),
    )
    ap.add_argument("--per-investigation-seconds", type=float, default=90.0,
                    help="ETA estimate only.")
    args = ap.parse_args()

    hard_cases = json.loads(Path(args.hard_cases).read_text())["hard_cases"]
    sampled, plan = sample_balanced(hard_cases, N_PER_STRATUM)
    print_plan(plan, args.per_investigation_seconds)

    if args.dry_run:
        print("\n[DRY RUN] Sampling plan only — no investigator run. Drop --dry-run to execute.")
        return

    if args.limit is not None:
        caught = [h for h in sampled if h["walletgat_caught"] is True]
        missed = [h for h in sampled if h["walletgat_caught"] is False]
        n_caught = (args.limit + 1) // 2     # ceil
        n_missed = args.limit // 2           # floor
        sampled = caught[:n_caught] + missed[:n_missed]
        print(f"\n[LIMIT] sanity subset: {len(sampled)} case(s) "
              f"({min(n_caught, len(caught))} caught + {min(n_missed, len(missed))} missed)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume guard (keyed on tx_id + arm) ──────────────────────────────────
    results = []
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text())
            results = payload.get("results", []) if isinstance(payload, dict) else payload
        except json.JSONDecodeError:
            print(f"[resume] {out_path} exists but is not valid JSON — starting fresh.")
            results = []
    if args.rerun_shallow:
        rerun_count = 0
        for record in results:
            arm = record.get("arm_A_full_investigation")
            tools = set(arm.get("tools_used", [])) if isinstance(arm, dict) else set()
            if arm is not None and not ({"wallet_history", "trace_flow"} & tools):
                del record["arm_A_full_investigation"]
                rerun_count += 1
        print(f"[resume] marked {rerun_count} shallow Arm-A record(s) for rerun.")
    by_id = {r["tx_id"]: r for r in results}
    done_arms = sum(1 for r in results for key, _ in ARMS if key in r)
    print(f"[resume] {len(results)} case record(s), {done_arms} arm(s) already done; "
          f"skipping those (tx_id, arm) pairs and appending the rest.")

    # what's left: (case, arm) pairs not present
    todo = [(hc, key, mode) for hc in sampled for (key, mode) in ARMS
            if key not in by_id.get(hc["tx_id"], {})]
    print(f"  {done_arms} arm-runs done, {len(todo)} to run "
          f"(target {len(sampled)} cases x {len(ARMS)} arms = {len(sampled) * len(ARMS)}).")

    def _write():
        out_path.write_text(json.dumps({
            "seed": SEED, "n_per_stratum": N_PER_STRATUM,
            "flag_verdicts": sorted(FLAG_VERDICTS),
            "arms": {"arm_A_full_investigation": "agent — full ReAct investigation "
                                                 "(can gather wallet-graph evidence via tools)",
                     "arm_B_singleshot_txonly": "single_pass — plain gated Agent 2 on the tx "
                                                "alone (single-shot, no investigation)"},
            "framing_note": ("delta = full investigation vs single-shot tx-only compliance, "
                             "NOT tools-on-vs-off; both arms get identical tx-only input"),
            "model": args.model,
            "max_steps": args.max_steps, "max_tool_calls": args.max_tool_calls,
            "plan": plan,
            "metrics": compute_metrics(results),
            "results": results,
        }, indent=2))

    if not todo:
        print("[resume] nothing left to run — experiment already complete.")
        _write()
        print_summary(compute_metrics(results))
        print(f"\nWrote {len(results)} case records -> {out_path}")
        return

    # heavy imports deferred until we actually run (mirror run_investigation.py)
    from agent1_detection.graph_store import get_graph_store
    from agent2_investigation.compliance_agent import ComplianceAgent
    from agent2_investigation.schemas import InvestigationSummary

    store = get_graph_store()
    agent = ComplianceAgent(model=args.model)

    def _arm_record(result) -> dict:
        tools_used = list(result.trace.unique_tools_used)
        v = result.assessment.verdict
        meta = result.assessment.retrieval_metadata or {}
        return {
            "verdict": v,
            "recovered": v in FLAG_VERDICTS,
            "disposition": result.disposition,
            "n_tool_calls": result.trace.tool_calls_used,
            "tools_used": tools_used,
            "wallet_tools_fired": [t for t in tools_used if t in WALLET_CENTRIC_TOOLS],
            "stop_reason": result.trace.stop_reason,
            "reasoning": result.assessment.reasoning,
            "citations": [c.model_dump() for c in result.assessment.citations],
            # override observability (absent on _fallback paths -> .get defaults)
            "graph_override_fired": meta.get("graph_override_fired", False),
            "max_wallet_illicit":   meta.get("max_wallet_illicit"),
            "graph_override_tools": meta.get("graph_override_tools", []),
            "graph_evidence_score": meta.get("graph_evidence_score"),
            "graph_evidence_assessment": meta.get("graph_evidence_assessment"),
            "graph_evidence_policy_version": meta.get("graph_evidence_policy_version"),
            "depth_policy": meta.get("react", {}),
            "n_malformed_citations": meta.get("n_malformed_citations", 0),
        }

    t0 = time.perf_counter()
    done = 0
    for hc in sampled:
        rec = by_id.get(hc["tx_id"])
        if rec is None:
            rec = {
                "tx_id": hc["tx_id"], "tx_index": hc["tx_index"],
                "tx_score": hc["tx_score"], "walletgat_caught": hc["walletgat_caught"],
                "n_illicit_linked_wallets": hc.get("n_illicit_linked_wallets"),
            }
            by_id[hc["tx_id"]] = rec
            results.append(rec)

        # build the InvestigationSummary once; both arms use the identical input
        idx = store.resolve_tx_idx(hc["tx_id"])
        tx_id = store.tx_node_id(idx)
        score = store.tx_score(idx)
        timestep = store.tx_timestep(idx)
        summary = InvestigationSummary(
            transaction_id=tx_id,
            suspicion_score=score,
            confidence=_confidence(score, timestep),
            timestep=timestep,
            patterns=[],
            transaction_features={"illicit_score": score, "timestep": timestep},
            notes="P3 recovery experiment; Agent 1 score from Person 1's cache.",
        )

        for key, mode in ARMS:
            if key in rec:
                continue
            result = agent.investigate(
                summary, investigator_mode=mode,
                max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
            )
            rec[key] = _arm_record(result)
            done += 1
            elapsed = time.perf_counter() - t0
            remaining = (len(todo) - done) * (elapsed / done)
            a = rec[key]
            print(f"  [{done}/{len(todo)}] {tx_id} caught={hc['walletgat_caught']} "
                  f"{key} -> {a['verdict']} "
                  f"({'RECOVERED' if a['recovered'] else 'missed'}) "
                  f"tools={a['tools_used']} disp={a['disposition']}  "
                  f"| ~{remaining/60:.0f}m left", flush=True)
            _write()   # crash-safe checkpoint after every arm

    _write()
    print_summary(compute_metrics(results))
    print(f"\nWrote {len(results)} case records -> {out_path} ({done} arm-runs this session)")


if __name__ == "__main__":
    main()
