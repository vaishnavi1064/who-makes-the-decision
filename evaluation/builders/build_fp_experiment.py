"""
P3 — False-positive experiment (mirror of evaluation/builders/build_recovery_experiment.py)
======================================================================
Headline question: when the full wallet-graph INVESTIGATION recovers hard
illicit cases, how often does that same machinery wrongly flag INNOCENT
transactions?

evaluation/builders/build_recovery_experiment.py runs Arm A (full ReAct investigation) on
GT-ILLICIT hard cases and reports recovery. This script runs the IDENTICAL
Arm A on GT-LICIT transactions, where any flag is by definition wrong. The
two rates are the two halves of the same trade-off:

  recovery (illicit, Arm A)     = how much real crime investigation catches
  false-positive (licit, Arm A) = how much innocent traffic it accuses

COMPARABILITY (the whole point): this script reuses build_recovery_experiment's
_confidence(), its InvestigationSummary construction (including the notes
string verbatim — see the note at the call site), and the same
agent.investigate(summary, investigator_mode="agent", max_steps, max_tool_calls)
call. Only the COHORT differs. Anything else would make the two numbers
incomparable.

Cohort (matches results/fp_licit_override.json, which came from
evaluation/builders/build_taxonomy_sample.py's sampler):
  - GT-licit only         : store.tx_label(idx) == "licit"   (returns a STRING)
  - pre-shift only        : store.tx_timestep(idx) < POST_SHIFT (43)
  - scored only           : store.tx_score(idx) is not None  (Optional)
  - two bands, cut at 0.5 : HIGH_licit >= 0.5, LOW_licit < 0.5
  - N_PER_BAND per band, seed 42, deterministic order

ONE arm per case (no Arm B): there is nothing to ablate against here. A
single-pass tx-only run has no graph evidence and so cannot fire the override
by construction — arm B recorded max_wallet_illicit=null on every case of the
recovery run.

Needs Ollama. RESUME GUARD keyed on tx_id: a crash mid-run resumes correctly.

Usage:
    python -m evaluation.builders.build_fp_experiment --dry-run     # sampling plan only, no Ollama
    python -m evaluation.builders.build_fp_experiment --limit 2     # 1 HIGH + 1 LOW sanity check
    python -m evaluation.builders.build_fp_experiment               # full run (needs ollama serve)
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
N_PER_BAND = 40
FLAG_VERDICTS = {"violation_likely", "violation_possible"}   # on a LICIT tx: FALSE POSITIVE

# Cohort definition — mirrors evaluation/builders/build_taxonomy_sample.py so this is the same
# population as results/fp_licit_override.json.
SCORE_BAND_CUT = 0.5     # HIGH_licit >= 0.5, LOW_licit < 0.5
POST_SHIFT = 43          # exclude timesteps >= this (matches the hard-case builder)
BAND_ORDER = ["HIGH_licit", "LOW_licit"]

# Investigator graph tools (names as they appear in trace.unique_tools_used).
WALLET_CENTRIC_TOOLS = {"wallet_history", "cluster_membership"}  # operate on an address

# ONE arm: the same investigation as recovery Arm A.
ARM_KEY = "arm_A_full_investigation"
ARM_MODE = "agent"


def _confidence(score: float, timestep) -> str:
    """Identical to evaluation/builders/build_recovery_experiment.py / run_investigation.py."""
    if timestep is not None and timestep >= 43:
        return "low"
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _band_of(score: float) -> str:
    return "HIGH_licit" if score >= SCORE_BAND_CUT else "LOW_licit"


def enumerate_licit(store) -> dict:
    """All GT-licit, pre-shift, scored transactions, grouped by score band."""
    pools = {band: [] for band in BAND_ORDER}
    for idx in range(store.n_tx):
        if store.tx_label(idx) != "licit":          # tx_label returns a STRING
            continue
        timestep = store.tx_timestep(idx)
        if timestep is None or timestep >= POST_SHIFT:
            continue
        score = store.tx_score(idx)
        if score is None:                           # tx_score is Optional
            continue
        band = _band_of(score)
        pools[band].append({
            "tx_id": store.tx_node_id(idx),
            "tx_index": idx,
            "tx_score": float(score),
            "timestep": timestep,
            "band": band,
            "true_label": "licit",
        })
    return pools


def sample_bands(pools: dict, n_per: int):
    """n_per per band, seed=42, deterministic order (mirrors sample_balanced)."""
    rng = random.Random(SEED)

    def take(pool, name):
        pool = sorted(pool, key=lambda r: r["tx_index"])   # deterministic base order
        if len(pool) <= n_per:
            if len(pool) < n_per:
                print(f"  [warn] band {name}: only {len(pool)} available "
                      f"(< {n_per}); taking all")
            return pool
        return sorted(rng.sample(pool, n_per), key=lambda r: r["tx_index"])

    sampled, plan = [], {}
    for band in BAND_ORDER:
        picked = take(pools[band], band)
        plan[band] = {"available": len(pools[band]), "taken": len(picked)}
        sampled.extend(picked)
    return sampled, plan


def _fp(rec: dict) -> bool:
    arm = rec.get(ARM_KEY)
    return bool(arm and arm.get("is_false_positive"))


def _fired(rec: dict) -> bool:
    arm = rec.get(ARM_KEY)
    return bool(arm and arm.get("graph_override_fired"))


def _band_stats(subset: list) -> dict:
    n = len(subset)
    flagged = sum(1 for x in subset if _fp(x))
    fired = sum(1 for x in subset if _fired(x))
    llm_only = sum(1 for x in subset if _fp(x) and not _fired(x))
    return {
        "n": n,
        "n_flagged": flagged,
        "false_positive_rate": (flagged / n) if n else None,
        "n_override_fired": fired,
        "override_fire_rate": (fired / n) if n else None,
        "n_llm_only": llm_only,
    }


def compute_metrics(results: list) -> dict:
    done = [r for r in results if ARM_KEY in r]
    return {
        "n_results": len(results),
        "n_complete": len(done),
        "overall": _band_stats(done),
        "by_band": {b: _band_stats([r for r in done if r["band"] == b])
                    for b in BAND_ORDER},
        "flag_semantics_note": ("every case here is GROUND-TRUTH LICIT, so any flag "
                                "verdict is a false positive by construction"),
    }


def print_plan(plan: dict, per_investigation_seconds: float):
    total_cases = sum(v["taken"] for v in plan.values())
    print(f"\nSAMPLING PLAN  (seed={SEED}, {N_PER_BAND}/band, GT-licit only, "
          f"ts < {POST_SHIFT}, band cut {SCORE_BAND_CUT})")
    print(f"  {'band':<14} {'available':>10} {'taken':>7}")
    for band in BAND_ORDER:
        print(f"  {band:<14} {plan[band]['available']:>10} {plan[band]['taken']:>7}")
    print(f"  {'TOTAL cases':<14} {'':>10} {total_cases:>7}")
    print(f"\n  Arm/case  : A=full investigation (agent) — identical to recovery Arm A")
    print(f"  Total investigations: {total_cases} cases x 1 arm = {total_cases}")
    eta = total_cases * per_investigation_seconds / 60.0
    print(f"  Estimated runtime: {total_cases} x ~{per_investigation_seconds:.0f}s "
          f"= ~{eta:.0f} min on CPU (needs Ollama)")
    return total_cases


def print_summary(metrics: dict):
    def pct(x):
        return "n/a" if x is None else f"{x:.0%}"

    def row(label, blk):
        print(f"  {label:<16} "
              f"n {blk['n']:>3}   "
              f"FP {blk['n_flagged']:>3} {pct(blk['false_positive_rate']):>5}   "
              f"override-fired {blk['n_override_fired']:>3} "
              f"{pct(blk['override_fire_rate']):>5}   "
              f"llm-only {blk['n_llm_only']:>3}")

    print("\n" + "=" * 96)
    print(f"FALSE-POSITIVE EXPERIMENT — Arm A (full investigation) on GT-LICIT "
          f"transactions.  (complete: {metrics['n_complete']})")
    print("=" * 96)
    for band in BAND_ORDER:
        row(band, metrics["by_band"][band])
    row("OVERALL", metrics["overall"])
    print("\n  Every case is ground-truth LICIT, so FP = flagged = wrong.")
    print("  override-fired = the deterministic graph-evidence override fired.")
    print("  llm-only       = flagged WITHOUT the override firing (the LLM's own call).")
    print("  Compare this FP rate against Arm-A recovery in results/recovery_postfix.json.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/fp_postfix.json")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-tool-calls", type=int, default=5)
    ap.add_argument("--n-per-band", type=int, default=N_PER_BAND)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the sampling plan and exit (loads the graph store to read "
                         "labels/scores, but no Agent 2 / retriever / Ollama).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Run only the first N cases, BALANCED across bands "
                         "(e.g. --limit 2 -> 1 HIGH + 1 LOW). For a quick sanity check.")
    ap.add_argument("--per-investigation-seconds", type=float, default=90.0,
                    help="ETA estimate only.")
    args = ap.parse_args()

    # The graph store is required even for --dry-run: labels/scores live there.
    # ComplianceAgent (retriever + cross-encoder + Ollama) is NOT loaded until run.
    from agent1_detection.graph_store import get_graph_store
    store = get_graph_store()

    pools = enumerate_licit(store)
    sampled, plan = sample_bands(pools, args.n_per_band)
    print_plan(plan, args.per_investigation_seconds)

    if args.dry_run:
        print("\n[DRY RUN] Sampling plan only — no investigator run. "
              "Drop --dry-run to execute.")
        return

    if args.limit is not None:
        high = [r for r in sampled if r["band"] == "HIGH_licit"]
        low = [r for r in sampled if r["band"] == "LOW_licit"]
        n_high = (args.limit + 1) // 2     # ceil
        n_low = args.limit // 2            # floor
        sampled = high[:n_high] + low[:n_low]
        print(f"\n[LIMIT] sanity subset: {len(sampled)} case(s) "
              f"({min(n_high, len(high))} HIGH + {min(n_low, len(low))} LOW)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume guard (keyed on tx_id) ────────────────────────────────────────
    results = []
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text())
            results = payload.get("results", []) if isinstance(payload, dict) else payload
        except json.JSONDecodeError:
            print(f"[resume] {out_path} exists but is not valid JSON — starting fresh.")
            results = []
    by_id = {r["tx_id"]: r for r in results}
    done_cases = sum(1 for r in results if ARM_KEY in r)
    print(f"[resume] {len(results)} case record(s), {done_cases} investigation(s) already "
          f"done; skipping those tx_ids and appending the rest.")

    todo = [r for r in sampled if ARM_KEY not in by_id.get(r["tx_id"], {})]
    print(f"  {done_cases} done, {len(todo)} to run (target {len(sampled)} cases x 1 arm).")

    def _write():
        out_path.write_text(json.dumps({
            "seed": SEED, "n_per_band": args.n_per_band,
            "flag_verdicts": sorted(FLAG_VERDICTS),
            "cohort": {"true_label": "licit", "post_shift_excluded_at": POST_SHIFT,
                       "score_band_cut": SCORE_BAND_CUT, "bands": BAND_ORDER},
            "arms": {ARM_KEY: "agent — full ReAct investigation, identical to "
                              "evaluation/builders/build_recovery_experiment.py Arm A"},
            "framing_note": ("mirror of evaluation/builders/build_recovery_experiment.py on GT-LICIT "
                             "transactions; every flag is a false positive. Same "
                             "investigation path and same InvestigationSummary "
                             "construction, so the FP rate is directly comparable to "
                             "Arm-A recovery."),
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
    from agent2_investigation.compliance_agent import ComplianceAgent
    from agent2_investigation.schemas import InvestigationSummary

    agent = ComplianceAgent(model=args.model)

    def _arm_record(result) -> dict:
        tools_used = list(result.trace.unique_tools_used)
        v = result.assessment.verdict
        meta = result.assessment.retrieval_metadata or {}
        fired = meta.get("graph_override_fired", False)
        is_fp = v in FLAG_VERDICTS
        return {
            "verdict": v,
            "is_false_positive": is_fp,          # GT is licit, so any flag is wrong
            "llm_only_flag": bool(is_fp and not fired),
            "disposition": result.disposition,
            "n_tool_calls": result.trace.tool_calls_used,
            "tools_used": tools_used,
            "wallet_tools_fired": [t for t in tools_used if t in WALLET_CENTRIC_TOOLS],
            "stop_reason": result.trace.stop_reason,
            "reasoning": result.assessment.reasoning,
            "citations": [c.model_dump() for c in result.assessment.citations],
            # override observability (absent on _fallback paths -> .get defaults)
            "graph_override_fired": fired,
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
    for case in sampled:
        rec = by_id.get(case["tx_id"])
        if rec is None:
            rec = {
                "tx_id": case["tx_id"], "tx_index": case["tx_index"],
                "tx_score": case["tx_score"], "timestep": case["timestep"],
                "band": case["band"], "true_label": case["true_label"],
            }
            by_id[case["tx_id"]] = rec
            results.append(rec)

        if ARM_KEY in rec:
            continue

        idx = store.resolve_tx_idx(case["tx_id"])
        tx_id = store.tx_node_id(idx)
        score = store.tx_score(idx)
        timestep = store.tx_timestep(idx)
        # NOTE: the notes string is kept VERBATIM from evaluation/builders/build_recovery_experiment.py.
        # It reaches the reasoner prompt, so changing it would change the model's
        # input and break comparability with the recovery run. Intentional.
        summary = InvestigationSummary(
            transaction_id=tx_id,
            suspicion_score=score,
            confidence=_confidence(score, timestep),
            timestep=timestep,
            patterns=[],
            transaction_features={"illicit_score": score, "timestep": timestep},
            notes="P3 recovery experiment; Agent 1 score from Person 1's cache.",
        )

        result = agent.investigate(
            summary, investigator_mode=ARM_MODE,
            max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
        )
        rec[ARM_KEY] = _arm_record(result)
        done += 1
        elapsed = time.perf_counter() - t0
        remaining = (len(todo) - done) * (elapsed / done)
        a = rec[ARM_KEY]
        print(f"  [{done}/{len(todo)}] {tx_id} {case['band']:<11} "
              f"-> {a['verdict']} "
              f"({'FALSE POSITIVE' if a['is_false_positive'] else 'correctly clear'}) "
              f"fired={a['graph_override_fired']} maxw={a['max_wallet_illicit']} "
              f"tools={a['tools_used']}  | ~{remaining/60:.0f}m left", flush=True)
        _write()   # crash-safe checkpoint after every case

    _write()
    print_summary(compute_metrics(results))
    print(f"\nWrote {len(results)} case records -> {out_path} ({done} run this session)")


if __name__ == "__main__":
    main()
