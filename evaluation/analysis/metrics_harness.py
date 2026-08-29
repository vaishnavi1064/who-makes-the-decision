"""
P3 — consolidated metrics harness
=================================
One report for the paper, stitched from the other P3 scripts' outputs. Read-only,
NO Ollama.

Sources
-------
* results/taxonomy_sample_assessments.json  (exists, 160 tx)
      -> evaluation/analysis/run_p3_report.py (subprocess) gives: disagreement 2x2 + who-was-right,
         survivor faithfulness (citations, verified, by-method), and strip rate.
* results/recovery_results.json             (produced later by evaluation/builders/build_recovery_experiment.py)
      -> recovery rate A/B + delta (overall & by walletgat_caught) and investigation
         cost (avg tool calls, avg wall-time IF recorded). Handled gracefully when absent
         ("recovery: pending run").

Output
------
results/p3_metrics_final.json  +  a printed results-table-ready summary.

Usage:
    python -m evaluation.analysis.metrics_harness
    python -m evaluation.analysis.metrics_harness --assessments results/taxonomy_sample_assessments.json \
                              --recovery results/recovery_results.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)


# ── evaluation/analysis/run_p3_report.py (disagreement + faithfulness + strip) via subprocess ─────

def _p3_report(assessments: str, data_dir: str, threshold: float) -> dict:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "p3.json"
        cmd = [sys.executable, "-m", "evaluation.analysis.run_p3_report",
               "--input", assessments, "--data-dir", data_dir,
               "--threshold", str(threshold), "--out", str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_ROOT))
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr)
            raise SystemExit(f"evaluation/analysis/run_p3_report.py failed (exit {res.returncode})")
        return json.loads(out.read_text())


# ── recovery + investigation cost (graceful when the file is absent) ──────────

def _recovery_section(recovery_path: str) -> dict:
    p = Path(recovery_path)
    if not p.exists():
        return {"status": "pending run",
                "note": f"{recovery_path} not found — run evaluation/builders/build_recovery_experiment.py "
                        "(needs Ollama) to populate recovery + cost."}
    payload = json.loads(p.read_text())
    metrics = payload.get("metrics", {})
    results = payload.get("results", [])

    tool_calls = [r["arm_A_full_investigation"]["n_tool_calls"] for r in results
                  if isinstance(r.get("arm_A_full_investigation"), dict)
                  and r["arm_A_full_investigation"].get("n_tool_calls") is not None]
    # wall-time only if the recorder stored a per-case duration (not stored today)
    wall = [r.get("wall_time_s") for r in results if r.get("wall_time_s") is not None]
    arm_a = [r["arm_A_full_investigation"] for r in results
             if isinstance(r.get("arm_A_full_investigation"), dict)]
    def rate(predicate):
        return (sum(bool(predicate(a)) for a in arm_a) / len(arm_a)) if arm_a else None

    return {
        "status": "present",
        "n_complete_both_arms": metrics.get("n_complete_both_arms"),
        "overall": metrics.get("overall"),
        "by_walletgat_caught": metrics.get("by_walletgat_caught"),
        "tx_only_baseline_recovered": metrics.get("tx_only_baseline_recovered", 0),
        "cost": {
            "n_arm_A_records": len(tool_calls),
            "avg_tool_calls_per_case": round(statistics.mean(tool_calls), 2) if tool_calls else None,
            "avg_wall_time_s_per_case": round(statistics.mean(wall), 1) if wall else None,
            "wall_time_recorded": bool(wall),
        },
        "investigation_quality": {
            "deep_tool_rate": rate(lambda a: bool(
                {"wallet_history", "trace_flow"} & set(a.get("tools_used", [])))),
            "flow_trace_rate": rate(lambda a: "trace_flow" in a.get("tools_used", [])),
            "shallow_stop_rate": rate(lambda a: a.get("depth_policy", {}).get("shallow_stop", False)),
            "flow_missed_rate": rate(lambda a: a.get("depth_policy", {}).get("flow_missed", False)),
            "graph_override_rate": rate(lambda a: a.get("graph_override_fired", False)),
            "policy_versions": sorted({a.get("graph_evidence_policy_version") for a in arm_a
                                       if a.get("graph_evidence_policy_version")}),
        },
    }


# ── consolidate ───────────────────────────────────────────────────────────────

def build_report(assessments: str, recovery: str, data_dir: str, threshold: float) -> dict:
    p3 = _p3_report(assessments, data_dir, threshold)
    dis = p3["disagreement"]
    fa = p3["faithfulness"]
    strip = p3["strip_rate"]

    disagreement = {
        "n_assessed": dis["n_assessed"],
        "cells": dis["cells"],
        "correctness": dis["correctness"],
    }
    faithfulness = {
        "survivor_citations": fa["total_citations"],
        "survivor_verified_true": fa["faithful"]["verified_true"],
        "survivor_faithful_rate": fa["faithful"]["fraction_of_present"],
        "by_method": fa["by_method"],
        "gate_overrides": fa["gate_overrides"]["count"],
        "strip_events": strip["strip_events"],
        "strip_total_assessments": strip["total_assessments"],
        "strip_rate": strip["strip_rate"],
        "citations_removed": strip["citations_removed"],
        "citations_proposed_total": strip["citations_proposed_total"],
    }
    return {
        "sources": {"assessments": assessments, "recovery": recovery, "threshold": threshold},
        "recovery": _recovery_section(recovery),
        "disagreement": disagreement,
        "faithfulness": faithfulness,
    }


# ── printing (results-table ready) ────────────────────────────────────────────

def _pct(x): return "n/a" if x is None else f"{x:.0%}"
def _pct1(x): return "n/a" if x is None else f"{x:.1%}"


def _print_recovery(rec: dict):
    print("\n[1] RECOVERY  (hard cases: low tx-score + GT-illicit wallet)")
    if rec["status"] != "present":
        print(f"    recovery: pending run — {rec['note']}")
        return

    def block(label, blk):
        if not blk:
            print(f"    {label:<24} (no complete cases yet)")
            return
        A = blk["arm_A_full_investigation"]
        B = blk["arm_B_singleshot_txonly"]
        print(f"    {label:<24} A(full) {A['recovered']}/{A['n']} {_pct(A['rate'])}   "
              f"B(tx-only) {B['recovered']}/{B['n']} {_pct(B['rate'])}   "
              f"Δ {blk['delta_recovered']:+d} "
              f"{'' if blk['delta_rate'] is None else f'({blk['delta_rate']:+.0%})'}")

    print(f"    complete cases: {rec.get('n_complete_both_arms')}   "
          f"tx-only baseline floor: {rec['tx_only_baseline_recovered']} recovered")
    block("walletgat_caught=True", (rec["by_walletgat_caught"] or {}).get("true"))
    block("walletgat_caught=False", (rec["by_walletgat_caught"] or {}).get("false"))
    block("OVERALL", rec["overall"])
    c = rec["cost"]
    wt = f"{c['avg_wall_time_s_per_case']}s" if c["wall_time_recorded"] else "not recorded"
    print(f"    cost: avg tool calls/case {c['avg_tool_calls_per_case']}   "
          f"avg wall-time/case {wt}")
    q = rec.get("investigation_quality", {})
    print(f"    quality: deep {_pct(q.get('deep_tool_rate'))}   "
          f"flow {_pct(q.get('flow_trace_rate'))}   "
          f"shallow-stop {_pct(q.get('shallow_stop_rate'))}   "
          f"flow-missed {_pct(q.get('flow_missed_rate'))}   "
          f"graph-override {_pct(q.get('graph_override_rate'))}")


def _print_disagreement(d: dict):
    c = d["cells"]
    print(f"\n[2] DISAGREEMENT 2x2  (N={d['n_assessed']})")
    print(f"    agree_suspicious {c['agree_suspicious']}   agree_clean {c['agree_clean']}")
    print(f"    DISAGREE-B (A1 high, A2 clears): {c['disagree_B_score_high_regs_clear']}   "
          f"DISAGREE-C (A1 low, A2 flags): {c['disagree_C_score_low_regs_flag']}")
    for cell, tag in (("disagree_B_score_high_regs_clear", "B"),
                      ("disagree_C_score_low_regs_flag", "C")):
        cc = d["correctness"][cell]
        print(f"      who-was-right {tag}: A1={cc['agent1_right']} A2={cc['agent2_right']} "
              f"unlabeled={cc['unlabeled']}")


def _print_faithfulness(f: dict):
    print("\n[3] CITATION FAITHFULNESS")
    print(f"    survivor citations {f['survivor_citations']}  "
          f"verified_true {f['survivor_verified_true']}  "
          f"faithful rate {_pct(f['survivor_faithful_rate'])}  by_method {f['by_method']}")
    print(f"    strip rate {f['strip_events']}/{f['strip_total_assessments']} "
          f"= {_pct1(f['strip_rate'])}   citations removed {f['citations_removed']} "
          f"of {f['citations_proposed_total']} proposed")
    print(f"    gate overrides {f['gate_overrides']}")
    print("    NOTE: survivor faithfulness is conditioned on the strip — report WITH strip rate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assessments", default="results/taxonomy_sample_assessments.json")
    ap.add_argument("--recovery", default="results/recovery_results.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="results/p3_metrics_final.json")
    args = ap.parse_args()

    report = build_report(args.assessments, args.recovery, args.data_dir, args.threshold)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print("=" * 72)
    print("P3 CONSOLIDATED METRICS")
    print("=" * 72)
    _print_recovery(report["recovery"])
    _print_disagreement(report["disagreement"])
    _print_faithfulness(report["faithfulness"])
    print(f"\nWrote consolidated report -> {args.out}")


if __name__ == "__main__":
    main()
