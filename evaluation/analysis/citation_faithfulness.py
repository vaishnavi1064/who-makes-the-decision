"""
P3 — Citation faithfulness report
==================================
Read-only. Measures citation faithfulness on Agent 2 output. NO model / Ollama
needed — it only parses an existing compliance-assessments JSON.

Input: a list of assessment dicts (same format as results/compliance_assessments.json):
    {transaction_id, verdict, confidence, reasoning, citations[], retrieved_clauses_used[]}

Each citation MAY carry (per the RegulationCitation schema, agent2_investigation/schemas.py):
    faithfulness_verified : bool
    faithfulness_method   : "exact" | "normalised" | None

IMPORTANT: the current serializers (run_pipeline.py / evaluation/builders/build_taxonomy_sample.py)
do NOT write these two fields — they are computed inside reasoner._verify_faithfulness
but dropped at save time. When a field is missing we record it as ABSENT (distinct
from present-and-False) so the report never overstates faithfulness. If ABSENT
dominates, the fix is to add the two fields to the serializer, not to trust a
100% number.

Reports:
  1. Total citations across all assessments.
  2. Faithful fraction (faithfulness_verified == True).
  3. Breakdown by method: exact / normalised / none / absent.
  4. Per-verdict faithfulness rate.
  5. Gate-fire detection: assessments whose reasoning contains
     "EVIDENCE GATE OVERRIDE", with their verdicts (expected: all no_clear_violation).

Usage:
    python -m evaluation.analysis.citation_faithfulness
    python -m evaluation.analysis.citation_faithfulness --input results/taxonomy_sample_assessments.json --out faithfulness_report.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

GATE_MARKER = "EVIDENCE GATE OVERRIDE"
VERDICTS = ["violation_likely", "violation_possible",
            "no_clear_violation", "insufficient_evidence"]


def _verified_state(cit: dict) -> str:
    """'true' | 'false' | 'absent' — absent = field not serialized."""
    if "faithfulness_verified" not in cit:
        return "absent"
    return "true" if cit["faithfulness_verified"] else "false"


def _method_state(cit: dict) -> str:
    """'exact' | 'normalised' | 'none' | 'absent'."""
    if "faithfulness_method" not in cit:
        return "absent"
    v = cit["faithfulness_method"]
    if v is None:
        return "none"
    return str(v)


def analyze(assessments: list) -> dict:
    total_citations = 0
    verified = {"true": 0, "false": 0, "absent": 0}
    by_method = defaultdict(int)
    per_verdict = defaultdict(lambda: {"n_citations": 0, "verified_true": 0,
                                       "verified_false": 0, "field_absent": 0})
    gate = {"count": 0, "verdicts": defaultdict(int), "assessments": [],
            "non_no_clear_violation": []}

    for a in assessments:
        verdict = a.get("verdict", "insufficient_evidence")
        reasoning = a.get("reasoning") or ""
        cits = a.get("citations", []) or []

        for cit in cits:
            total_citations += 1
            vstate = _verified_state(cit)
            verified[vstate] += 1
            by_method[_method_state(cit)] += 1
            pv = per_verdict[verdict]
            pv["n_citations"] += 1
            if vstate == "true":
                pv["verified_true"] += 1
            elif vstate == "false":
                pv["verified_false"] += 1
            else:
                pv["field_absent"] += 1

        if GATE_MARKER in reasoning:
            gate["count"] += 1
            gate["verdicts"][verdict] += 1
            gate["assessments"].append(a.get("transaction_id"))
            if verdict != "no_clear_violation":
                gate["non_no_clear_violation"].append(
                    {"transaction_id": a.get("transaction_id"), "verdict": verdict})

    present = verified["true"] + verified["false"]
    summary = {
        "n_assessments": len(assessments),
        "total_citations": total_citations,
        "faithful": {
            "verified_true": verified["true"],
            "verified_false": verified["false"],
            "field_absent": verified["absent"],
            "fraction_of_total": (verified["true"] / total_citations) if total_citations else None,
            "fraction_of_present": (verified["true"] / present) if present else None,
        },
        "by_method": dict(by_method),
        "per_verdict": {
            v: {
                **per_verdict[v],
                "rate_of_present": (
                    per_verdict[v]["verified_true"] /
                    (per_verdict[v]["verified_true"] + per_verdict[v]["verified_false"])
                    if (per_verdict[v]["verified_true"] + per_verdict[v]["verified_false"]) else None
                ),
            }
            for v in per_verdict
        },
        "gate_overrides": {
            "count": gate["count"],
            "verdicts": dict(gate["verdicts"]),
            "assessments": gate["assessments"],
            "invariant_all_no_clear_violation": len(gate["non_no_clear_violation"]) == 0,
            "violations_of_invariant": gate["non_no_clear_violation"],
        },
    }
    return summary


def print_report(s: dict, input_path: str):
    print(f"\nCITATION FAITHFULNESS REPORT  —  {input_path}")
    print(f"  assessments: {s['n_assessments']}   total citations: {s['total_citations']}")

    f = s["faithful"]
    absent = f["field_absent"]
    print("\n[2] Faithful fraction (faithfulness_verified == True)")
    print(f"    verified_true : {f['verified_true']}")
    print(f"    verified_false: {f['verified_false']}")
    print(f"    field_absent  : {absent}"
          + ("   <-- field not serialized; see note" if absent else ""))
    ft = f["fraction_of_total"]
    fp = f["fraction_of_present"]
    print(f"    fraction of ALL citations     : "
          + ("n/a" if ft is None else f"{ft:.1%}"))
    print(f"    fraction of citations w/ field: "
          + ("n/a (no field present)" if fp is None else f"{fp:.1%}"))

    print("\n[3] Breakdown by method")
    for m in ("exact", "normalised", "none", "absent"):
        if m in s["by_method"]:
            print(f"    {m:<10}: {s['by_method'][m]}")
    for m, n in s["by_method"].items():
        if m not in ("exact", "normalised", "none", "absent"):
            print(f"    {m:<10}: {n}   (unexpected value)")

    print("\n[4] Per-verdict faithfulness")
    print(f"    {'verdict':<22} {'cits':>5} {'true':>5} {'false':>6} {'absent':>7} {'rate*':>7}")
    for v in VERDICTS:
        if v in s["per_verdict"]:
            pv = s["per_verdict"][v]
            rate = pv["rate_of_present"]
            rate_s = "n/a" if rate is None else f"{rate:.0%}"
            print(f"    {v:<22} {pv['n_citations']:>5} {pv['verified_true']:>5} "
                  f"{pv['verified_false']:>6} {pv['field_absent']:>7} {rate_s:>7}")
    # any verdicts outside the known set
    for v, pv in s["per_verdict"].items():
        if v not in VERDICTS:
            print(f"    {v:<22} {pv['n_citations']:>5} {pv['verified_true']:>5} "
                  f"{pv['verified_false']:>6} {pv['field_absent']:>7}   (unknown verdict)")
    print("    * rate_of_present = true / (true + false), excludes absent")

    g = s["gate_overrides"]
    print("\n[5] Gate-fire detection ('EVIDENCE GATE OVERRIDE' in reasoning)")
    print(f"    assessments with gate override: {g['count']}")
    if g["count"]:
        print(f"    their verdicts: {g['verdicts']}")
        print(f"    tx ids: {g['assessments']}")
        if g["invariant_all_no_clear_violation"]:
            print("    invariant OK: all overrides resolved to no_clear_violation")
        else:
            print(f"    !! INVARIANT VIOLATED: overrides not on no_clear_violation: "
                  f"{g['violations_of_invariant']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/compliance_assessments.json")
    ap.add_argument("--out", default=None, help="Optional path to write the JSON summary.")
    args = ap.parse_args()

    assessments = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(assessments, dict):
        assessments = list(assessments.values())

    summary = analyze(assessments)
    summary["input"] = args.input
    print_report(summary, args.input)

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n  Wrote summary -> {args.out}")


if __name__ == "__main__":
    main()
