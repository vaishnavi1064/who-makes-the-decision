"""
P3 — combined report
=====================
Runs BOTH evaluation/analysis/disagreement_taxonomy.py and evaluation/analysis/citation_faithfulness.py on the SAME
--input assessments file, prints a combined summary, and writes results/p3_report.json.
Read-only, NO Ollama/LLM.

It also surfaces the citation STRIP RATE explicitly — how many citations the
reasoner REMOVED as ungrounded — because survivor-only faithfulness is a
survivorship artifact. Stripped citations are not in citations[]; the only
record is the reasoner's marker in `reasoning`:
    "[FAITHFULNESS WARNING — N citation(s) removed: ...]"   (reasoner.py:706)
We parse N from that marker per assessment.

Integration approach: subprocess, so neither analysis script is refactored and
this stays decoupled from their internals. Both already emit their full result
dict via --out.

Usage:
    python -m evaluation.analysis.run_p3_report
    python -m evaluation.analysis.run_p3_report --input results/taxonomy_sample_assessments.json --threshold 0.5
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)
# A strip event = an assessment whose reasoning mentions a faithfulness warning
# (case-insensitive substring). The reasoner prepends
# "[FAITHFULNESS WARNING — N citation(s) removed: ...]" whenever it drops >=1
# ungrounded citation. STRIP_MARKER detects the event (per spec); STRIP_COUNT
# extracts the secondary citation count N.
STRIP_MARKER = "faithfulness warning"
STRIP_COUNT = re.compile(r"FAITHFULNESS WARNING[^\d]*?(\d+)\s+citation", re.IGNORECASE)


def _run(script: str, args: list[str]) -> None:
    # invoked as a module so the repo root (cwd) is on the child's sys.path
    module = f"evaluation.analysis.{Path(script).stem}"
    cmd = [sys.executable, "-m", module, *args]
    print(f"  $ {' '.join(cmd[1:])}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_ROOT))
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise SystemExit(f"{script} failed (exit {res.returncode})")


def _strip_stats(assessments: list) -> dict:
    """
    Strip rate at the ASSESSMENT level: an assessment is a strip event iff its
    `reasoning` contains "FAITHFULNESS WARNING" (case-insensitive) — the marker the
    reasoner prepends whenever it drops >=1 ungrounded citation.
        strip_rate = strip_events / total_assessments
    Citation-level counts (removed / survived / proposed) are kept as secondary,
    best-effort detail parsed from the marker's "N citation(s) removed".
    """
    total = len(assessments)
    events = []
    survivors = 0
    citations_removed = 0
    for a in assessments:
        reasoning = a.get("reasoning") or ""
        survivors += len(a.get("citations", []) or [])
        if STRIP_MARKER in reasoning.lower():
            m = STRIP_COUNT.search(reasoning)
            n = int(m.group(1)) if m else None
            citations_removed += (n or 0)
            events.append({"transaction_id": a.get("transaction_id"),
                           "verdict": a.get("verdict"),
                           "citations_removed": n})
    return {
        "total_assessments": total,
        "strip_events": len(events),
        "strip_rate": (len(events) / total) if total else None,
        "assessments_with_strips": events,
        "citations_survived": survivors,
        "citations_removed": citations_removed,
        "citations_proposed_total": survivors + citations_removed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/compliance_assessments.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="results/p3_report.json")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        d_out = Path(td) / "disagreement.json"
        f_out = Path(td) / "faithfulness.json"

        print("[1/2] evaluation/analysis/disagreement_taxonomy.py")
        _run("evaluation/analysis/disagreement_taxonomy.py",
             ["--input", args.input, "--data-dir", args.data_dir,
              "--threshold", str(args.threshold), "--out", str(d_out)])
        print("[2/2] evaluation/analysis/citation_faithfulness.py")
        _run("evaluation/analysis/citation_faithfulness.py",
             ["--input", args.input, "--out", str(f_out)])

        disagreement = json.loads(d_out.read_text())
        faithfulness = json.loads(f_out.read_text())

    assessments = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(assessments, dict):
        assessments = list(assessments.values())
    strip = _strip_stats(assessments)

    report = {
        "input": args.input,
        "threshold": args.threshold,
        "n_assessments": len(assessments),
        "disagreement": disagreement,
        "faithfulness": faithfulness,
        "strip_rate": strip,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ── combined summary ─────────────────────────────────────────────────────
    c = disagreement["cells"]
    print("\n" + "=" * 72)
    print(f"P3 COMBINED REPORT  —  {args.input}  (threshold={args.threshold})")
    print("=" * 72)
    print(f"assessments: {len(assessments)}   "
          f"(disagreement N={disagreement['n_assessed']}, "
          f"skipped_no_score={disagreement['skipped_no_score']})")

    print("\nDISAGREEMENT 2x2")
    print(f"  agree_suspicious                 : {c['agree_suspicious']}")
    print(f"  agree_clean                      : {c['agree_clean']}")
    print(f"  DISAGREE-B (A1 high, A2 clears)  : {c['disagree_B_score_high_regs_clear']}")
    print(f"  DISAGREE-C (A1 low,  A2 flags)   : {c['disagree_C_score_low_regs_flag']}")
    for cell in ("disagree_B_score_high_regs_clear", "disagree_C_score_low_regs_flag"):
        cc = disagreement["correctness"][cell]
        print(f"    {cell}: A1 right={cc['agent1_right']} "
              f"A2 right={cc['agent2_right']} unlabeled={cc['unlabeled']}")

    fa = faithfulness["faithful"]
    print("\nCITATION FAITHFULNESS (survivors)")
    print(f"  total citations (survivors): {faithfulness['total_citations']}")
    print(f"  verified_true={fa['verified_true']}  verified_false={fa['verified_false']}  "
          f"field_absent={fa['field_absent']}")
    ft = fa["fraction_of_present"]
    print(f"  faithful rate (of those with the field): "
          + ("n/a — field not serialized" if ft is None else f"{ft:.1%}"))
    print(f"  by method: {faithfulness['by_method']}")

    print("\nCITATION STRIP RATE (assessment-level: reasoning contains 'FAITHFULNESS WARNING')")
    print(f"  strip events: {strip['strip_events']}/{strip['total_assessments']} assessments")
    sr = strip["strip_rate"]
    print(f"  strip_rate (events / assessments): " + ("n/a" if sr is None else f"{sr:.1%}"))
    print(f"  citations removed (secondary, from marker): {strip['citations_removed']} of "
          f"{strip['citations_proposed_total']} proposed ({strip['citations_survived']} survived)")
    print("  NOTE: survivor faithfulness above is conditioned on surviving the strip —")
    print("        report strip_rate WITH it, never survivor faithfulness alone.")

    g = faithfulness["gate_overrides"]
    print(f"\nGATE OVERRIDES: {g['count']}"
          + (f"  verdicts={g['verdicts']}" if g["count"] else "")
          + ("" if g["invariant_all_no_clear_violation"]
             else f"  !! INVARIANT VIOLATED: {g['violations_of_invariant']}"))

    print(f"\nWrote combined report -> {args.out}")


if __name__ == "__main__":
    main()
