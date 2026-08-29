"""
P3 — Disagreement Taxonomy
==========================
Catalogues where Agent 1 (GNN suspicion score) and Agent 2 (gated RAG verdict)
DISAGREE on real Elliptic++ transactions, with counts and ground-truth
correctness.

Reads:
  - data/tx_scores.json               {tx_id: P(illicit)}  from Agent 1 (P1 cache)
  - data/tx_data.pt                   PyG Data with .y labels + .time_step
  - results/compliance_assessments.json  Agent 2 verdicts (gated reasoner)

LABEL CONVENTION (Elliptic++/BiEGCN — INVERTED from ML default):
    y == 0  -> ILLICIT   (positive/suspicious class)
    y == 1  -> LICIT
    y == -1 -> UNKNOWN    (excluded from correctness)

Agent 1 score is P(illicit): HIGH score = suspicious.
Agent 2 verdict: {violation_likely, violation_possible}    -> "flags"
                 {no_clear_violation, insufficient_evidence} -> "clears"

Usage:
    python -m evaluation.analysis.disagreement_taxonomy
    python -m evaluation.analysis.disagreement_taxonomy --threshold 0.6 --out taxonomy_out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

# ── label convention (see docstring) ─────────────────────────────────────────
Y_ILLICIT = 0
Y_LICIT = 1
Y_UNKNOWN = -1

FLAG_VERDICTS = {"violation_likely", "violation_possible"}
CLEAR_VERDICTS = {"no_clear_violation", "insufficient_evidence"}


def _tx_index_from_id(tx_id: str) -> int:
    """tx_scores keys are bare ints ('3'); assessments use 'node_151130';
    tx_data.pt is indexed 0..203768 aligned with the bare-int score keys."""
    s = str(tx_id)
    if s.startswith("node_"):
        s = s[len("node_"):]
    return int(s)


def load_inputs(data_dir: Path, assessments_path: Path):
    scores = json.loads((data_dir / "tx_scores.json").read_text())
    data = torch.load(data_dir / "tx_data.pt", weights_only=False)
    y = data.y.cpu().numpy()
    ts = data.time_step.cpu().numpy()
    assessments = json.loads(Path(assessments_path).read_text())
    if isinstance(assessments, dict):
        assessments = list(assessments.values())
    return scores, y, ts, assessments


def bucket(score: float, verdict: str, threshold: float) -> str:
    a1_suspicious = score >= threshold
    a2_flags = verdict in FLAG_VERDICTS
    if a1_suspicious and a2_flags:
        return "agree_suspicious"
    if a1_suspicious and not a2_flags:
        return "disagree_B_score_high_regs_clear"   # Path B — headline
    if not a1_suspicious and a2_flags:
        return "disagree_C_score_low_regs_flag"
    return "agree_clean"


def who_was_right(cell: str, y_val: int) -> str | None:
    if y_val == Y_UNKNOWN:
        return None
    truly_illicit = (y_val == Y_ILLICIT)
    if cell == "disagree_B_score_high_regs_clear":
        return "agent1_right" if truly_illicit else "agent2_right"
    if cell == "disagree_C_score_low_regs_flag":
        return "agent2_right" if truly_illicit else "agent1_right"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--input", default="results/compliance_assessments.json",
                    help="Assessments JSON to analyze (default the smoke-test file; "
                         "point at results/taxonomy_sample_assessments.json for the P3 sample). "
                         "tx_scores.json + tx_data.pt still come from --data-dir.")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    scores, y, ts, assessments = load_inputs(data_dir, Path(args.input))

    cells = {
        "agree_suspicious": 0,
        "agree_clean": 0,
        "disagree_B_score_high_regs_clear": 0,
        "disagree_C_score_low_regs_flag": 0,
    }
    correctness = {
        "disagree_B_score_high_regs_clear": {"agent1_right": 0, "agent2_right": 0, "unlabeled": 0},
        "disagree_C_score_low_regs_flag": {"agent1_right": 0, "agent2_right": 0, "unlabeled": 0},
    }
    rows = []
    skipped_no_score = 0

    for a in assessments:
        tx_id = a["transaction_id"]
        verdict = a.get("verdict", "insufficient_evidence")
        idx = _tx_index_from_id(tx_id)

        score_key = str(idx)
        if score_key not in scores:
            skipped_no_score += 1
            continue
        score = float(scores[score_key])

        y_val = int(y[idx])
        timestep = int(ts[idx])

        cell = bucket(score, verdict, args.threshold)
        cells[cell] += 1

        verdict_correct = who_was_right(cell, y_val)
        if cell in correctness:
            if verdict_correct is None:
                correctness[cell]["unlabeled"] += 1
            else:
                correctness[cell][verdict_correct] += 1

        rows.append({
            "transaction_id": tx_id,
            "score": round(score, 4),
            "verdict": verdict,
            "y": y_val,
            "true_label": {Y_ILLICIT: "illicit", Y_LICIT: "licit",
                           Y_UNKNOWN: "unknown"}[y_val],
            "timestep": timestep,
            "cell": cell,
            "ground_truth_sided_with": verdict_correct,
            "post_shift_unreliable": timestep >= 43,
        })

    total = sum(cells.values())

    print(f"\nDISAGREEMENT TAXONOMY  (threshold = {args.threshold}, "
          f"N = {total} assessed transactions)")
    if skipped_no_score:
        print(f"  ({skipped_no_score} assessments skipped — no score in tx_scores.json)")
    print("\n  2x2 cells")
    print(f"    AGREE   suspicious (A1 high, A2 flags) : {cells['agree_suspicious']}")
    print(f"    AGREE   clean      (A1 low,  A2 clears): {cells['agree_clean']}")
    print(f"    DISAGREE-B (A1 high, A2 clears)  [Path B]: "
          f"{cells['disagree_B_score_high_regs_clear']}")
    print(f"    DISAGREE-C (A1 low,  A2 flags)          : "
          f"{cells['disagree_C_score_low_regs_flag']}")

    print("\n  Who was right on labeled disagreements")
    for cell in ("disagree_B_score_high_regs_clear", "disagree_C_score_low_regs_flag"):
        c = correctness[cell]
        labeled = c["agent1_right"] + c["agent2_right"]
        print(f"    {cell}")
        print(f"        Agent 1 right: {c['agent1_right']}   "
              f"Agent 2 right: {c['agent2_right']}   "
              f"unlabeled: {c['unlabeled']}   (labeled n={labeled})")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "threshold": args.threshold,
            "n_assessed": total,
            "skipped_no_score": skipped_no_score,
            "cells": cells,
            "correctness": correctness,
            "rows": rows,
        }, indent=2))
        print(f"\n  Wrote per-transaction detail -> {args.out}")


if __name__ == "__main__":
    main()
