"""
P3 — Stratified taxonomy sample builder
=======================================
Builds a stratified sample of real Elliptic++ transactions across a 2x2 of
(Agent 1 score band) x (ground-truth label), then runs the gated Agent 2 on
each and saves the assessments in the same format as
results/compliance_assessments.json — so results/taxonomy_sample_assessments.json
drops straight into evaluation/analysis/disagreement_taxonomy.py and actually populates the
disagreement cells.

Strata (2x2):
    score band : HIGH (score >= SCORE_BAND_CUT) vs LOW (score < SCORE_BAND_CUT)
    true label : illicit (y == 0) vs licit (y == 1)     [y == -1 excluded]

Up to N_PER_CELL per cell => up to 4 * N_PER_CELL transactions.
Timesteps >= POST_SHIFT (43) are excluded (unreliable region).
Fixed seed (42) for reproducibility.

LABEL CONVENTION (Elliptic++/BiEGCN — INVERTED): y==0 illicit, y==1 licit, y==-1 unknown.

Usage:
    # sampling plan only — no model load, no LLM, safe/fast:
    python -m evaluation.builders.build_taxonomy_sample --dry-run

    # small end-to-end validation before the full run:
    python -m evaluation.builders.build_taxonomy_sample --limit 4

    # full run (slow — ~65s/tx on CPU):
    python -m evaluation.builders.build_taxonomy_sample
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]   # repo root (evaluation/<sub>/<file>.py)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent2_investigation.schemas import InvestigationSummary

# ── label convention ─────────────────────────────────────────────────────────
Y_ILLICIT = 0
Y_LICIT = 1
Y_UNKNOWN = -1

# ── sampling config ───────────────────────────────────────────────────────────
N_PER_CELL_DEFAULT = 40
SCORE_BAND_CUT = 0.5          # HIGH >= 0.5, LOW < 0.5
POST_SHIFT = 43               # exclude timesteps >= this
SEED = 42

CELL_ORDER = ["HIGH_illicit", "HIGH_licit", "LOW_illicit", "LOW_licit"]


def _confidence_from_score(score: float) -> str:
    """Confidence bands (per P3 spec): low < 0.4, medium 0.4-0.7, high > 0.7."""
    if score < 0.4:
        return "low"
    if score <= 0.7:
        return "medium"
    return "high"


def _cell_of(score: float, y_val: int) -> str | None:
    """Return the 2x2 cell name, or None if the tx is not sampleable."""
    if y_val not in (Y_ILLICIT, Y_LICIT):
        return None
    band = "HIGH" if score >= SCORE_BAND_CUT else "LOW"
    label = "illicit" if y_val == Y_ILLICIT else "licit"
    return f"{band}_{label}"


def load_inputs(data_dir: Path):
    scores = json.loads((data_dir / "tx_scores.json").read_text())
    data = torch.load(data_dir / "tx_data.pt", weights_only=False)
    y = data.y.cpu().numpy()
    ts = data.time_step.cpu().numpy()
    return scores, y, ts


def build_sample(scores: dict, y, ts, n_per_cell: int):
    """
    Group scored transactions into the 4 cells (excluding y==-1 and ts>=POST_SHIFT),
    then take up to n_per_cell from each with a fixed seed. Returns
    (sampled_rows, plan) where plan[cell] = {"available": int, "taken": int}.
    """
    groups: dict[str, list] = {c: [] for c in CELL_ORDER}

    for key, raw_score in scores.items():
        idx = int(key)
        y_val = int(y[idx])
        timestep = int(ts[idx])
        if y_val not in (Y_ILLICIT, Y_LICIT):
            continue                       # exclude unknown
        if timestep >= POST_SHIFT:
            continue                       # exclude post-shift
        cell = _cell_of(float(raw_score), y_val)
        if cell is None:
            continue
        groups[cell].append((idx, float(raw_score), y_val, timestep))

    rng = random.Random(SEED)
    sampled = []
    plan = {}
    for cell in CELL_ORDER:
        pool = sorted(groups[cell], key=lambda r: r[0])   # deterministic order
        avail = len(pool)
        if avail <= n_per_cell:
            take = pool
            if avail < n_per_cell:
                print(f"  [warn] cell {cell}: only {avail} available "
                      f"(< N_PER_CELL={n_per_cell}); taking all")
        else:
            take = rng.sample(pool, n_per_cell)
            take = sorted(take, key=lambda r: r[0])
        plan[cell] = {"available": avail, "taken": len(take)}
        for (idx, score, y_val, timestep) in take:
            sampled.append({"idx": idx, "score": score, "y": y_val,
                            "timestep": timestep, "cell": cell})
    return sampled, plan


def _summary_from_row(row: dict) -> InvestigationSummary:
    return InvestigationSummary(
        transaction_id=f"node_{row['idx']}",
        suspicion_score=row["score"],
        confidence=_confidence_from_score(row["score"]),
        timestep=row["timestep"],
        patterns=[],
        transaction_features={"node_idx": row["idx"], "timestep": row["timestep"]},
        notes=None,
    )


def _serialize(assessment) -> dict:
    """Match results/compliance_assessments.json exactly (see run_pipeline.py)."""
    return {
        "transaction_id": assessment.transaction_id,
        "verdict":        assessment.verdict,
        "confidence":     assessment.confidence,
        "reasoning":      assessment.reasoning,
        "citations": [
            {
                "regulation":       c.regulation,
                "document":         c.document,
                "quoted_clause":    c.quoted_clause,
                "why_it_applies":   c.why_it_applies,
                "matched_patterns": c.matched_patterns,
                "faithfulness_verified": c.faithfulness_verified,
                "faithfulness_method":   c.faithfulness_method,
            }
            for c in assessment.citations
        ],
        "retrieved_clauses_used": [
            {
                "source":   rc.source,
                "document": rc.document,
                "page":     rc.page,
                "text":     rc.text,
                "score":    rc.score,
            }
            for rc in assessment.retrieved_clauses_used
        ],
    }


def print_plan(plan: dict, n_per_cell: int, per_tx_seconds: float):
    total = sum(v["taken"] for v in plan.values())
    print(f"\nSAMPLING PLAN  (N_PER_CELL={n_per_cell}, seed={SEED}, "
          f"score cut={SCORE_BAND_CUT}, excluding ts>={POST_SHIFT})")
    print(f"  {'cell':<14} {'available':>10} {'taken':>7}")
    for cell in CELL_ORDER:
        p = plan[cell]
        print(f"  {cell:<14} {p['available']:>10} {p['taken']:>7}")
    print(f"  {'TOTAL':<14} {'':>10} {total:>7}")
    eta_min = total * per_tx_seconds / 60.0
    print(f"\n  Estimated Agent 2 runtime: {total} tx x ~{per_tx_seconds:.0f}s "
          f"= ~{eta_min:.0f} min (~{eta_min/60:.1f} h) on CPU")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n-per-cell", type=int, default=N_PER_CELL_DEFAULT)
    ap.add_argument("--out", default="results/taxonomy_sample_assessments.json")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the sampling plan and exit (no model load, no LLM).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only assess the first N sampled tx (for a quick end-to-end test).")
    ap.add_argument("--per-tx-seconds", type=float, default=65.0,
                    help="Only used to estimate ETA in the plan.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    print("Loading tx_scores.json + tx_data.pt ...")
    scores, y, ts = load_inputs(data_dir)
    print(f"  {len(scores)} scored transactions loaded.")

    sampled, plan = build_sample(scores, y, ts, args.n_per_cell)
    total = print_plan(plan, args.n_per_cell, args.per_tx_seconds)

    if args.dry_run:
        print("\n[DRY RUN] Sampling plan only — no Agent 2 run. "
              "Drop --dry-run to execute.")
        return

    if args.limit is not None:
        sampled = sampled[:args.limit]
        print(f"\n[LIMIT] Assessing only the first {len(sampled)} sampled tx.")

    # ── Agent 2 (gated) on each sampled transaction ──────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume guard ─────────────────────────────────────────────────────────
    # Load any assessments already saved, skip those transaction_ids, and APPEND
    # new ones (never overwrite prior work). Sampling is deterministic (seed=42,
    # fixed order), so the already-done rows are a prefix of `sampled`; skipping
    # them + assessing the rest reconstructs the identical full set.
    results = []
    done_ids = set()
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text())
            if isinstance(results, dict):
                results = list(results.values())
        except json.JSONDecodeError:
            print(f"[resume] {out_path} exists but is not valid JSON — starting fresh.")
            results = []
        done_ids = {r.get("transaction_id") for r in results}
        print(f"[resume] found {len(results)} existing assessment(s); "
              f"their transaction_ids will be skipped and new results appended.")
        stale = done_ids - {f"node_{row['idx']}" for row in sampled}
        if stale:
            print(f"[resume][warn] {len(stale)} existing assessment(s) are NOT in the "
                  f"current sample (seed/params changed?); they are kept, so the final "
                  f"total will exceed the {len(sampled)}-tx sample.")

    to_do = [row for row in sampled if f"node_{row['idx']}" not in done_ids]
    print(f"  {len(done_ids)} already done, {len(to_do)} to assess "
          f"(sample target {len(sampled)}).")

    if not to_do:
        print("[resume] nothing left to assess — sample already complete.")
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nWrote {len(results)} assessments -> {out_path}")
        return

    from agent2_investigation.compliance_agent import ComplianceAgent
    agent = ComplianceAgent(model=args.model)

    t0 = time.perf_counter()
    for i, row in enumerate(to_do, 1):
        inv = _summary_from_row(row)
        assessment = agent.assess(inv)
        results.append(_serialize(assessment))

        if i % 10 == 0 or i == len(to_do):
            elapsed = time.perf_counter() - t0
            rate = elapsed / i
            remaining = (len(to_do) - i) * rate
            print(f"  [{i}/{len(to_do)} | {len(results)}/{len(sampled)} total] "
                  f"{inv.transaction_id} ({row['cell']}) -> {assessment.verdict}  "
                  f"| elapsed {elapsed/60:.1f}m, ~{remaining/60:.1f}m left", flush=True)
            # incremental checkpoint so a multi-hour run is crash-safe
            out_path.write_text(json.dumps(results, indent=2))

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {len(results)} assessments -> {out_path} "
          f"({len(done_ids)} resumed + {len(to_do)} new)")


if __name__ == "__main__":
    main()
