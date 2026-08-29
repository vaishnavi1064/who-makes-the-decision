"""
run_pipeline.py
===============
Live end-to-end pipeline: Agent 1 (Balanced-BiEGCN) → Agent 2 (Compliance).

What it does:
  1. Loads the 5-seed BiEGCN ensemble from data/checkpoints/balanced_biegcn/
  2. Loads data/tx_data.pt and runs inference per-timestep
  3. Applies per-timestep Saerens posterior recalibration (F1=0.5644 technique)
  4. Filters flagged transactions (illicit_score >= threshold)
  5. Builds InvestigationSummary objects for each flagged transaction
  6. Runs each through Agent 2's FAISS-retrieval → Ollama reasoning pipeline
  7. Prints results and saves to results/compliance_assessments.json

USAGE
-----
Run from the project root (agent2_compliance/):

    # Full pipeline — all flagged transactions
    python run_pipeline.py

    # Change the score threshold (default 0.50)
    python run_pipeline.py --threshold 0.60

    # Run on a specific timestep only
    python run_pipeline.py --timestep 38

    # Use a different Ollama model
    python run_pipeline.py --model mistral

    # Dry run: score all transactions but skip the LLM step
    python run_pipeline.py --dry-run

    # Cap number of transactions sent to Agent 2 (useful for testing)
    python run_pipeline.py --max-transactions 5

    # Skip recalibration (use raw ensemble probabilities)
    python run_pipeline.py --no-recalibration

PREREQUISITES
-------------
See docs/SETUP_GUIDE.md for the full step-by-step setup instructions.

Quick checklist:
  1. tx_data.pt in data/  (run: python -m pipeline.src.data.pipeline)
  2. 5 checkpoint files in data/checkpoints/balanced_biegcn/
     (run train_long.py for seeds 1, 7, 42, 123, 999)
  3. FAISS index in index/  (run: python -m src.ingest)
  4. Ollama running with a model pulled  (ollama pull llama3.1:8b)
  5. pip install -r requirements.txt (and Agent 1's requirements from pipeline/)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# IMPORTANT: add project root to sys.path before any local imports so that
# both `pipeline.src.*` and `src.*` resolve correctly regardless of how
# this script is invoked.
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from agent1_detection.wrapper import (
    DEFAULT_SEEDS,
    DEFAULT_CKPT_DIR,
    DEFAULT_DATA_PATH,
    POST_SHIFT_TIMESTEP,
    load_ensemble,
    score_transactions,
)
from agent2_investigation.schemas import InvestigationSummary, GraphPattern
from agent2_investigation.compliance_agent import ComplianceAgent


# ---------------------------------------------------------------------------
# Confidence calibration — same logic as integrate_agent1.py
# ---------------------------------------------------------------------------

HIGH_THRESH = 0.70
MED_THRESH  = 0.45


def _confidence(illicit_score: float, timestep: Optional[int]) -> str:
    """
    Map BiEGCN illicit_score + timestep to a confidence label.
    Timesteps >= 43 are the post-shift collapse region; confidence is
    forced to 'low' regardless of the score.
    """
    if timestep is not None and timestep >= POST_SHIFT_TIMESTEP:
        return "low"
    if illicit_score >= HIGH_THRESH:
        return "high"
    if illicit_score >= MED_THRESH:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Build InvestigationSummary from one scored transaction row
# ---------------------------------------------------------------------------

def _build_summary(row: dict) -> InvestigationSummary:
    """
    Convert one Agent 1 scored-transaction dict → InvestigationSummary.

    BiEGCN is a pure scorer (no named patterns), so patterns=[].
    Agent 2 falls back to generic SAR/CDD queries in that case.
    """
    tx_id     = row["transaction_id"]
    score     = row["illicit_score"]
    timestep  = row["timestep"]
    conf      = _confidence(score, timestep)

    # Build the notes string with post-shift warning if needed
    notes = (
        "Balanced-BiEGCN 5-seed ensemble score "
        "(extended protocol, ts 1-39 training, per-timestep recalibrated)."
    )
    if timestep >= POST_SHIFT_TIMESTEP:
        notes += (
            f"\n[WARNING] Timestep {timestep} is in the post-shift region "
            f"(>= {POST_SHIFT_TIMESTEP}). "
            "Balanced-BiEGCN F1 collapses to ~0.00 here. "
            "Score is unreliable — manual review strongly recommended."
        )

    # Pass raw features into the audit trail (exclude internal bookkeeping fields)
    transaction_features = {
        "illicit_score":  score,
        "prediction":     row["prediction"],
        "timestep":       timestep,
        "node_idx":       row["node_idx"],
    }
    # Merge the raw feature values
    transaction_features.update(row.get("features", {}))

    return InvestigationSummary(
        transaction_id=tx_id,
        suspicion_score=score,
        confidence=conf,
        timestep=timestep,
        patterns=[],           # BiEGCN produces no named patterns
        transaction_features=transaction_features,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    threshold:           float = 0.50,
    timestep_filter:     int | None = None,
    model_name:          str = "llama3.1:8b",
    dry_run:             bool = False,
    max_transactions:    int | None = None,
    apply_recalibration: bool = True,
    seeds:               list[int] | None = None,
    checkpoint_dir:      Path = DEFAULT_CKPT_DIR,
    data_path:           Path = DEFAULT_DATA_PATH,
    output_path:         Path = _ROOT / "results" / "compliance_assessments.json",
    use_hyde:            bool = False,
    self_consistency:    bool = False,
    investigator_mode:   str = "agent",
    max_investigation_steps: int = 6,
    max_tool_calls:      int = 5,
) -> list:
    """
    Full Agent 1 → Agent 2 pipeline.

    Parameters
    ----------
    threshold           : illicit_score cutoff — only transactions >= this
                          get sent to Agent 2
    timestep_filter     : if set, only process this specific Elliptic++ timestep
    model_name          : Ollama model to use for Agent 2's reasoning
    dry_run             : if True, score transactions but skip the LLM step
    max_transactions    : cap on transactions sent to Agent 2 (None = no cap)
    apply_recalibration : apply per-timestep Saerens recalibration to Agent 1 scores
    seeds               : which checkpoint seeds to use
    checkpoint_dir      : directory containing best_seed{N}_long.pt files
    data_path           : path to data/tx_data.pt
    output_path         : where to save the JSON results
    use_hyde            : [8]  generate a HyDE hypothetical doc as an extra retrieval pass
    self_consistency    : [11] sample LLM 3x and majority-vote on verdict

    Returns
    -------
    list of ComplianceAssessment objects (or score dicts in dry_run mode)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print("AGENT 1 → AGENT 2 PIPELINE")
    print(f"{'='*70}")
    print(f"Device:           {device}")
    print(f"Threshold:        {threshold}")
    print(f"Recalibration:    {'ON' if apply_recalibration else 'OFF'}")
    print(f"Timestep filter:  {timestep_filter if timestep_filter else 'ALL'}")
    print(f"Dry run:          {dry_run}")
    print(f"LLM model:        {model_name}")
    print(f"HyDE:             {'ON' if use_hyde else 'OFF'}")
    print(f"Self-consistency: {'ON (3-sample majority vote)' if self_consistency else 'OFF'}")
    print(f"Investigator:     {investigator_mode}")
    print(f"{'='*70}\n")

    # -----------------------------------------------------------------------
    # Step 1: Load Agent 1 ensemble
    # -----------------------------------------------------------------------
    print("[Step 1/4] Loading Agent 1 (Balanced-BiEGCN) ensemble ...")
    models = load_ensemble(
        checkpoint_dir=checkpoint_dir,
        seeds=seeds if seeds is not None else DEFAULT_SEEDS,
        device=device,
    )
    print(f"           Loaded {len(models)} model(s).\n")

    # -----------------------------------------------------------------------
    # Step 2: Run Agent 1 inference
    # -----------------------------------------------------------------------
    print("[Step 2/4] Running Agent 1 inference ...")
    all_scores = score_transactions(
        models=models,
        data_path=data_path,
        apply_recalibration=apply_recalibration,
        device=device,
    )

    # Apply optional timestep filter
    if timestep_filter is not None:
        all_scores = [r for r in all_scores if r["timestep"] == timestep_filter]
        print(f"           After timestep filter (ts={timestep_filter}): "
              f"{len(all_scores)} transactions.\n")
    else:
        print(f"           Total labeled transactions scored: {len(all_scores)}\n")

    # -----------------------------------------------------------------------
    # Step 3: Filter flagged transactions
    # -----------------------------------------------------------------------
    print("[Step 3/4] Filtering flagged transactions ...")
    flagged = [r for r in all_scores if r["illicit_score"] >= threshold]
    print(f"           Flagged: {len(flagged)} / {len(all_scores)} transactions "
          f"(illicit_score >= {threshold})")

    # Per-timestep summary of flagged transactions
    if flagged:
        ts_counts: dict[int, int] = {}
        for r in flagged:
            ts_counts[r["timestep"]] = ts_counts.get(r["timestep"], 0) + 1
        print("           Breakdown by timestep:")
        for ts in sorted(ts_counts):
            post_shift = " [POST-SHIFT ⚠]" if ts >= POST_SHIFT_TIMESTEP else ""
            print(f"             ts={ts}: {ts_counts[ts]} flagged{post_shift}")

    if not flagged:
        print("\n           Nothing to assess. Try lowering --threshold.")
        return []

    # Apply cap
    if max_transactions is not None and len(flagged) > max_transactions:
        print(f"\n           Capping at {max_transactions} transactions "
              f"(--max-transactions).")
        # Prioritise highest-scored, then by timestep
        flagged = sorted(flagged, key=lambda r: -r["illicit_score"])[:max_transactions]

    # Build InvestigationSummary objects
    summaries = [_build_summary(r) for r in flagged]
    print(f"\n           Built {len(summaries)} InvestigationSummary object(s).\n")

    # -----------------------------------------------------------------------
    # Dry-run mode: stop here, return scores only
    # -----------------------------------------------------------------------
    if dry_run:
        print("[DRY RUN] Skipping Agent 2 LLM step. Showing flagged scores:\n")
        for r in flagged:
            conf = _confidence(r["illicit_score"], r["timestep"])
            print(f"  {r['transaction_id']}  ts={r['timestep']}  "
                  f"score={r['illicit_score']:.4f}  conf={conf}  "
                  f"pred={'illicit' if r['prediction']==0 else 'licit'}")
        print(f"\n[DRY RUN] Would send {len(flagged)} transactions to Agent 2.")
        return flagged

    # -----------------------------------------------------------------------
    # Step 4: Run Agent 2 on each flagged transaction
    # -----------------------------------------------------------------------
    print("[Step 4/4] Running Agent 2 (Compliance) ...")
    print(f"           LLM model: {model_name}")
    print(f"           (This may take a while — ~10–30s per transaction)\n")

    agent = ComplianceAgent(model=model_name)
    results = []

    for i, summary in enumerate(summaries, 1):
        ts_str = f"ts={summary.timestep}"
        print(f"  [{i}/{len(summaries)}] {summary.transaction_id}  "
              f"score={summary.suspicion_score:.4f}  "
              f"conf={summary.confidence}  {ts_str}")

        if investigator_mode == "agent":
            result = agent.investigate(
                summary,
                investigator_mode="agent",
                max_steps=max_investigation_steps,
                max_tool_calls=max_tool_calls,
            )
        else:
            # Honest ablation: the pre-agent single retrieve→reason pass.
            assessment = agent.assess(
                summary,
                use_hyde=use_hyde,
                self_consistency=self_consistency,
                mode="fixed",
            )
            from agent2_investigation.investigator import ReActInvestigator
            result = ReActInvestigator(
                retriever=agent.retriever, model=model_name
            ).baseline_result(summary, assessment)
        results.append(result)
        assessment = result.assessment

        print(f"           → verdict={assessment.verdict}  "
              f"confidence={assessment.confidence:.2f}  "
              f"citations={len(assessment.citations)}  "
              f"route={result.disposition}  tools={result.trace.tool_calls_used}")

    # -----------------------------------------------------------------------
    # Output: print summary and save JSON
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")
    verdict_counts: dict[str, int] = {}
    for result in results:
        a = result.assessment
        verdict_counts[a.verdict] = verdict_counts.get(a.verdict, 0) + 1
    for verdict, count in sorted(verdict_counts.items()):
        print(f"  {verdict}: {count}")
    print(f"  Total assessments: {len(results)}")
    print(f"{'='*70}\n")

    # Save to JSON
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable = [result.model_dump(mode="json") for result in results]

    output_path.write_text(json.dumps(serializable, indent=2))
    print(f"Results saved to: {output_path}")

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Live Agent 1 (Balanced-BiEGCN) → Agent 2 (Compliance) pipeline.\n"
            "Runs the full inference + compliance assessment pipeline.\n"
            "See docs/SETUP_GUIDE.md for prerequisites."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--threshold", type=float, default=0.50,
        help="Illicit score cutoff — only transactions >= this go to Agent 2 "
             "(default: 0.50)",
    )
    parser.add_argument(
        "--timestep", type=int, default=None,
        help="Only process a specific Elliptic++ timestep (1-49). "
             "Default: all timesteps.",
    )
    parser.add_argument(
        "--model", default="llama3.1:8b",
        help="Ollama model to use for Agent 2 reasoning (default: llama3.1:8b).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Score transactions with Agent 1 but skip the Agent 2 LLM step.",
    )
    parser.add_argument(
        "--max-transactions", type=int, default=None,
        help="Maximum number of transactions to send to Agent 2 (for testing).",
    )
    parser.add_argument(
        "--no-recalibration", action="store_true",
        help="Skip per-timestep recalibration (use raw ensemble probabilities).",
    )
    parser.add_argument(
        "--hyde", action="store_true",
        help="[Research] Enable HyDE: generate a hypothetical regulatory clause "
             "via Ollama and add it as an extra retrieval pass (adds ~3-5s per transaction).",
    )
    parser.add_argument(
        "--self-consistency", action="store_true",
        help="[Research] Enable self-consistency: sample the LLM 3 times and "
             "majority-vote on the verdict / average confidence scores "
             "(adds ~2x latency per transaction).",
    )
    parser.add_argument(
        "--investigator-mode", choices=("agent", "single_pass"), default="agent",
        help="Agentic ReAct loop or single-pass ablation baseline (default: agent).",
    )
    parser.add_argument(
        "--max-investigation-steps", type=int, default=6,
        help="Bound on controller decisions per transaction (default: 6).",
    )
    parser.add_argument(
        "--max-tool-calls", type=int, default=5,
        help="Tool-call budget per agent investigation (default: 5).",
    )
    parser.add_argument(
        "--data-path", type=str, default=str(DEFAULT_DATA_PATH),
        help=f"Path to tx_data.pt (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR),
        help=f"Directory with best_seed*_long.pt files (default: {DEFAULT_CKPT_DIR}).",
    )
    parser.add_argument(
        "--output", type=str,
        default=str(_ROOT / "results" / "compliance_assessments.json"),
        help="Output JSON path (default: results/compliance_assessments.json).",
    )

    args = parser.parse_args()

    run(
        threshold=args.threshold,
        timestep_filter=args.timestep,
        model_name=args.model,
        dry_run=args.dry_run,
        max_transactions=args.max_transactions,
        apply_recalibration=not args.no_recalibration,
        data_path=Path(args.data_path),
        checkpoint_dir=Path(args.checkpoint_dir),
        output_path=Path(args.output),
        use_hyde=args.hyde,
        self_consistency=args.self_consistency,
        investigator_mode=args.investigator_mode,
        max_investigation_steps=args.max_investigation_steps,
        max_tool_calls=args.max_tool_calls,
    )
