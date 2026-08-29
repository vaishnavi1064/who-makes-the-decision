"""Run Person 2 on one transaction without rerunning Agent 1 inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent1_detection.graph_store import get_graph_store

from .compliance_agent import ComplianceAgent
from .schemas import InvestigationSummary


def _confidence(score: float, timestep: int | None) -> str:
    if timestep is not None and timestep >= 43:
        return "low"
    if score >= 0.70:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Agent 2 investigator on one cached Agent 1 transaction."
    )
    parser.add_argument("transaction_id", help="node_<idx> or original transaction id")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--mode", choices=("agent", "single_pass"), default="agent")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--max-tool-calls", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    store = get_graph_store()
    idx = store.resolve_tx_idx(args.transaction_id)
    tx_id = store.tx_node_id(idx)
    score = store.tx_score(idx)
    if score is None:
        parser.error(
            "No cached Agent 1 score for this transaction. Run "
            "`python -m agent1_detection.build_score_cache` first."
        )
    timestep = store.tx_timestep(idx)
    summary = InvestigationSummary(
        transaction_id=tx_id,
        suspicion_score=score,
        confidence=_confidence(score, timestep),
        timestep=timestep,
        patterns=[],
        transaction_features={"illicit_score": score, "timestep": timestep},
        notes="Loaded from Person 1's cached score; Agent 1 inference was not rerun.",
    )

    result = ComplianceAgent(model=args.model).investigate(
        summary,
        investigator_mode=args.mode,
        max_steps=args.max_steps,
        max_tool_calls=args.max_tool_calls,
    )
    payload = result.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
        print(f"Saved investigation to {args.output}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
