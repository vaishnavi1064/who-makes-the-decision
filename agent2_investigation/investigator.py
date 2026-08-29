"""Bounded ReAct investigator for Agent 2.

The controller repeatedly chooses one evidence-gathering tool, observes its
structured result, and either continues or stops.  Final legal conclusions are
still produced by ``reasoner.reason`` so citation faithfulness is checked by the
same exact/normalised verifier as the single-pass baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol

import ollama
from pydantic import BaseModel, Field, ValidationError

from .reasoner import DEFAULT_MODEL, reason
from .schemas import (
    ComplianceAssessment,
    InvestigationResult,
    InvestigationStep,
    InvestigationSummary,
    InvestigationTrace,
    RetrievedClause,
)


CONTROLLER_SYSTEM_PROMPT = """You are an AML investigation controller.
Choose exactly one tool at a time, inspect its observation, and adapt the next
action. Your job is evidence collection, not inventing facts or laws.

Available tools:
- expand_counterparties(tx_id): start here to discover adjacent
  transactions and linked wallets.
- wallet_history(address): use for a wallet discovered by another tool when
  its longer-term behavior matters.
- trace_flow(tx_id, k_hops, direction): use when layering, fan-out,
  rapid movement, or source/destination of funds needs checking. k_hops is 1-3.
- cluster_membership(address): use for a discovered wallet when illicit-network
  proximity would resolve uncertainty.
- search_regulations(query, k): search applicable law after concrete graph facts
  are known. Write a focused legal question grounded in observed facts. k is 1-8.
- finish(): stop only when sufficient graph evidence and regulatory evidence
  have been gathered, or further tools cannot resolve the uncertainty.

Policy:
1. Never use or request ground-truth labels. Scores are model signals, not facts.
2. Prefer expand_counterparties before deeper wallet/flow calls.
3. Escalate to wallet_history for suspicious linked wallets; use trace_flow for
   movement across transactions; use cluster_membership for network proximity.
4. Search regulations as a tool, not as an automatic stage. At least one law
   search is normally required before finish.
5. Do not repeat the same tool with the same arguments.
6. Keep `thought` to one short, auditable decision rationale. Do not provide
   private chain-of-thought or a final compliance verdict.
7. Return one JSON object only:
   {"action":"<tool or finish>", "arguments":{},
    "thought":"<short rationale>", "confidence":0.0}
"""


DEEP_TOOLS = {"wallet_history", "trace_flow", "cluster_membership"}
# cluster_membership remains useful context, but its current label-derived
# proximity signal must not be sufficient on its own to unlock a verdict.
DEPTH_SATISFYING_TOOLS = {"wallet_history", "trace_flow"}


class ControllerDecision(BaseModel):
    action: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    thought: str = Field(min_length=1, max_length=500)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ControllerClient(Protocol):
    def decide(self, system_prompt: str, user_prompt: str) -> Mapping[str, Any]: ...


class OllamaController:
    """Small JSON-only adapter so tests can inject a deterministic mock."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 60.0,
        max_attempts: int = 2,
    ) -> None:
        self.model = model
        self.client = ollama.Client(timeout=timeout_seconds)
        self.max_attempts = max_attempts

    def decide(self, system_prompt: str, user_prompt: str) -> Mapping[str, Any]:
        last_error: Optional[Exception] = None
        for _ in range(self.max_attempts):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    options={"temperature": 0.1},
                    format="json",
                )
                content = response["message"]["content"]
                return json.loads(content)
            except Exception as exc:
                last_error = exc
        assert last_error is not None
        raise last_error


@dataclass
class InvestigatorConfig:
    max_steps: int = 6
    max_tool_calls: int = 5
    stop_confidence: float = 0.80
    max_clauses: int = 12
    observation_char_limit: int = 8_000
    # Match WalletGAT's deployed binary decision threshold. A wallet at or above
    # 0.50 is evidence worth investigating, not evidence for a final verdict.
    depth_score_threshold: float = 0.50
    max_counterparty_expansions: int = 2

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1")
        if not 0.0 <= self.stop_confidence <= 1.0:
            raise ValueError("stop_confidence must be between 0 and 1")
        if not 0.0 <= self.depth_score_threshold <= 1.0:
            raise ValueError("depth_score_threshold must be between 0 and 1")
        if self.max_counterparty_expansions < 1:
            raise ValueError("max_counterparty_expansions must be >= 1")


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, BaseModel):  # pydantic v1 compatibility
        return value.dict()
    return value


def _sanitize(value: Any) -> Any:
    """Remove evaluation-only labels recursively before the LLM sees data."""
    value = _model_dump(value)
    if isinstance(value, dict):
        return {
            str(key): _sanitize(item)
            for key, item in value.items()
            if key not in {"true_label", "label", "y"}
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


def _default_graph_tools() -> Dict[str, Callable[..., Any]]:
    # Lazy import keeps single-pass Agent 2 and retrieval evaluation independent
    # from the large graph store until an agent-mode investigation actually runs.
    from agent1_detection.tools import (
        cluster_membership,
        expand_counterparties,
        trace_flow,
        wallet_history,
    )
    return {
        "expand_counterparties": expand_counterparties,
        "wallet_history": wallet_history,
        "trace_flow": trace_flow,
        "cluster_membership": cluster_membership,
    }


class ReActInvestigator:
    """Plan → tool → observation loop with bounded cost and explicit trace."""

    TOOL_NAMES = {
        "expand_counterparties",
        "wallet_history",
        "trace_flow",
        "cluster_membership",
        "search_regulations",
        "finish",
    }

    def __init__(
        self,
        retriever: Any,
        model: str = DEFAULT_MODEL,
        controller: Optional[ControllerClient] = None,
        graph_tools: Optional[Dict[str, Callable[..., Any]]] = None,
        config: Optional[InvestigatorConfig] = None,
        reason_fn: Callable[..., ComplianceAssessment] = reason,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.controller = controller or OllamaController(model)
        self.graph_tools = graph_tools or _default_graph_tools()
        self.config = config or InvestigatorConfig()
        self.reason_fn = reason_fn

    def investigate(self, inv: InvestigationSummary) -> InvestigationResult:
        steps: List[InvestigationStep] = []
        observations: List[Dict[str, Any]] = []
        clauses: List[RetrievedClause] = []
        seen_calls: set[str] = set()
        discovered_wallets: set[str] = set()
        discovered_wallet_scores: Dict[str, float] = {}
        tool_calls = 0
        law_searched = False
        stop_reason = "step_limit_reached"

        safe_inv = inv.model_copy(update={
            "transaction_features": _sanitize(inv.transaction_features),
        })

        for step_index in range(1, self.config.max_steps + 1):
            if tool_calls >= self.config.max_tool_calls:
                stop_reason = "tool_budget_exhausted"
                break

            try:
                raw_decision = self.controller.decide(
                    CONTROLLER_SYSTEM_PROMPT,
                    self._controller_prompt(safe_inv, observations, steps, tool_calls),
                )
                decision = ControllerDecision.model_validate(raw_decision)
            except Exception as exc:
                depth_required = self._requires_deep_investigation(safe_inv, observations)
                depth_complete = bool(
                    self._successful_depth_tools(steps) & DEPTH_SATISFYING_TOOLS
                )
                flow_required = self._requires_flow_investigation(safe_inv, observations)
                flow_complete = self._flow_complete(steps)
                if not observations:
                    decision = ControllerDecision(
                        action="expand_counterparties",
                        arguments={"tx_id": inv.transaction_id},
                        thought="Controller fallback: begin with first-hop graph discovery.",
                        confidence=0.0,
                    )
                elif flow_required and not flow_complete and depth_complete:
                    decision = ControllerDecision(
                        action="trace_flow",
                        arguments={"tx_id": inv.transaction_id, "k_hops": 2, "direction": "both"},
                        thought="Flow safeguard: trace movement before stopping. Controller fallback was used.",
                        confidence=0.0,
                    )
                elif depth_required and not depth_complete:
                    action, arguments, rationale = self._forced_depth_action(
                        inv.transaction_id, discovered_wallets, discovered_wallet_scores
                    )
                    decision = ControllerDecision(
                        action=action,
                        arguments=arguments,
                        thought=f"{rationale} Controller fallback was used.",
                        confidence=0.0,
                    )
                elif not law_searched:
                    decision = ControllerDecision(
                        action="search_regulations",
                        arguments={
                            "query": self._fallback_regulation_query(safe_inv, observations),
                            "k": min(5, self.config.max_clauses),
                        },
                        thought="Controller fallback: gather required legal grounding.",
                        confidence=0.0,
                    )
                else:
                    steps.append(InvestigationStep(
                        step_index=step_index,
                        thought="Controller could not produce a valid next action.",
                        tool="finish",
                        observation={"error": str(exc)},
                        status="error",
                    ))
                    stop_reason = "controller_failure"
                    break

            action = decision.action
            if action not in self.TOOL_NAMES:
                steps.append(InvestigationStep(
                    step_index=step_index, thought=decision.thought, tool="finish",
                    arguments=decision.arguments,
                    observation={"error": f"Unknown action: {action}"}, status="error",
                    policy_confidence=decision.confidence,
                ))
                stop_reason = "controller_failure"
                break

            depth_required = self._requires_deep_investigation(safe_inv, observations)
            depth_tools_used = self._successful_depth_tools(steps)
            depth_complete = bool(depth_tools_used & DEPTH_SATISFYING_TOOLS)
            flow_required = self._requires_flow_investigation(safe_inv, observations)
            flow_complete = self._flow_complete(steps)
            calls_remaining = self.config.max_tool_calls - tool_calls
            steps_remaining = self.config.max_steps - step_index + 1
            capacity = min(calls_remaining, steps_remaining)
            required_calls = (
                int(not law_searched)
                + int(depth_required and not depth_complete)
                + int(flow_required and not flow_complete and depth_complete)
            )

            # Convert an early finish into the missing evidence-gathering action.
            # This keeps the policy adaptive while making investigation depth a
            # controller invariant rather than a prompt-only suggestion.
            if action == "finish" and depth_required and not depth_complete and capacity >= required_calls:
                action, arguments, rationale = self._forced_depth_action(
                    inv.transaction_id, discovered_wallets, discovered_wallet_scores
                )
                decision = decision.model_copy(update={
                    "action": action,
                    "arguments": arguments,
                    "thought": rationale,
                })
            elif action == "finish" and flow_required and not flow_complete and capacity >= required_calls:
                decision = decision.model_copy(update={
                    "action": "trace_flow",
                    "arguments": {"tx_id": inv.transaction_id, "k_hops": 2, "direction": "both"},
                    "thought": "Flow safeguard: trace movement before stopping.",
                })
                action = "trace_flow"
            elif action == "finish" and not law_searched and capacity >= required_calls:
                action = "search_regulations"
                decision = decision.model_copy(update={
                    "action": action,
                    "arguments": {
                        "query": self._fallback_regulation_query(safe_inv, observations),
                        "k": min(5, self.config.max_clauses),
                    },
                    "thought": "Gather required legal grounding before stopping.",
                })

            # If exactly enough budget/steps remain for outstanding requirements,
            # execute them now. Depth comes first so the law query can reflect the
            # graph evidence. Impossible configurations still prioritise law.
            if (
                action != "finish"
                and required_calls > 0
                and capacity == required_calls
                and depth_required
                and not depth_complete
            ):
                action, arguments, rationale = self._forced_depth_action(
                    inv.transaction_id, discovered_wallets, discovered_wallet_scores
                )
                decision = decision.model_copy(update={
                    "action": action, "arguments": arguments, "thought": rationale,
                })
            elif (
                action != "finish" and required_calls > 0 and capacity == required_calls
                and flow_required and not flow_complete and depth_complete
            ):
                action = "trace_flow"
                decision = decision.model_copy(update={
                    "action": action,
                    "arguments": {"tx_id": inv.transaction_id, "k_hops": 2, "direction": "both"},
                    "thought": "Reserve capacity for required flow corroboration.",
                })

            successful_expansions = sum(
                step.tool == "expand_counterparties" and step.status == "ok"
                for step in steps
            )
            if (
                action == "expand_counterparties"
                and successful_expansions >= self.config.max_counterparty_expansions
            ):
                action, arguments, rationale = self._forced_depth_action(
                    inv.transaction_id, discovered_wallets, discovered_wallet_scores
                )
                decision = decision.model_copy(update={
                    "action": action, "arguments": arguments,
                    "thought": rationale,
                })

            # Preserve one call for legal grounding. This is a budget guard,
            # not a fixed retrieval stage: earlier law searches remain entirely
            # controller-selected, but the agent may not spend its whole budget
            # on graph traversal and then claim a compliance verdict without law.
            if (
                action != "finish"
                and not law_searched
                and (
                    self.config.max_tool_calls - tool_calls == 1
                    or step_index == self.config.max_steps
                )
            ):
                action = "search_regulations"
                decision = decision.model_copy(update={
                    "action": action,
                    "arguments": {
                        "query": self._fallback_regulation_query(safe_inv, observations),
                        "k": min(5, self.config.max_clauses),
                    },
                    "thought": (
                        "Reserve the final tool call for legal grounding based on "
                        "the graph evidence gathered so far."
                    ),
                })

            if action == "finish":
                depth_required = self._requires_deep_investigation(safe_inv, observations)
                depth_tools_used = self._successful_depth_tools(steps)
                depth_complete = bool(depth_tools_used & DEPTH_SATISFYING_TOOLS)
                flow_required = self._requires_flow_investigation(safe_inv, observations)
                flow_complete = self._flow_complete(steps)
                can_stop = (
                    law_searched
                    and decision.confidence >= self.config.stop_confidence
                    and (not depth_required or depth_complete)
                    and (not flow_required or flow_complete)
                )
                steps.append(InvestigationStep(
                    step_index=step_index,
                    thought=decision.thought,
                    tool="finish",
                    arguments={},
                    observation={
                        "accepted": can_stop,
                        "law_searched": law_searched,
                        "depth_required": depth_required,
                        "depth_complete": depth_complete,
                        "depth_tools_used": sorted(depth_tools_used),
                        "flow_required": flow_required,
                        "flow_complete": flow_complete,
                        "required_confidence": self.config.stop_confidence,
                    },
                    status="stopped" if can_stop else "error",
                    policy_confidence=decision.confidence,
                ))
                if can_stop:
                    stop_reason = "policy_confident"
                    break
                continue

            execution_started = False
            try:
                arguments = self._validate_arguments(
                    action, decision.arguments, inv.transaction_id, discovered_wallets
                )
                signature = json.dumps([action, arguments], sort_keys=True)
                if signature in seen_calls:
                    raise ValueError("duplicate tool call")
                seen_calls.add(signature)
                execution_started = True
                tool_calls += 1
                result = self._execute(action, arguments)

                if action == "search_regulations":
                    new_clauses = result
                    clauses = self._merge_clauses(clauses, new_clauses)
                    law_searched = True
                    observation = {
                        "clauses": [_sanitize(c) for c in new_clauses],
                        "n_unique_clauses_total": len(clauses),
                    }
                else:
                    observation = _sanitize(result)
                    discovered_wallets.update(self._wallets_from(observation))
                    discovered_wallet_scores.update(self._wallet_scores_from(observation))

                observation = self._bound_observation(observation)
                observations.append({
                    "step": step_index, "tool": action,
                    "arguments": arguments, "observation": observation,
                })
                steps.append(InvestigationStep(
                    step_index=step_index, thought=decision.thought, tool=action,
                    arguments=arguments, observation=observation, status="ok",
                    policy_confidence=decision.confidence,
                ))
            except Exception as exc:
                # Invalid/repeated policy proposals cost a controller step but
                # not a tool call. A tool that actually began execution does
                # consume budget even if the underlying operation failed.
                observation = {"error": str(exc)}
                observations.append({
                    "step": step_index, "tool": action,
                    "arguments": decision.arguments, "observation": observation,
                })
                steps.append(InvestigationStep(
                    step_index=step_index, thought=decision.thought, tool=action,
                    arguments=decision.arguments, observation=observation,
                    status="error", policy_confidence=decision.confidence,
                ))

        if tool_calls >= self.config.max_tool_calls and stop_reason == "step_limit_reached":
            stop_reason = "tool_budget_exhausted"

        grounded_inv = self._with_graph_evidence(safe_inv, observations)
        depth_required = self._requires_deep_investigation(safe_inv, observations)
        depth_tools_used = self._successful_depth_tools(steps)
        depth_complete = bool(depth_tools_used & DEPTH_SATISFYING_TOOLS)
        flow_required = self._requires_flow_investigation(safe_inv, observations)
        flow_complete = self._flow_complete(steps)
        metadata = {
            "mode": "agent",
            "react": {
                "stop_reason": stop_reason,
                "tool_calls_used": tool_calls,
                "max_steps": self.config.max_steps,
                "max_tool_calls": self.config.max_tool_calls,
                "law_searched": law_searched,
                "depth_required": depth_required,
                "depth_complete": depth_complete,
                "depth_tools_used": sorted(depth_tools_used),
                "shallow_stop": depth_required and not depth_complete,
                "flow_required": flow_required,
                "flow_complete": flow_complete,
                "flow_missed": flow_required and not flow_complete,
            },
        }
        assessment = self.reason_fn(
            grounded_inv,
            clauses[: self.config.max_clauses],
            model=self.model,
            n_samples=1,
            retrieval_metadata=metadata,
        )
        trace = InvestigationTrace(
            transaction_id=inv.transaction_id,
            mode="agent",
            steps=steps,
            stop_reason=stop_reason,
            max_steps=self.config.max_steps,
            max_tool_calls=self.config.max_tool_calls,
            tool_calls_used=tool_calls,
            unique_tools_used=sorted({s.tool for s in steps if s.tool != "finish"}),
        )
        return self._result(inv, assessment, trace)

    def baseline_result(
        self,
        inv: InvestigationSummary,
        assessment: ComplianceAssessment,
    ) -> InvestigationResult:
        trace = InvestigationTrace(
            transaction_id=inv.transaction_id,
            mode="single_pass",
            steps=[],
            stop_reason="single_pass_baseline",
            max_steps=0,
            max_tool_calls=0,
            tool_calls_used=0,
        )
        return self._result(inv, assessment, trace)

    def _result(
        self,
        inv: InvestigationSummary,
        assessment: ComplianceAssessment,
        trace: InvestigationTrace,
    ) -> InvestigationResult:
        try:
            from triage.router import route
            decision = route(inv, assessment)
            route_data = decision.model_dump(mode="json")
            disposition = {
                "full_sar": "sar",
                "gap_alert": "rule_gap",
                "reeval_note": "monitor",
                "audit_log_only": "clear",
            }[decision.report_kind.value]
        except Exception as exc:  # triage remains an optional downstream seam
            route_data = {"error": str(exc)}
            disposition = "monitor"
        return InvestigationResult(
            transaction_id=inv.transaction_id,
            assessment=assessment,
            trace=trace,
            disposition=disposition,
            router_decision=route_data,
        )

    def _controller_prompt(
        self,
        inv: InvestigationSummary,
        observations: List[Dict[str, Any]],
        steps: List[InvestigationStep],
        tool_calls: int,
    ) -> str:
        depth_required = self._requires_deep_investigation(inv, observations)
        depth_tools_used = self._successful_depth_tools(steps)
        flow_required = self._requires_flow_investigation(inv, observations)
        state = {
            "investigation": _sanitize(inv),
            "observations": observations,
            "depth_policy": {
                "depth_required": depth_required,
                "depth_complete": bool(depth_tools_used & DEPTH_SATISFYING_TOOLS),
                "depth_tools_used": sorted(depth_tools_used),
                "tools_that_satisfy_depth": sorted(DEPTH_SATISFYING_TOOLS),
                "flow_required": flow_required,
                "flow_complete": self._flow_complete(steps),
            },
            "budget": {
                "tool_calls_used": tool_calls,
                "tool_calls_remaining": self.config.max_tool_calls - tool_calls,
                "stop_confidence": self.config.stop_confidence,
            },
        }
        return "CURRENT INVESTIGATION STATE\n" + json.dumps(state, indent=2, default=str)

    def _requires_deep_investigation(
        self,
        inv: InvestigationSummary,
        observations: List[Dict[str, Any]],
    ) -> bool:
        if inv.suspicion_score >= self.config.depth_score_threshold:
            return True
        # A low-confidence root plus an available wallet path is precisely the
        # ambiguous situation where shallow stopping is unsafe, even when the
        # first-hop wallet model score is below threshold.
        if inv.confidence == "low" and self._has_wallet_evidence(observations):
            return True
        return any(
            score >= self.config.depth_score_threshold
            for score in self._risk_scores_from(observations)
        )

    def _requires_flow_investigation(
        self,
        inv: InvestigationSummary,
        observations: List[Dict[str, Any]],
    ) -> bool:
        pattern_text = " ".join(
            f"{p.name} {p.description}" for p in inv.patterns
        ).lower()
        if any(token in pattern_text for token in (
            "layer", "peel", "flow", "fan-out", "fan out", "rapid", "structur"
        )):
            return True
        for item in observations:
            obs = item.get("observation", {}) if isinstance(item, dict) else {}
            if not isinstance(obs, dict):
                continue
            fanout = max(
                len(obs.get("upstream_transactions", []) or []),
                len(obs.get("downstream_transactions", []) or []),
                int(obs.get("n_upstream_transactions", 0) or 0),
                int(obs.get("n_downstream_transactions", 0) or 0),
            )
            if fanout >= 3:
                return True
        # Ambiguous low-confidence roots are the exact hard-case cohort where
        # first-hop wallet evidence must be corroborated by transaction flow.
        return inv.confidence == "low" and self._has_wallet_evidence(observations)

    @staticmethod
    def _flow_complete(steps: List[InvestigationStep]) -> bool:
        return any(step.tool == "trace_flow" and step.status == "ok" for step in steps)

    @staticmethod
    def _has_wallet_evidence(value: Any) -> bool:
        if isinstance(value, dict):
            if isinstance(value.get("address"), str):
                return True
            if isinstance(value.get("n_discovered_wallets"), int) and value["n_discovered_wallets"] > 0:
                return True
            return any(ReActInvestigator._has_wallet_evidence(item) for item in value.values())
        if isinstance(value, list):
            return any(ReActInvestigator._has_wallet_evidence(item) for item in value)
        return False

    @staticmethod
    def _successful_depth_tools(steps: List[InvestigationStep]) -> set[str]:
        return {
            step.tool for step in steps
            if step.status == "ok" and step.tool in DEEP_TOOLS
        }

    @staticmethod
    def _risk_scores_from(value: Any) -> List[float]:
        scores: List[float] = []
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {
                    "illicit_score",
                    "suspicion_score",
                    "max_illicit_score_encountered",
                    "max_observed_risk_score",
                }:
                    if isinstance(item, (int, float)) and not isinstance(item, bool):
                        scores.append(float(item))
                else:
                    scores.extend(ReActInvestigator._risk_scores_from(item))
        elif isinstance(value, list):
            for item in value:
                scores.extend(ReActInvestigator._risk_scores_from(item))
        return scores

    @staticmethod
    def _wallet_scores_from(value: Any) -> Dict[str, float]:
        found: Dict[str, float] = {}
        if isinstance(value, dict):
            address = value.get("address")
            score = value.get("illicit_score")
            if isinstance(address, str) and isinstance(score, (int, float)) and not isinstance(score, bool):
                found[address] = float(score)
            for item in value.values():
                found.update(ReActInvestigator._wallet_scores_from(item))
        elif isinstance(value, list):
            for item in value:
                found.update(ReActInvestigator._wallet_scores_from(item))
        return found

    @staticmethod
    def _forced_depth_action(
        root_transaction_id: str,
        discovered_wallets: set[str],
        discovered_wallet_scores: Dict[str, float],
    ) -> tuple[str, Dict[str, Any], str]:
        if discovered_wallets:
            address = max(
                discovered_wallets,
                key=lambda item: (discovered_wallet_scores.get(item, -1.0), item),
            )
            return (
                "wallet_history",
                {"address": address},
                "Depth safeguard: inspect the highest-risk discovered wallet before stopping.",
            )
        return (
            "trace_flow",
            {"tx_id": root_transaction_id, "k_hops": 2, "direction": "both"},
            "Depth safeguard: trace the transaction flow before stopping.",
        )

    def _validate_arguments(
        self,
        action: str,
        raw: Mapping[str, Any],
        root_transaction_id: str,
        discovered_wallets: set[str],
    ) -> Dict[str, Any]:
        args = dict(raw)
        if action == "expand_counterparties":
            tx_id = str(args.get("tx_id", args.get("transaction_id", root_transaction_id)))
            return {"tx_id": tx_id}
        if action == "trace_flow":
            tx_id = str(args.get("tx_id", args.get("transaction_id", root_transaction_id)))
            k_hops = int(args.get("k_hops", 2))
            direction = str(args.get("direction", "both"))
            if not 1 <= k_hops <= 3:
                raise ValueError("trace_flow k_hops must be between 1 and 3")
            if direction not in {"upstream", "downstream", "both"}:
                raise ValueError("invalid trace_flow direction")
            return {"tx_id": tx_id, "k_hops": k_hops, "direction": direction}
        if action in {"wallet_history", "cluster_membership"}:
            address = str(args.get("address", ""))
            if not address:
                raise ValueError(f"{action} requires address")
            if address not in discovered_wallets:
                raise ValueError("wallet address was not discovered by a prior tool")
            return {"address": address}
        if action == "search_regulations":
            query = str(args.get("query", "")).strip()
            if len(query) < 12:
                raise ValueError("search_regulations requires a focused query")
            return {"query": query, "k": max(1, min(int(args.get("k", 5)), 8))}
        raise ValueError(f"unsupported tool: {action}")

    def _execute(self, action: str, arguments: Dict[str, Any]) -> Any:
        if action == "search_regulations":
            clauses = self.retriever.search(
                arguments["query"], k=arguments["k"], use_mmr=True
            )
            # reasoner Rule 4 requires an auditable query label on every clause.
            return [
                clause.model_copy(update={
                    "source": f"{clause.source}  [query: agent_regulation_search]"
                })
                for clause in clauses
            ]
        return self.graph_tools[action](**arguments)

    @staticmethod
    def _fallback_regulation_query(
        inv: InvestigationSummary,
        observations: List[Dict[str, Any]],
    ) -> str:
        tools = ", ".join(item["tool"] for item in observations) or "initial scoring"
        return (
            "What AML suspicious activity reporting, customer due diligence, "
            "and transaction-monitoring obligations apply to a cryptocurrency "
            f"transaction scored {inv.suspicion_score:.2f}, considering evidence "
            f"gathered through {tools}?"
        )

    @staticmethod
    def _wallets_from(observation: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(observation, dict):
            if isinstance(observation.get("address"), str):
                found.add(observation["address"])
            for value in observation.values():
                found.update(ReActInvestigator._wallets_from(value))
        elif isinstance(observation, list):
            for value in observation:
                found.update(ReActInvestigator._wallets_from(value))
        return found

    @staticmethod
    def _merge_clauses(
        existing: List[RetrievedClause], new: List[RetrievedClause]
    ) -> List[RetrievedClause]:
        merged: Dict[tuple[str, str, Optional[int]], RetrievedClause] = {
            (c.document, c.text, c.page): c for c in existing
        }
        for clause in new:
            key = (clause.document, clause.text, clause.page)
            if key not in merged or clause.score > merged[key].score:
                merged[key] = clause
        return sorted(merged.values(), key=lambda c: c.score, reverse=True)

    def _bound_observation(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        encoded = json.dumps(observation, default=str)
        if len(encoded) <= self.config.observation_char_limit:
            return observation
        risk_scores = self._risk_scores_from(observation)
        discovered_wallets = self._wallets_from(observation)
        return {
            "truncated": True,
            "original_chars": len(encoded),
            "preview": encoded[: self.config.observation_char_limit],
            # Preserve the machine-readable trigger even when the detailed
            # observation is too large for the controller context window.
            "max_observed_risk_score": max(risk_scores) if risk_scores else None,
            "n_discovered_wallets": len(discovered_wallets),
            "n_upstream_transactions": len(observation.get("upstream_transactions", []) or []),
            "n_downstream_transactions": len(observation.get("downstream_transactions", []) or []),
        }

    @staticmethod
    def _with_graph_evidence(
        inv: InvestigationSummary,
        observations: List[Dict[str, Any]],
    ) -> InvestigationSummary:
        graph_only = [item for item in observations if item["tool"] != "search_regulations"]
        evidence = json.dumps(graph_only, indent=2, default=str)
        notes = (inv.notes or "") + (
            "\n\nAGENT-GATHERED GRAPH EVIDENCE (tool observations; not law and not "
            "independently citable):\n" + evidence
        )
        tools = sorted({item.get("tool") for item in graph_only if item.get("tool")})
        risk_scores = ReActInvestigator._risk_scores_from(graph_only)
        summary = {
            "tools_used": tools,
            "progressed_beyond_expansion": any(tool in DEEP_TOOLS for tool in tools),
            "flow_traced": "trace_flow" in tools,
            "max_observed_risk_score": max(risk_scores) if risk_scores else None,
            "n_discovered_wallets": len(ReActInvestigator._wallets_from(graph_only)),
        }
        return inv.model_copy(update={
            "notes": notes,
            "graph_evidence": graph_only,
            "graph_evidence_summary": summary,
        })
