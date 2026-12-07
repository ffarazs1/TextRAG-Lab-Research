"""Executor for constrained local Agentic Text-only RAG plans."""

from __future__ import annotations

from typing import Any

from textrag_lab.agents.tool_registry import dedupe_docs, execute_tool


def execute_agent_plan(
    question: str,
    plan: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Execute a validated plan with safe internal tools only."""
    state: dict[str, Any] = {
        "question": question,
        "evidence": [],
        "draft_answer": "Draft answer pending final synthesis.",
    }
    tool_trace = []
    stop_reason = "max_steps_reached"
    failures = 0
    max_steps = max(1, int(config.get("max_agent_steps", 3)))
    stopping_policy = str(config.get("stopping_policy", "stop_after_max_steps"))

    for step in plan[:max_steps]:
        status = "success"
        output: dict[str, Any]
        try:
            output = execute_tool(str(step["tool_name"]), dict(step.get("tool_input", {})), state, config)
        except Exception as exc:  # noqa: BLE001 - keep the agent loop contained.
            failures += 1
            status = "failed"
            output = {"error": f"{type(exc).__name__}: {exc}"}
        trace_row = {
            "step_id": int(step.get("step_id", len(tool_trace) + 1)),
            "tool_name": str(step.get("tool_name", "")),
            "tool_input": dict(step.get("tool_input", {})),
            "tool_output_summary": summarize_output(output),
            "status": status,
        }
        tool_trace.append(trace_row)

        if should_stop(stopping_policy, state, status):
            stop_reason = stopping_policy
            break
    else:
        if len(plan) < max_steps:
            stop_reason = "plan_exhausted"

    evidence = dedupe_docs(state["evidence"])
    return {
        "tool_trace": tool_trace,
        "evidence": evidence,
        "stop_reason": stop_reason,
        "failures": failures,
        "verification": state.get("verification"),
        "confidence": state.get("confidence"),
        "compressed_context": state.get("compressed_context"),
    }


def summarize_output(output: dict[str, Any]) -> dict[str, Any]:
    """Summarize tool output without duplicating huge evidence payloads."""
    summary = {}
    for key, value in output.items():
        if key == "retrieved_docs":
            summary["retrieved_count"] = len(value) if isinstance(value, list) else 0
        elif isinstance(value, (str, int, float, bool)) or value is None:
            summary[key] = value
        elif isinstance(value, list):
            summary[key] = value[:20]
        elif isinstance(value, dict):
            summary[key] = {
                sub_key: sub_value
                for sub_key, sub_value in value.items()
                if isinstance(sub_value, (str, int, float, bool)) or sub_value is None
            }
    return summary


def should_stop(stopping_policy: str, state: dict[str, Any], status: str) -> bool:
    """Apply the configured stop policy."""
    if status != "success":
        return False
    if stopping_policy == "stop_after_first_sufficient_evidence":
        verification = state.get("verification")
        return bool(verification and verification.get("passed"))
    if stopping_policy == "stop_when_confident":
        confidence = state.get("confidence")
        return bool(confidence and float(confidence.get("final_confidence_score", 0.0)) >= 0.5)
    return False

