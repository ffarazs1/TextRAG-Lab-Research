"""Planning for constrained local Agentic Text-only RAG.

Plans are small lists of internal TextRAG-Lab tool calls. Generated plans are
validated against an allow-list and never execute code or external tools.
"""

from __future__ import annotations

import json
import re
from typing import Any


RETRIEVAL_TOOLS = {
    "bm25": "bm25_retrieve",
    "dense": "dense_retrieve",
    "hybrid": "hybrid_retrieve",
    "rerank": "rerank_retrieve",
}


def make_agent_plan(
    question: str,
    config: dict[str, Any],
    allowed_tools: set[str],
    generator: Any | None = None,
) -> list[dict[str, Any]]:
    """Create and validate a small tool plan."""
    mode = str(config.get("agent_planning_mode", "rule_based_plan"))
    if mode == "generator_plan" and generator is not None:
        try:
            response = generator.generate(build_generator_plan_prompt(question, config, allowed_tools))
            parsed = parse_plan(response)
            return validate_plan(parsed, allowed_tools, int(config.get("max_agent_steps", 3)))
        except Exception:
            return rule_based_plan(question, config, allowed_tools)
    return rule_based_plan(question, config, allowed_tools)


def rule_based_plan(
    question: str,
    config: dict[str, Any],
    allowed_tools: set[str],
) -> list[dict[str, Any]]:
    """Build a deterministic local plan from question cues."""
    backend = str(config.get("default_retrieval_backend", "bm25"))
    retrieval_tool = RETRIEVAL_TOOLS.get(backend, "bm25_retrieve")
    if retrieval_tool not in allowed_tools:
        retrieval_tool = next((tool for tool in RETRIEVAL_TOOLS.values() if tool in allowed_tools), "bm25_retrieve")

    top_k = max(1, int(config.get("top_k_per_step", 5)))
    complex_question = is_complex_question(question)
    max_steps = max(1, int(config.get("max_agent_steps", 3)))
    retrieval_steps: list[dict[str, Any]] = []
    if bool(config.get("allow_query_rewrite", False)) and complex_question:
        retrieval_steps.append(
            {
                "tool_name": retrieval_tool,
                "tool_input": {
                    "query": rewrite_query(question),
                    "top_k": top_k,
                    "purpose": "rewritten_query_retrieval",
                },
            }
        )
    retrieval_steps.append(
        {
            "tool_name": retrieval_tool,
            "tool_input": {"query": question, "top_k": top_k, "purpose": "primary_retrieval"},
        }
    )
    if complex_question:
        retrieval_steps.append(
            {
                "tool_name": retrieval_tool,
                "tool_input": {
                    "query": expand_query(question),
                    "top_k": top_k,
                    "purpose": "expanded_query_retrieval",
                },
            }
        )
    optional_steps = []
    if bool(config.get("allow_context_compression", False)) and "compress_context" in allowed_tools:
        optional_steps.append({"tool_name": "compress_context", "tool_input": {"max_context_tokens": 160}})
    if bool(config.get("allow_evidence_verification", False)) and "verify_evidence" in allowed_tools:
        optional_steps.append({"tool_name": "verify_evidence", "tool_input": {"threshold": 0.25}})
    if bool(config.get("allow_confidence_check", False)) and "confidence_score" in allowed_tools:
        optional_steps.append({"tool_name": "confidence_score", "tool_input": {"mode": "combined"}})
    retrieval_budget = max(1, max_steps - len(optional_steps))
    steps = [*retrieval_steps[:retrieval_budget], *optional_steps]
    return validate_plan(steps, allowed_tools, max_steps)


def validate_plan(
    plan: list[dict[str, Any]],
    allowed_tools: set[str],
    max_agent_steps: int,
) -> list[dict[str, Any]]:
    """Validate plan shape, tool names, and max step count."""
    validated = []
    for raw_step in plan[: max(1, max_agent_steps)]:
        if not isinstance(raw_step, dict):
            continue
        tool_name = str(raw_step.get("tool_name", ""))
        if tool_name not in allowed_tools:
            continue
        tool_input = raw_step.get("tool_input", {})
        if not isinstance(tool_input, dict):
            tool_input = {}
        validated.append(
            {
                "step_id": len(validated) + 1,
                "tool_name": tool_name,
                "tool_input": tool_input,
            }
        )
    return validated


def build_generator_plan_prompt(
    question: str,
    config: dict[str, Any],
    allowed_tools: set[str],
) -> str:
    """Build a restricted JSON planning prompt."""
    return (
        "Create a JSON array of at most "
        f"{int(config.get('max_agent_steps', 3))} tool steps for answering this question. "
        "Use only these tool names: "
        f"{', '.join(sorted(allowed_tools))}. "
        "Each step must have tool_name and tool_input. Do not include code, URLs, web, files, or shell commands.\n\n"
        f"Question: {question}\n\nJSON plan:"
    )


def parse_plan(text: str) -> list[dict[str, Any]]:
    """Parse a JSON-like generated plan."""
    match = re.search(r"\[[\s\S]*\]", text)
    payload = match.group(0) if match else text
    data = json.loads(payload)
    if not isinstance(data, list):
        raise ValueError("Generated plan must be a list.")
    return data


def is_complex_question(question: str) -> bool:
    """Return whether a question looks comparison, causal, or multi-hop."""
    lowered = question.lower()
    cues = (" compare ", " comparison ", " and ", " or ", " why ", " how ", " before ", " after ", " between ")
    return any(cue in f" {lowered} " for cue in cues) or len(question.split()) > 12


def rewrite_query(question: str) -> str:
    """Make a compact deterministic retrieval query."""
    tokens = [token for token in re.findall(r"[a-z0-9]+", question.lower()) if len(token) > 2]
    return " ".join(dict.fromkeys(tokens[:12])) or question


def expand_query(question: str) -> str:
    """Add broad retrieval cues for a second pass."""
    return f"{question} related evidence facts explanation"
