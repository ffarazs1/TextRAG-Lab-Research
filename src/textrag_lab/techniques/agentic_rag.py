"""Constrained local Agentic Text-only RAG technique."""

from __future__ import annotations

from typing import Any

from textrag_lab.agents.agent_executor import execute_agent_plan
from textrag_lab.agents.agentic_planner import make_agent_plan
from textrag_lab.agents.tool_registry import allowed_tools_for_config
from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt


MOCK_ANSWER = "Mock answer using agent-collected evidence"


class AgenticRAGTechnique(BaseTechnique):
    """Plan safe internal tool calls, collect evidence, then answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Agentic Text-only RAG for one question."""
        generator_name = str(config.get("generator", "mock"))
        generator = make_generator(config) if is_real_generator_mode(generator_name) else None
        allowed_tools = allowed_tools_for_config(config)
        plan = make_agent_plan(question, config, allowed_tools, generator)
        execution = execute_agent_plan(question, plan, config)
        evidence = execution["evidence"]
        final_context_k = max(1, int(config.get("final_context_k", 8)))
        final_docs = sorted(
            evidence,
            key=lambda doc: float(doc.get("score", 0.0) or 0.0),
            reverse=True,
        )[:final_context_k]
        answer = generate_answer(question, plan, final_docs, config, generator)
        citations = [str(doc.get("chunk_id", "")) for doc in final_docs]
        tool_trace = execution["tool_trace"]
        executed_tools = [str(row.get("tool_name", "")) for row in tool_trace if row.get("status") == "success"]
        confidence = execution.get("confidence") or {}

        return make_result(
            answer=answer,
            retrieved_docs=final_docs,
            citations=citations,
            metadata={
                "technique": "Agentic Text-only RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "agent_planning_mode": str(config.get("agent_planning_mode", "rule_based_plan")),
                "max_agent_steps": max(1, int(config.get("max_agent_steps", 3))),
                "actual_agent_steps": len(tool_trace),
                "default_retrieval_backend": str(config.get("default_retrieval_backend", "bm25")),
                "allowed_tools": sorted(allowed_tools),
                "executed_tools": executed_tools,
                "stopping_policy": str(config.get("stopping_policy", "stop_after_max_steps")),
                "stop_reason": execution["stop_reason"],
                "final_context_k": final_context_k,
                "unique_evidence_count": len(evidence),
                "evidence_verified": bool(execution.get("verification")),
                "confidence_score": float(confidence.get("final_confidence_score", 0.0) or 0.0),
                "agent_plan": plan,
                "tool_trace": tool_trace,
                "retrieved_chunks_per_step": retrieved_chunks_per_step(tool_trace),
                "verification_result": execution.get("verification"),
                "confidence_result": execution.get("confidence"),
                "compressed_context": execution.get("compressed_context"),
                "final_selected_evidence": final_docs,
                "final_answer": answer,
                "agent_failure_count": int(execution.get("failures", 0)),
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Agentic Text-only RAG for one query."""
    return AgenticRAGTechnique().run_query(question, config)


def make_generator(config: dict[str, Any]) -> BaseGenerator:
    """Create a real generator from run config."""
    return make_configured_generator(config)


def generate_answer(
    question: str,
    plan: list[dict[str, Any]],
    final_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate the final answer from collected evidence."""
    if generator is None:
        return MOCK_ANSWER
    plan_summary = "; ".join(str(step.get("tool_name", "")) for step in plan)
    prompt = build_answer_prompt(question, final_docs, config)
    return generator.generate(f"Agent plan: {plan_summary}\n\n{prompt}")


def retrieved_chunks_per_step(tool_trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract retrieved chunk ids per trace row."""
    rows = []
    for trace in tool_trace:
        output = trace.get("tool_output_summary", {})
        if isinstance(output, dict) and "chunk_ids" in output:
            rows.append(
                {
                    "step_id": trace.get("step_id"),
                    "tool_name": trace.get("tool_name"),
                    "chunk_ids": output.get("chunk_ids", []),
                }
            )
    return rows
