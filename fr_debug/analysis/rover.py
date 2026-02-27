"""
Rover: agentic search over the trace graph for cascading failures.

The Rover starts at the Failure Node and walks backward through the graph,
generates hypotheses at each step, and converges to the Root Cause Step
where confidence is highest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx


@dataclass
class RoverStep:
    """A single step in the Rover's backward walk."""
    step_index: int
    node_id: str
    op_name: str
    short_name: str
    status: str
    tag: str
    confidence: float
    hypothesis: str
    latency_ms: float
    exception: str | None


def _short_op_name(op_name: str) -> str:
    if not op_name:
        return "unknown"
    s = str(op_name).strip()
    if "/op/" in s:
        s = s.split("/op/")[-1]
    elif "/" in s:
        s = s.split("/")[-1]
    s = s.split(":")[0]
    return s.split(".")[-1] if "." in s else s


def _hypothesis_for_node(graph: nx.DiGraph, node_id: str, tag: str, step_index: int) -> str:
    """Generate a human-readable hypothesis for this step."""
    data = graph.nodes[node_id]
    op = (data.get("op_name") or "").lower()
    status = data.get("status", "ok")

    if status == "error":
        if "llm" in op or "chat" in op or "traced_llm" in op or "openai" in op:
            return f"The model call at Step {step_index} failed (API error, rate limit, or invalid response)."
        if "tool" in op or "mock_" in op:
            return f"The tool execution at Step {step_index} failed or returned an error."
        if "retriev" in op or "search" in op:
            return f"Retrieval/search at Step {step_index} failed or returned no usable results."
        return f"Step {step_index} raised an exception that may have cascaded."

    if tag == "Agent Loop":
        return f"The agent repeated the same operation too many times at Step {step_index} (possible loop)."

    if "agent" in op:
        return f"The agent's decision at Step {step_index} may have been influenced by earlier bad state or tool output."
    if "tool" in op:
        return f"The tool output at Step {step_index} may have been misinterpreted by the agent."
    if "llm" in op or "chat" in op:
        return f"The model output at Step {step_index} could have introduced incorrect context or instructions."
    if "condition" in op or "tools_condition" in op:
        return f"The routing/branching at Step {step_index} may have sent the flow down the wrong path."

    return f"Step {step_index} ({_short_op_name(data.get('op_name', ''))}) may have contributed to the failure chain."


def _backward_walk_order(graph: nx.DiGraph, failure_nodes: set[str]) -> list[str]:
    """
    Order nodes by walking backward from failure nodes (BFS over predecessors).
    Returns a list of node IDs: first failure nodes, then their ancestors,
    so that the "root cause" end of the chain appears later in the list.
    Uses sorted frontiers so the order is deterministic.
    """
    if not failure_nodes:
        return []
    # BFS from all failure nodes, following edges backward (predecessors)
    order: list[str] = []
    seen: set[str] = set()
    frontier = sorted(failure_nodes)
    while frontier:
        node = frontier.pop(0)
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        preds = [p for p in graph.predecessors(node) if p not in seen]
        for pred in sorted(preds):
            frontier.append(pred)
    return order


def run_rover(
    graph: nx.DiGraph,
    tags: dict[str, str],
    scores: dict[str, float],
    root_cause_node_id: str | None,
) -> list[RoverStep]:
    """
    Run the Rover: from failure nodes, walk backward, attach hypotheses and confidence.
    Returns steps in backward-walk order (failure first, root cause last).
    """
    error_nodes = {n for n, d in graph.nodes(data=True) if d.get("status") == "error"}
    # If no explicit errors, start from a leaf (no successors) so the backward walk is a full chain to root
    if not error_nodes and graph.nodes:
        leaves = [n for n in graph.nodes if graph.out_degree(n) == 0]
        if leaves:
            # Pick the leaf with highest score; tie-break by node_id for determinism
            leaves_sorted = sorted(
                leaves,
                key=lambda n: (scores.get(n, 0.0), n),
                reverse=True,
            )
            seed = {leaves_sorted[0]}
        else:
            seed = {next(iter(graph.nodes))}
        order = _backward_walk_order(graph, seed)
    else:
        order = _backward_walk_order(graph, error_nodes)

    steps: list[RoverStep] = []
    for idx, node_id in enumerate(order, start=1):
        data = graph.nodes[node_id]
        tag = tags.get(node_id, "OK")
        confidence = scores.get(node_id, 0.0)
        op_name = data.get("op_name", node_id)
        short_name = _short_op_name(op_name)
        hypothesis = _hypothesis_for_node(graph, node_id, tag, idx)
        steps.append(
            RoverStep(
                step_index=idx,
                node_id=node_id,
                op_name=op_name,
                short_name=short_name,
                status=data.get("status", "ok"),
                tag=tag,
                confidence=confidence,
                hypothesis=hypothesis,
                latency_ms=float(data.get("latency_ms", 0.0) or 0.0),
                exception=data.get("exception"),
            )
        )
    return steps


def get_root_cause_step(steps: list[RoverStep], root_cause_node_id: str | None) -> RoverStep | None:
    """Among Rover steps, return the one that is the root cause (by id if given, else highest confidence)."""
    if not steps:
        return None
    if root_cause_node_id:
        for s in steps:
            if s.node_id == root_cause_node_id:
                return s
    # Fallback: step with highest confidence; tie-break by step_index (earlier in chain)
    return max(steps, key=lambda s: (s.confidence, -s.step_index))
