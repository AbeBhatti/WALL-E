from __future__ import annotations

import networkx as nx


def tag_node(graph: nx.DiGraph, call_id: str) -> str:
    """Return the MAST tag for a single node."""
    data = graph.nodes[call_id]
    op = data.get("op_name", "").lower()
    status = data.get("status", "ok")

    if status == "error":
        if any(kw in op for kw in ("llm", "chat", "traced_llm")):
            return "Model Failure"
        if any(kw in op for kw in ("web_search", "retriev")):
            return "Retrieval Failure"
        # Tool failure: any op that errors and doesn't match above
        return "Tool Failure"

    # Agent loop: more than 3 ancestors with the same op_name
    ancestors = list(nx.ancestors(graph, call_id))
    same_op_ancestors = [
        a for a in ancestors if graph.nodes[a].get("op_name") == data.get("op_name")
    ]
    if len(same_op_ancestors) > 3:
        return "Agent Loop"

    return "OK"


def tag_all(graph: nx.DiGraph) -> dict[str, str]:
    """Return {call_id: tag} for all nodes."""
    return {n: tag_node(graph, n) for n in graph.nodes}
