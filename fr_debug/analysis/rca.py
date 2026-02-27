from __future__ import annotations

import networkx as nx


def find_root_cause(graph: nx.DiGraph) -> str | None:
    """Find the deepest error ancestor with no error predecessor."""
    error_nodes = {n for n, d in graph.nodes(data=True) if d.get("status") == "error"}
    if not error_nodes:
        return None

    # For each error node, walk backwards to find the deepest one
    # whose predecessors are all non-error (i.e., the root cause)
    root_causes = []
    for node in error_nodes:
        error_preds = [p for p in graph.predecessors(node) if p in error_nodes]
        if not error_preds:
            root_causes.append(node)

    if not root_causes:
        return next(iter(error_nodes))

    # Among root causes, prefer the one with the most error descendants
    def error_descendant_count(n: str) -> int:
        return sum(
            1 for d in nx.descendants(graph, n) if d in error_nodes
        )

    return max(root_causes, key=error_descendant_count)
