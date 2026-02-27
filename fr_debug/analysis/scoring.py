from __future__ import annotations

import networkx as nx


def score_nodes(graph: nx.DiGraph, tags: dict[str, str]) -> dict[str, float]:
    """Assign a suspicion score (0.0–1.0) to each node."""
    latencies = [graph.nodes[n].get("latency_ms", 0.0) for n in graph.nodes]
    max_latency = max(latencies) if latencies else 1.0
    if max_latency == 0.0:
        max_latency = 1.0

    scores: dict[str, float] = {}
    for node in graph.nodes:
        data = graph.nodes[node]
        score = 1.0 if data.get("status") == "error" else 0.0

        if tags.get(node, "OK") != "OK":
            score += 0.2

        latency = data.get("latency_ms", 0.0)
        score += 0.1 * (latency / max_latency)

        scores[node] = score

    # Normalize to [0.0, 1.0]
    max_score = max(scores.values()) if scores else 1.0
    if max_score == 0.0:
        max_score = 1.0

    return {n: min(s / max_score, 1.0) for n, s in scores.items()}
