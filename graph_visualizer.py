"""
Neo4j Graph Visualizer for Prompt Optimization.
Writes iteration nodes to Neo4j, generates pyvis HTML visualization.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")


def _get_driver():
    try:
        from neo4j import GraphDatabase
        return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    except ImportError:
        return None


def _neo4j_available() -> bool:
    d = _get_driver()
    if d is None:
        return False
    try:
        d.verify_connectivity()
        d.close()
        return True
    except Exception:
        return False


def clear_optimization_graph():
    """Clear existing optimization nodes and edges."""
    d = _get_driver()
    if d is None:
        return
    try:
        with d.session() as s:
            s.run("MATCH (n:OptimizationIteration) DETACH DELETE n")
    except Exception:
        pass
    finally:
        d.close()


def add_iteration_node(
    iteration: int,
    pass_rate: float,
    prompt_text: str,
    status: str,
    prompt_change: str = "",
    fix_type: str = "",
):
    """
    Add a node for one optimization iteration.
    status: "success" (green) or "failed" (red)
    fix_type: "prompt" (blue node) or "code" (purple node) when using orchestrator
    """
    d = _get_driver()
    if d is None:
        return
    try:
        with d.session() as s:
            s.run(
                """
                MERGE (n:OptimizationIteration {iteration: $iter})
                SET n.pass_rate = $rate, n.prompt_text = $prompt, n.status = $status,
                    n.prompt_change = $change, n.fix_type = $fix_type
                """,
                iter=iteration,
                rate=pass_rate,
                prompt=prompt_text[:500],
                status=status,
                change=prompt_change[:200],
                fix_type=fix_type or "",
            )
            if iteration > 0:
                s.run(
                    """
                    MATCH (prev:OptimizationIteration {iteration: $prev})
                    MATCH (curr:OptimizationIteration {iteration: $curr})
                    MERGE (prev)-[r:prompt_evolution]->(curr)
                    SET r.change = $change, r.fix_type = $fix_type
                    """,
                    prev=iteration - 1,
                    curr=iteration,
                    change=prompt_change[:200],
                    fix_type=fix_type or "",
                )
    except Exception:
        pass
    finally:
        d.close()


def build_optimization_graph(history: list[dict]) -> dict:
    """
    Build the full optimization graph from history.
    Returns {nodes, edges} for pyvis. Works without Neo4j.
    Blue nodes: prompt fix. Purple nodes: code fix. Green/red: success/fail (when no fix_type).
    """
    nodes = []
    edges = []
    for i, h in enumerate(history):
        rate = h.get("pass_rate", 0) * 100
        status = "success" if rate >= 90 else "failed"
        fix_type = h.get("fix_type") or ""
        if fix_type == "prompt":
            color = "#3498db"  # blue
        elif fix_type == "code":
            color = "#9b59b6"  # purple
        else:
            color = "#2ecc71" if status == "success" else "#e74c3c"
        nodes.append({
            "id": i,
            "label": f"Iter {i}\n{rate:.0f}%",
            "title": f"Iteration {i}\nPass rate: {rate:.1f}%\nFix: {fix_type or 'baseline'}\nPrompt: {h.get('prompt','')[:200]}...",
            "color": color,
        })
        if i > 0:
            curr_h = history[i]
            change = curr_h.get("fix_reason") or curr_h.get("prompt_change_reason", "Rewrote prompt")[:150]
            edge_label = f"{curr_h.get('fix_type', 'prompt')}_fix" if curr_h.get("fix_type") else "prompt_evolution"
            edges.append({"from": i - 1, "to": i, "label": edge_label, "title": change})
    return {"nodes": nodes, "edges": edges}


def write_pyvis_html(history: list[dict], output_path: str = "optimization_graph.html") -> str:
    """Generate pyvis HTML from optimization history. Does not require Neo4j."""
    try:
        from pyvis.network import Network
    except ImportError:
        return ""
    data = build_optimization_graph(history)
    net = Network(directed=True, height="600px", width="100%")
    for n in data["nodes"]:
        net.add_node(n["id"], label=n["label"], title=n["title"], color=n["color"])
    for e in data["edges"]:
        net.add_edge(e["from"], e["to"], title=e.get("title", ""))
    net.set_options("""
    var options = {
      "nodes": {"font": {"size": 14}},
      "edges": {"arrows": "to"},
      "layout": {"hierarchical": {"enabled": true, "direction": "LR"}}
    }
    """)
    net.write_html(output_path)
    return output_path


def update_neo4j_from_history(history: list[dict]):
    """Sync Neo4j with history. Call if Neo4j is available."""
    if not _neo4j_available():
        return
    clear_optimization_graph()
    for i, h in enumerate(history):
        rate = h.get("pass_rate", 0)
        status = "success" if rate >= 0.9 else "failed"
        prompt = h.get("prompt", "")[:500]
        change = h.get("fix_reason") or h.get("prompt_change_reason", "")
        fix_type = h.get("fix_type", "")
        add_iteration_node(i, rate, prompt, status, change, fix_type)
