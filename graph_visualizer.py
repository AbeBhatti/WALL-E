"""
Neo4j Graph Visualizer for Prompt Optimization.
Writes iteration nodes to Neo4j, generates pyvis HTML visualization.

Neo4j Browser styling: add to the style sheet (paintbrush icon):
  node.OptimizationIteration { color: #2980b9; border-color: #1a5276; }
  node.OptimizationIteration[fix_type="code"] { color: #8e44ad; }
  node.OptimizationIteration[status="failed"] { color: #c0392b; }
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


def _node_color(fix_type: str, status: str) -> str:
    """Return hex color for Neo4j/pyvis node."""
    if fix_type == "prompt":
        return "#2980b9"
    if fix_type == "code":
        return "#8e44ad"
    return "#27ae60" if status == "success" else "#c0392b"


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
    color = _node_color(fix_type or "", status)
    try:
        with d.session() as s:
            s.run(
                """
                MERGE (n:OptimizationIteration {iteration: $iter})
                SET n.pass_rate = $rate, n.prompt_text = $prompt, n.status = $status,
                    n.prompt_change = $change, n.fix_type = $fix_type, n.color = $color
                """,
                iter=iteration,
                rate=pass_rate,
                prompt=prompt_text[:500],
                status=status,
                change=prompt_change[:200],
                fix_type=fix_type or "",
                color=color,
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
    """
    nodes = []
    edges = []
    for i, h in enumerate(history):
        rate = h.get("pass_rate", 0) * 100
        status = "success" if rate >= 90 else "failed"
        fix_type = h.get("fix_type") or ""
        if fix_type == "prompt":
            color = "#2980b9"
            border = "#1a5276"
        elif fix_type == "code":
            color = "#8e44ad"
            border = "#6c3483"
        else:
            color = "#27ae60" if status == "success" else "#c0392b"
            border = "#1e8449" if status == "success" else "#922b21"
        # Node size scales with pass rate (min 28, max 42)
        size = 28 + int(rate / 100 * 14) if rate > 0 else 28
        prompt_preview = (h.get("prompt", "")[:180] + "...") if len(h.get("prompt", "")) > 180 else h.get("prompt", "")
        title = (
            f"<b>Iteration {i}</b><br>"
            f"Pass rate: <b>{rate:.1f}%</b><br><br>"
            f"<i>Prompt:</i><br>{prompt_preview}"
        )
        nodes.append({
            "id": i,
            "label": f"Iter {i}\n{rate:.0f}%",
            "title": title,
            "color": {"background": color, "border": border},
            "size": size,
            "font": {"size": 16, "face": "arial"},
        })
        if i > 0:
            curr_h = history[i]
            change = curr_h.get("fix_reason") or curr_h.get("prompt_change_reason", "Rewrote prompt")[:200]
            ft = curr_h.get("fix_type") or "prompt"
            edge_label = ""
            edges.append({
                "from": i - 1,
                "to": i,
                "label": edge_label,
                "title": change,
                "width": 2,
                "color": "#7f8c8d",
            })
    return {"nodes": nodes, "edges": edges}


def write_pyvis_html(history: list[dict], output_path: str = "optimization_graph.html") -> str:
    """Generate pyvis HTML from optimization history. Does not require Neo4j."""
    try:
        from pyvis.network import Network
    except ImportError:
        return ""
    data = build_optimization_graph(history)
    net = Network(
        directed=True,
        height="720px",
        width="100%",
        bgcolor="#f8f9fa",
        font_color="#2c3e50",
    )
    for n in data["nodes"]:
        kwargs = {
            "label": n["label"],
            "title": n["title"],
            "size": n.get("size", 30),
            "shape": "box",
            "margin": 12,
            "borderWidth": 2,
            "shadow": True,
        }
        if isinstance(n.get("color"), dict):
            kwargs["color"] = n["color"]
        else:
            kwargs["color"] = n.get("color", "#3498db")
        if n.get("font"):
            kwargs["font"] = n["font"]
        net.add_node(n["id"], **kwargs)
    for e in data["edges"]:
        edge_color = e.get("color", "#7f8c8d")
        if isinstance(edge_color, dict):
            edge_color = edge_color.get("color", "#7f8c8d")
        net.add_edge(
            e["from"],
            e["to"],
            title=e.get("title", ""),
            label=e.get("label", ""),
            width=e.get("width", 2),
            color=edge_color,
        )
    net.set_options("""
    var options = {
      "nodes": {
        "font": {"size": 18, "face": "arial", "color": "#2c3e50"},
        "shape": "box",
        "borderWidth": 2,
        "shadow": true,
        "margin": 14
      },
      "edges": {
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.8}},
        "smooth": {"type": "cubicBezier", "roundness": 0.4},
        "font": {"size": 12, "align": "middle"}
      },
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "LR",
          "nodeSpacing": 180,
          "levelSeparation": 220,
          "sortMethod": "directed",
          "blockShifting": true,
          "edgeMinimization": true,
          "parentCentralization": true
        }
      },
      "physics": {"enabled": false},
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "navigationButtons": true,
        "keyboard": true
      }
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
