from __future__ import annotations

from datetime import datetime
from typing import Any

import networkx as nx


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def _latency_ms(started_at: Any, ended_at: Any) -> float:
    s = _parse_dt(started_at)
    e = _parse_dt(ended_at)
    if s is None or e is None:
        return 0.0
    return (e - s).total_seconds() * 1000.0


def _safe_id(raw_id: Any, fallback: str, used: set[str]) -> str:
    call_id = str(raw_id).strip() if raw_id is not None else fallback
    if not call_id:
        call_id = fallback
    if call_id not in used:
        used.add(call_id)
        return call_id

    i = 2
    while True:
        candidate = f"{call_id}#{i}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        i += 1


def _children_of(node: dict[str, Any]) -> list[dict[str, Any]]:
    children = node.get("children")
    if isinstance(children, list):
        return [child for child in children if isinstance(child, dict)]
    return []


def _add_nodes(
    graph: nx.DiGraph,
    node: dict[str, Any],
    parent_id: str | None,
    path: str,
    used_ids: set[str],
) -> None:
    call_id = _safe_id(node.get("id"), fallback=path, used=used_ids)
    latency = _latency_ms(node.get("started_at"), node.get("ended_at"))
    explicit_status = str(node.get("status", "")).lower()
    has_error = node.get("exception") is not None or explicit_status == "error"
    status = "error" if has_error else "ok"
    op_name = node.get("op_name")
    if not isinstance(op_name, str) or not op_name.strip():
        op_name = "unknown_op"

    graph.add_node(
        call_id,
        op_name=op_name,
        inputs=node.get("inputs", {}),
        output=node.get("output"),
        latency_ms=latency,
        status=status,
        exception=node.get("exception"),
        summary=node.get("summary", {}),
        ui_url=node.get("ui_url"),
    )

    if parent_id is not None:
        graph.add_edge(parent_id, call_id)

    for idx, child in enumerate(_children_of(node), start=1):
        _add_nodes(
            graph,
            child,
            parent_id=call_id,
            path=f"{path}.{idx}",
            used_ids=used_ids,
        )


def _normalize_root(trace: Any) -> dict[str, Any]:
    if isinstance(trace, dict):
        if "id" in trace or "children" in trace:
            return trace
        if isinstance(trace.get("call"), dict):
            return trace["call"]
        if isinstance(trace.get("root"), dict):
            return trace["root"]
    raise ValueError("Unsupported trace format: expected a call-tree dict with an 'id' or 'children'.")


def build_graph(trace: dict[str, Any]) -> nx.DiGraph:
    """Convert a Weave call tree dict into a networkx DiGraph."""
    graph = nx.DiGraph()
    root = _normalize_root(trace)
    _add_nodes(graph, root, parent_id=None, path="root", used_ids=set())
    return graph
