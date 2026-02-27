from __future__ import annotations

import networkx as nx

from fr_debug.analysis.graph_builder import build_graph


def diff_calls(pass_trace: dict, fail_trace: dict) -> dict:
    """Compare passing and failing call trees to find the first diverging node."""
    pass_graph = build_graph(pass_trace)
    fail_graph = build_graph(fail_trace)

    if pass_graph.number_of_nodes() == 0 and fail_graph.number_of_nodes() == 0:
        return {
            "first_diverging_node": None,
            "op_name": None,
            "pass_status": None,
            "fail_status": None,
        }
    if fail_graph.number_of_nodes() == 0:
        return {
            "first_diverging_node": None,
            "op_name": None,
            "pass_status": "non_empty",
            "fail_status": "empty",
        }
    if pass_graph.number_of_nodes() == 0:
        first_fail_node = next(iter(fail_graph.nodes))
        return {
            "first_diverging_node": first_fail_node,
            "op_name": fail_graph.nodes[first_fail_node].get("op_name", ""),
            "pass_status": "empty",
            "fail_status": fail_graph.nodes[first_fail_node].get("status", "ok"),
        }

    pass_nodes = list(nx.bfs_tree(pass_graph, list(pass_graph.nodes)[0]).nodes)
    fail_nodes = list(nx.bfs_tree(fail_graph, list(fail_graph.nodes)[0]).nodes)

    pass_data = {n: pass_graph.nodes[n] for n in pass_nodes}
    fail_data = {n: fail_graph.nodes[n] for n in fail_nodes}

    pass_ops = [(n, pass_data[n]) for n in pass_nodes]
    fail_ops = [(n, fail_data[n]) for n in fail_nodes]

    for i, (fail_id, fail_node) in enumerate(fail_ops):
        fail_op = fail_node.get("op_name", "")
        fail_status = fail_node.get("status", "ok")

        if i < len(pass_ops):
            pass_id, pass_node = pass_ops[i]
            pass_op = pass_node.get("op_name", "")
            pass_status = pass_node.get("status", "ok")

            if pass_op == fail_op and pass_status != fail_status:
                return {
                    "first_diverging_node": fail_id,
                    "op_name": fail_op,
                    "pass_status": pass_status,
                    "fail_status": fail_status,
                }
        else:
            # Node exists in fail but not pass
            return {
                "first_diverging_node": fail_id,
                "op_name": fail_op,
                "pass_status": None,
                "fail_status": fail_status,
            }

    return {
        "first_diverging_node": None,
        "op_name": None,
        "pass_status": None,
        "fail_status": None,
    }
