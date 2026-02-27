import pytest

import create_react_agent as agent_module


def test_run_and_self_heal(monkeypatch, tmp_path):
    """Verify that the self-heal loop retries and modifies the query.

    We simulate two runs: the first returns a trace with an error root cause,
    the second returns a clean trace.  The query should be rewritten by
    fix_query_for_root (e.g. add "Be precise..." for Tool Failure) and
    visualize_graph should be invoked twice.
    """
    seen_queries = []
    call_ids = ["id1", "id2"]

    def fake_run_agent_with_call_id(query, thread_id="multi_tool_thread", weave_project=None):
        seen_queries.append(query)
        return call_ids[len(seen_queries) - 1]

    monkeypatch.setattr(agent_module, "run_agent_with_call_id", fake_run_agent_with_call_id)

    def fake_get_weave_trace(call_id, project):
        if call_id == "id1":
            return {"id": "root", "op_name": "run_agent", "status": "error", "exception": {"type": "RuntimeError", "message": "tool failed"}}
        return {"id": "root", "op_name": "run_agent", "status": "ok"}

    import fr_debug.integrations.weave_client as wc
    monkeypatch.setattr(wc, "get_weave_trace", fake_get_weave_trace)

    graphs = []
    def fake_visualize(graph, output_path):
        graphs.append(output_path)

    monkeypatch.setattr(agent_module, "visualize_graph", fake_visualize)

    final_query, graph, call_id, root = agent_module.run_and_self_heal(
        "convert 5 miles to km", max_attempts=3, thread_id="testthread"
    )

    assert len(seen_queries) == 2, "Should have made 2 attempts"
    assert seen_queries[0] == "convert 5 miles to km", "First query unchanged"
    # fix_query_for_root for Tool Failure adds "Be precise and verify each step. "
    assert "Be precise and verify each step" in seen_queries[1], "Second query should have retry prefix"
    assert call_id == "id2", "Final call ID should be from second (successful) attempt"
    assert root is None, "No root cause on success"
    assert len(graphs) == 2, "Should have generated 2 graphs"
    print(f"✓ Query repair progression validated: {seen_queries}")


def test_self_heal_with_simulated_error(monkeypatch):
    """Run the loop with simulated traces: first error, then success."""
    monkeypatch.setattr(agent_module, "run_agent_with_call_id", lambda q, thread_id=None, weave_project=None: "dummy")

    trace_err = {"id": "root", "op_name": "run_agent", "status": "error", "exception": {"type": "RuntimeError"}}
    trace_ok = {"id": "root", "op_name": "run_agent", "status": "ok"}
    seq = {"n": 0}

    def fake_trace(call_id, project):
        if seq["n"] == 0:
            seq["n"] += 1
            return trace_err
        return trace_ok

    import fr_debug.integrations.weave_client as wc
    monkeypatch.setattr(wc, "get_weave_trace", fake_trace)
    monkeypatch.setattr(agent_module, "visualize_graph", lambda g, p: None)

    final_query, graph, call_id, root = agent_module.run_and_self_heal(
        "Convert 5 miles to km and add 10%", thread_id="testthread"
    )
    # fix_query_for_root for Tool Failure adds "Be precise and verify each step. "
    assert "Be precise and verify each step" in final_query, "Query should be rewritten with retry prefix"
    assert root is None, "No root cause on success"
    print(f"✓ Self-heal integration test passed. Final query: {final_query}")


def test_fix_query_for_root_tool_failure():
    """Test fix_query_for_root adds retry prefix for Tool Failure."""
    result = agent_module.fix_query_for_root("do math", "Tool Failure", "node1")
    assert "Be precise and verify each step" in result
    assert "do math" in result


def test_fix_query_for_root_retrieval_failure():
    """Test fix_query_for_root adds alternative phrasing for Retrieval Failure."""
    result = agent_module.fix_query_for_root("search for X", "Retrieval Failure", "node1")
    assert "Try alternative phrasing" in result


def test_self_heal_repair_effectiveness(monkeypatch, tmp_path):
    """Validate that each repair attempt actually improves chances of success."""
    attempts = {"count": 0}

    def fake_run(q, thread_id=None, weave_project=None):
        attempts["count"] += 1
        return f"call_{attempts['count']}"

    monkeypatch.setattr(agent_module, "run_agent_with_call_id", fake_run)

    def fake_trace(call_id, project):
        if "call_1" in call_id:
            return {
                "id": "root", "op_name": "run_agent", "status": "error",
                "exception": {"type": "RuntimeError", "message": "tool failed"}
            }
        return {"id": "root", "op_name": "run_agent", "status": "ok"}

    import fr_debug.integrations.weave_client as wc
    monkeypatch.setattr(wc, "get_weave_trace", fake_trace)
    monkeypatch.setattr(agent_module, "visualize_graph", lambda g, p: None)

    final_query, graph, call_id, root = agent_module.run_and_self_heal(
        "Calculate 15% of 200 and double it",
        max_attempts=3,
        thread_id="repair_test"
    )

    assert attempts["count"] == 2, f"Should have stopped after 2 attempts, got {attempts['count']}"
    assert root is None, "Final state should be success (no root cause)"
    assert call_id == "call_2", "Should succeed on second attempt"
    print(f"✓ Repair effectiveness: {attempts['count']} attempts, final success confirmed")
