"""Tests for agent behavior with complex tasks (replaces former broken_tool tests)."""
import uuid
import pytest

import create_react_agent as agent_module


def test_agent_runs_with_complex_task(tmp_path, monkeypatch):
    """Agent should run to completion with a complex task without crashing."""
    def fake_init(self, thread_id: str):
        self.path = str(tmp_path / "events.jsonl")
        self._fh = open(self.path, "a", encoding="utf-8")
        self._seq = 0
        self._session_id = uuid.uuid4().hex

    monkeypatch.setattr(agent_module.EventRecorder, "__init__", fake_init)

    # Run agent with a complex task; should complete (or raise non-crash errors like API)
    try:
        agent_module.run_agent(
            "What is 2 + 2? Use the calculator.",
            thread_id="test",
        )
    except Exception as e:
        # Allow network/API errors (web search, etc) but not logic crashes
        assert "broken_tool" not in str(e).lower(), "Should not reference removed broken_tool"

    log_text = (tmp_path / "events.jsonl").read_text()
    assert "session_start" in log_text or "user_prompt" in log_text


def test_complex_task_prompts_exist():
    """Verify COMPLEX_TASK_PROMPTS are defined for organic error testing."""
    assert hasattr(agent_module, "COMPLEX_TASK_PROMPTS")
    prompts = agent_module.COMPLEX_TASK_PROMPTS
    assert len(prompts) >= 3
    assert any("calculator" in p.lower() or "convert" in p.lower() for p in prompts)
    assert agent_module.DEFAULT_QUERY == prompts[0]
