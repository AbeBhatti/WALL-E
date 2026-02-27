"""
Answer matcher module.
Starts strict — orchestrator will improve this logic over time.
Intentionally exact-match only so the orchestrator can demonstrate code self-improvement.
"""


def _normalize_for_match(s: str) -> str:
    """Minimal normalization — intentionally strict to start."""
    return s.strip()


def _is_answer_match(response: str, correct: str) -> bool:
    """
    Strict exact match only.
    Case sensitive. No underscore/space handling. No extraction from verbose responses.
    Orchestrator will rewrite this function to be smarter over iterations.
    """
    return response.strip() == correct.strip()
