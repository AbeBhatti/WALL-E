"""
LLM-based review of Rover steps: review each step, then synthesize root cause or "all fine".
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Optional: load .env so OPENAI_API_KEY is set when running from CLI
try:
    from dotenv import load_dotenv
    load_dotenv(
        dotenv_path=Path(__file__).resolve().parents[2] / ".env",
        override=True,
    )
except ImportError:
    pass


def _truncate_for_llm(obj: Any, max_chars: int = 400) -> str:
    """Serialize and truncate for LLM context."""
    if obj is None:
        return "null"
    if isinstance(obj, (str, int, float, bool)):
        s = str(obj)
        return s[:max_chars] + ("..." if len(s) > max_chars else "")
    try:
        s = json.dumps(obj, default=str)
        return s[:max_chars] + ("..." if len(s) > max_chars else "")
    except Exception:
        return str(obj)[:max_chars] + "..."


def get_llm():
    """Return a ChatOpenAI instance; raises if OPENAI_API_KEY is missing."""
    from langchain_openai import ChatOpenAI
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Set it in .env or the environment to use LLM review.")
    if api_key.lower().startswith("your-api-key"):
        raise ValueError(
            "OPENAI_API_KEY is set to a placeholder value. Replace it with a real key in .env or environment."
        )
    model = os.getenv("FR_DEBUG_LLM_MODEL", "gpt-5-mini")
    return ChatOpenAI(model=model, temperature=0.1)


def _step_context(step: Any, node_data: dict[str, Any]) -> str:
    """Build a short text context for one step for the LLM."""
    parts = [
        f"Step {step.step_index}",
        f"Operation: {step.short_name}",
        f"Status: {step.status}",
        f"MAST tag: {step.tag}",
        f"Latency: {step.latency_ms/1000:.2f}s",
        f"Hypothesis (pre-generated): {step.hypothesis}",
    ]
    if step.exception:
        parts.append(f"Exception: {_truncate_for_llm(step.exception, 300)}")
    usage = (node_data.get("summary") or {}).get("usage") or {}
    if isinstance(usage, dict):
        total = 0
        for v in usage.values():
            if isinstance(v, dict):
                total += v.get("total_tokens", 0)
        if total:
            parts.append(f"Tokens: {total}")
    inputs = node_data.get("inputs")
    if inputs is not None and inputs != {}:
        parts.append(f"Inputs (truncated): {_truncate_for_llm(inputs)}")
    output = node_data.get("output")
    if output is not None:
        parts.append(f"Output (truncated): {_truncate_for_llm(output)}")
    return "\n".join(parts)


STEP_REVIEW_PROMPT = """You are reviewing a single step in an agent execution trace (e.g. LangGraph/Weave). The user will see your response.

First, in one sentence, state exactly what you are reviewing (e.g. "Step 3: agent node, status ok, 2.9s latency, 504 tokens, no exception").
Then, in one short paragraph, say whether this step shows any sign of a problem (error, timeout, suspicious output, bad routing). If everything looks normal, say so briefly.

Be concise. Reply in 2-4 sentences total."""


def review_step(llm, step: Any, node_data: dict[str, Any]) -> str:
    """Have the LLM review one step. Returns the model's text response."""
    context = _step_context(step, node_data)
    from langchain_core.messages import HumanMessage
    msg = HumanMessage(
        content=f"{STEP_REVIEW_PROMPT}\n\n---\nStep data:\n{context}"
    )
    response = llm.invoke([msg])
    return getattr(response, "content", str(response)).strip()


VERDICT_PROMPT = """You reviewed each step of an agent execution trace. Below are the step reviews.

If any step is clearly the root cause of a failure (error, wrong decision, bad tool output, etc.), say which step and why in one short paragraph.
If everything appears to be working correctly and there is no root cause to identify, reply with exactly: "Everything is working fine."

Step reviews:
{reviews}
---

Your verdict:"""


def get_root_cause_verdict(llm, step_reviews: list[tuple[int, str, str]]) -> str:
    """Synthesize a final verdict: root cause (step N + reason) or 'Everything is working fine.'"""
    from langchain_core.messages import HumanMessage
    lines = []
    for step_index, short_name, review_text in step_reviews:
        lines.append(f"Step {step_index} ({short_name}):\n{review_text}")
    reviews_block = "\n\n".join(lines)
    msg = HumanMessage(content=VERDICT_PROMPT.format(reviews=reviews_block))
    response = llm.invoke([msg])
    return getattr(response, "content", str(response)).strip()
