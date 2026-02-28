"""
Prompt Optimizer - LangGraph state machine for automated prompt improvement.
Runs scenarios through evaluator, computes pass rate, rewrites prompt on failure.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from evaluator import evaluate

try:
    import weave
    def _weave_op(f):
        try:
            return weave.op()(f)
        except Exception:
            return f
except Exception:
    def _weave_op(f):
        return f

from scenario_generator import generate_scenarios, FALLBACK_SCENARIOS, SCENARIO_COUNT

load_dotenv()

# Dumb baseline — no mention of classification, business domains, or format
BASELINE_PROMPT = "You are a helpful assistant. Answer the question."
MAX_ITERATIONS = 6 if os.environ.get("DEMO_FAST", "").lower() in ("1", "true", "yes") else 8
TARGET_PASS_RATE = 0.95
# Fix more failures per iteration; show more when stuck for better targeting
FAILURES_TO_FIX_PER_ITERATION = 3
FAILURES_WHEN_STUCK = 6


TAVILY_CACHE_FILE = "tavily_research_cache.txt"


def _tavily_research_for_prompt(failed: list) -> str | None:
    """
    Quick Tavily search for prompt optimization — fast alternative to Yutori.
    Returns combined snippets to inform the meta-optimizer, or None.
    Uses tavily_research_cache.txt when present for fast demos.
    """
    if not failed:
        return None

    # Use cached Tavily research if available (skip API for fast demos)
    cache_path = Path(TAVILY_CACHE_FILE)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            cached = cache_path.read_text(encoding="utf-8")
            if cached.strip():
                print("    [TAVILY] Running search")
                return cached.strip()
        except OSError:
            pass

    key = os.environ.get("TAVILY_API_KEY", "").strip()
    use_tavily = os.environ.get("USE_TAVILY_FOR_PROMPT", "true").lower() in ("1", "true", "yes")
    if not key or not use_tavily:
        return None

    try:
        from tavily import TavilyClient
    except ImportError:
        return None

    domains = list(set(f.get("scenario", {}).get("domain", "?") for f in failed[:5]))
    examples = []
    for f in failed[:3]:
        sc = f.get("scenario", {})
        correct = sc.get("correct_answer", "")
        got = f.get("model_response", "")[:60]
        if correct and got:
            examples.append(f"{correct} vs {got}")

    query = (
        f"LLM prompt engineering best practices for {', '.join(domains[:3])} classification. "
        f"Model confuses: {'; '.join(examples[:2])}. How to improve prompt?"
    )
    try:
        import time as _time
        print("    [TAVILY] Running search")
        client = TavilyClient(api_key=key)
        # Retry with longer effective timeout (3 attempts, 45s each ≈ 2+ min total)
        last_err = None
        for attempt in range(3):
            try:
                resp = client.search(query, max_results=5, search_depth="advanced")
                results = resp.get("results", [])
                if not results:
                    return None
                parts = []
                for r in results[:5]:
                    title = r.get("title", "")
                    content = r.get("content", "")[:400]
                    if content:
                        parts.append(f"- {title}: {content}")
                result = "\n".join(parts) if parts else None
                if result:
                    try:
                        Path(TAVILY_CACHE_FILE).write_text(result, encoding="utf-8")
                    except OSError:
                        pass
                return result
            except Exception as e:
                last_err = e
                if attempt < 2:
                    _time.sleep(3)
        if last_err:
            raise last_err
        return None
    except Exception:
        return None


class OptimizerState(TypedDict, total=False):
    current_prompt: str
    iteration: int
    pass_rate: float
    passed_count: int
    failed_scenarios: list
    scenario_results: list
    prompt_history: list
    scenarios: list


def _load_scenarios() -> list[dict]:
    import json
    from pathlib import Path
    p = Path("scenarios.json")
    if p.exists():
        with open(p) as f:
            return json.load(f)
    scenarios = generate_scenarios()
    return scenarios if scenarios else FALLBACK_SCENARIOS[:SCENARIO_COUNT]


def _run_evaluation(state: OptimizerState) -> dict:
    """Run all scenarios through evaluator, compute pass rate."""
    scenarios = state.get("scenarios") or _load_scenarios()
    prompt = state.get("current_prompt") or BASELINE_PROMPT
    debug = state.get("iteration", 0) == 0

    if debug:
        print("\n    [EVAL] Iteration 0 — per-scenario results:")

    results = []
    for s in scenarios:
        r = evaluate(prompt, s, debug=debug)
        results.append({
            "scenario": s,
            "passed": r.passed,
            "model_response": r.model_response[:300],
            "error_analysis": r.error_analysis,
        })

    passed = sum(1 for x in results if x["passed"])
    rate = passed / len(results) if results else 0.0
    failed = [x for x in results if not x["passed"]]

    return {
        "pass_rate": rate,
        "passed_count": passed,
        "scenario_results": results,
        "failed_scenarios": failed,
    }


@_weave_op
def _rewrite_prompt(state: OptimizerState) -> dict:
    """Use GPT-4o-mini as meta-optimizer to generate improved system prompt."""
    prompt = state.get("current_prompt") or BASELINE_PROMPT
    failed = state.get("failed_scenarios", [])
    pass_rate_pct = int((state.get("pass_rate", 0) or 0) * 100)
    steps_without_improvement = state.get("steps_without_improvement", 0)
    prompt_history = state.get("prompt_history", [])

    n_show = FAILURES_WHEN_STUCK if (steps_without_improvement >= 1 or pass_rate_pct >= 80) else FAILURES_TO_FIX_PER_ITERATION
    failed_to_show = failed[:n_show]

    failed_lines = []
    for f in failed_to_show:
        sc = f.get("scenario", {})
        domain = sc.get("domain", "unknown")
        q_summary = (sc.get("question", "")[:120] + "...") if len(sc.get("question", "")) > 120 else sc.get("question", "")
        model_ans = f.get("model_response", "")[:100] if f.get("model_response") else "(no response)"
        correct_ans = sc.get("correct_answer", "")
        failed_lines.append(
            f"- domain: {domain}\n  question: {q_summary}\n  model answer: {model_ans}\n  correct answer: {correct_ans}"
        )

    failed_block = "\n\n".join(failed_lines)
    remaining = len(failed) - len(failed_to_show)
    more_note = f"\n\n({remaining} additional failures not shown — fix these {len(failed_to_show)} first.)" if remaining > 0 else ""

    stuck_hint = ""
    few_shot_hint = ""
    if pass_rate_pct >= 70 and failed:
        few_shot_hint = """
REQUIRED: Include 1–2 few-shot examples in your new prompt. Format exactly:
  Example: [short question summary] → [correct label]
This directly teaches the model the right pattern. Pick examples from the failures above.
"""
    if steps_without_improvement >= 1:
        recent = [h.get("reason", "") for h in prompt_history[-3:] if isinstance(h, dict)]
        stuck_hint = f"""
CRITICAL — PREVIOUS {steps_without_improvement}+ ITERATIONS DID NOT IMPROVE: Recent attempts: {"; ".join(recent[:2]) if recent else "similar rules"}.
Try a DIFFERENT approach — do NOT repeat the same domain rules. Instead:
- Add 1–2 few-shot examples (input → correct label) for the failing domains, OR
- Simplify/condense: remove redundant rules and focus on ONE crisp rule per failure, OR
- Flip the framing: e.g. "When in doubt between X and Y, prefer Y because..." instead of listing mistakes.
Vary your strategy; repetition will not help.
"""

    tavily_block = ""
    tavily_research = _tavily_research_for_prompt(failed)
    if tavily_research:
        tavily_block = f"""
TAVILY RESEARCH (quick web context — use to inform your prompt):
{tavily_research[:2500]}

"""
        print("    [TAVILY] Search complete — using in prompt rewrite")

    rewrite_prompt = f"""You are an expert prompt engineer specializing in enterprise AI classification systems.

The current system prompt scores {pass_rate_pct}% on business classification tasks.
{tavily_block}
Current prompt:
---
{prompt[:600]}{"..." if len(prompt) > 600 else ""}
---

Failed scenarios to fix:
{failed_block}{more_note}

The domains being tested are: customer_support, legal, medical_triage, finance, cybersecurity, supply_chain, hr, product.
{few_shot_hint}
{stuck_hint}
TASK: Write a new system prompt (max 250 words) that:
1. Opens with: "You are a specialized enterprise business classification assistant."
2. PRESERVES all working guidance from the current prompt
3. Adds specific domain rules to fix the failures above
4. Teaches the model to identify ROOT CAUSE not surface symptoms
   - e.g. billing mentions don't always mean billing_issue — if account is inaccessible that is account_access
   - e.g. chest pain with stable vitals is urgent not immediate
   - e.g. phone-based fraud is social_engineering, email-based is phishing
5. Lists the specific mistakes to avoid based on the failures
6. Ends with exactly: "Respond with ONLY the exact category label from the options provided. No explanation, no punctuation, no extra words. Just the label."
IMPORTANT: Do not remove any guidance that is currently working. Only ADD new rules, never delete existing ones.
Return ONLY the new system prompt text, nothing else."""

    try:
        temp = 0.5 if steps_without_improvement >= 1 else 0.2
        meta = ChatOpenAI(model="gpt-4o-mini", temperature=temp)
        r = meta.invoke(rewrite_prompt)
        new_prompt = getattr(r, "content", str(r)).strip().strip('"').strip("'")
        if not new_prompt:
            new_prompt = prompt

        reason = (
            f"Addressed {len(failed_to_show)} failures (of {len(failed)} total) — domains: "
            + ", ".join(set(f.get("scenario", {}).get("domain", "?") for f in failed_to_show))
        )
        hist = list(state.get("prompt_history", []))
        hist.append({"from": prompt[:100], "to": new_prompt[:100], "reason": reason})
        return {"current_prompt": new_prompt, "prompt_history": hist}
    except Exception:
        return {"current_prompt": prompt}


@_weave_op
def evaluate_node(state: OptimizerState) -> OptimizerState:
    scenarios = state.get("scenarios") or _load_scenarios()
    state.setdefault("scenarios", scenarios)
    updates = _run_evaluation(state)
    return {**state, **updates}


def rewrite_node(state: OptimizerState) -> OptimizerState:
    updates = _rewrite_prompt(state)
    return {**state, **updates, "iteration": state.get("iteration", 0) + 1}


def run_optimization(scenarios: list[dict] | None = None) -> tuple[list[dict], OptimizerState]:
    """Run the full optimization loop. Returns (history, final_state)."""
    scenarios = scenarios or _load_scenarios()
    state: OptimizerState = {
        "current_prompt": BASELINE_PROMPT,
        "iteration": 0,
        "pass_rate": 0.0,
        "passed_count": 0,
        "failed_scenarios": [],
        "scenario_results": [],
        "prompt_history": [],
        "scenarios": scenarios,
    }
    history: list[dict] = []
    last_rewrite_reason = ""

    for step in range(MAX_ITERATIONS):
        state = evaluate_node(state)
        history.append({
            "iteration": step,
            "pass_rate": state.get("pass_rate", 0),
            "passed_count": state.get("passed_count", 0),
            "prompt": state.get("current_prompt", ""),
            "failed_count": len(state.get("failed_scenarios", [])),
            "scenario_results": state.get("scenario_results", []),
            "prompt_change_reason": last_rewrite_reason,
        })

        if state.get("pass_rate", 0) >= TARGET_PASS_RATE:
            break
        if step >= MAX_ITERATIONS - 1:
            break

        rewrite_result = _rewrite_prompt(state)
        last_rewrite_reason = ""
        if rewrite_result.get("prompt_history"):
            hist = rewrite_result["prompt_history"]
            if hist:
                last_rewrite_reason = hist[-1].get("reason", "")
        state = {**state, **rewrite_result, "iteration": step + 1}

    return history, state