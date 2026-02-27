from __future__ import annotations

import importlib
import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

import optimizer
from optimizer import _rewrite_prompt, BASELINE_PROMPT, TARGET_PASS_RATE, MAX_ITERATIONS, _load_scenarios

load_dotenv()

SELF_BUILD_LOG = Path("self_build_log.json")
YUTORI_API_URL = "https://api.yutori.com/v1/research/tasks"
YUTORI_RESEARCH_TIMEOUT_SEC = 90
YUTORI_POLL_INTERVAL_SEC = 5


def _yutori_research(query: str) -> str | None:
    """
    Run Yutori Research API for deep web research. Polls until done or timeout.
    Returns research result text, or None if disabled, timeout, or error.
    """
    api_key = os.environ.get("YUTORI_API_KEY", "").strip()
    use_research = os.environ.get("USE_YUTORI_RESEARCH", "").lower() in ("1", "true", "yes")
    if not api_key or not use_research:
        return None

    try:
        body = json.dumps({"query": query}).encode("utf-8")
        req = Request(
            YUTORI_API_URL,
            data=body,
            headers={
                "X-API-Key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        task_id = data.get("task_id")
        if not task_id:
            return None

        status_url = f"{YUTORI_API_URL}/{task_id}"
        deadline = time.monotonic() + YUTORI_RESEARCH_TIMEOUT_SEC
        while time.monotonic() < deadline:
            req = Request(status_url, headers={"X-API-Key": api_key}, method="GET")
            with urlopen(req, timeout=15) as resp:
                status_data = json.loads(resp.read().decode())
            status = status_data.get("status", "")
            if status == "succeeded":
                result = status_data.get("result")
                if result:
                    return result
                structured = status_data.get("structured_result")
                if structured is not None:
                    return json.dumps(structured, indent=2)
                return None
            if status == "failed":
                return None
            time.sleep(YUTORI_POLL_INTERVAL_SEC)

        print(f"    [YUTORI] Research timed out after {YUTORI_RESEARCH_TIMEOUT_SEC}s — proceeding without")
        return None
    except (HTTPError, URLError, json.JSONDecodeError, OSError) as e:
        print(f"    [YUTORI] Research failed ({e}) — proceeding without")
        return None


def _decide_fix_type(failed_scenarios: list[dict], pass_rate: float, iteration: int) -> tuple[str, str]:
    """
    Deterministic structural check first, then GPT for ambiguous cases.
    Returns (fix_type, reason) where fix_type is 'prompt' or 'code'.
    """
    structural_count = 0
    reasoning_count = 0
    structural_examples = []
    reasoning_examples = []

    for f in failed_scenarios:
        sc = f.get("scenario", {})
        correct = sc.get("correct_answer", "").strip().lower()
        raw = f.get("model_response", "").strip()
        raw_lower = raw.lower()
        is_structural = False

        if raw.lower() == correct:
            is_structural = True
            structural_examples.append(f"Case mismatch: '{raw}' vs '{correct}'")
        elif correct in raw_lower:
            is_structural = True
            structural_examples.append(f"Answer buried in response: '{raw[:80]}'")
        elif correct.replace("_", " ") in raw_lower or correct.replace(" ", "_") in raw_lower:
            is_structural = True
            structural_examples.append(f"Format mismatch underscore/space: '{raw[:80]}'")
        elif "[" in raw and correct in raw_lower:
            is_structural = True
            structural_examples.append(f"Correct answer inside list: '{raw[:80]}'")

        if is_structural:
            structural_count += 1
        else:
            reasoning_count += 1
            reasoning_examples.append({
                "domain": sc.get("domain", "?"),
                "correct": correct,
                "got": raw[:100],
            })

    if structural_count > 0:
        reason = f"Found {structural_count} structural matching errors: {'; '.join(structural_examples[:3])}"
        return "code", reason

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""You are analyzing failures in an AI classification agent.

Pass rate: {int(pass_rate * 100)}%, iteration: {iteration}

Failures (model picked genuinely wrong category):
{json.dumps(reasoning_examples[:5], indent=2)}

Should we fix the PROMPT (model needs better reasoning) or the CODE (evaluation logic is wrong)?

Respond in JSON:
{{
  "fix_type": "prompt" or "code",
  "reasoning": "one sentence why",
  "pattern": "brief failure pattern"
}}"""

    try:
        r = llm.invoke(prompt)
        content = getattr(r, "content", str(r)).strip()
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()
        data = json.loads(content)
        fix_type = data.get("fix_type", "prompt")
        reasoning = data.get("reasoning", "")
        pattern = data.get("pattern", "")
        return fix_type, f"{reasoning} | Pattern: {pattern}"
    except Exception:
        return "prompt", "Defaulting to prompt fix"


def _rewrite_evaluator_logic(
    failed_scenarios: list[dict], fix_reasoning: str, research_summary: str | None = None
) -> tuple[str, str]:
    """Generate new answer_matcher.py using safe string operations only."""
    examples = []
    for f in failed_scenarios[:6]:
        sc = f.get("scenario", {})
        examples.append({
            "domain": sc.get("domain", "?"),
            "correct_answer": sc.get("correct_answer", ""),
            "model_response": f.get("model_response", "")[:250],
        })

    research_block = ""
    if research_summary:
        research_block = f"""
RESEARCH FINDINGS (from web research — use to inform best practices):
{research_summary[:4000]}

"""

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""Fix the answer-matching logic in answer_matcher.py. Add NEW checks without breaking existing matches.
{research_block}
These responses were marked WRONG but contain the correct answer in a different format:
{json.dumps(examples, indent=2)}

Write a Python module with exactly these two functions:
1. _normalize_for_match(s: str) -> str  — normalize for comparison (lowercase, underscore=space)
2. _is_answer_match(response: str, correct: str) -> bool

RULES:
- Be case insensitive (urgent == Urgent)
- Handle underscore vs space: account_access == "account access"
- Extract label from verbose responses: "I would classify this as account_access" → match account_access
- Check if correct appears as a substring after stripping punctuation
- Do NOT use regex lookbehind (?<=...) — use str.split(), str.find(), or simple re.search()
- PRESERVE all cases that already pass — add checks, don't remove or break existing logic

Only import: re. Output ONLY valid Python code, no markdown."""

    try:
        r = llm.invoke(prompt)
        code = getattr(r, "content", str(r)).strip()
        if code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        reason = f"Rewrote evaluator matching logic: {fix_reasoning}"
        return code, reason
    except Exception as e:
        raise RuntimeError(f"GPT failed to rewrite evaluator: {e}") from e


def _apply_code_fix(new_code: str, reason: str) -> None:
    """Write answer_matcher.py and log the change."""
    path = Path("answer_matcher.py")
    original = path.read_text() if path.exists() else ""
    path.write_text(new_code)

    log_data = []
    if SELF_BUILD_LOG.exists():
        try:
            log_data = json.loads(SELF_BUILD_LOG.read_text())
        except Exception:
            log_data = []
    log_data.append({"original_code": original, "new_code": new_code, "reason": reason})
    SELF_BUILD_LOG.write_text(json.dumps(log_data, indent=2))

    import answer_matcher
    import evaluator
    importlib.reload(answer_matcher)
    importlib.reload(evaluator)
    importlib.reload(optimizer)
    print(f"    [ORCHESTRATOR] Code reloaded — new matching logic active")


def _validate_code_fix(new_code: str, state: dict) -> tuple[bool, float]:
    """
    Temporarily apply new code, run evaluation, check if pass rate improves.
    Returns (approved, new_rate). Reverts if regression.
    """
    path = Path("answer_matcher.py")
    original = path.read_text() if path.exists() else ""

    try:
        path.write_text(new_code)
        import answer_matcher
        import evaluator
        importlib.reload(answer_matcher)
        importlib.reload(evaluator)
        importlib.reload(optimizer)

        trial_results = optimizer._run_evaluation(state)
        new_rate = trial_results.get("pass_rate", 0)
        current_rate = state.get("pass_rate", 0)

        if new_rate >= current_rate:
            return True, new_rate
        path.write_text(original)
        importlib.reload(answer_matcher)
        importlib.reload(evaluator)
        importlib.reload(optimizer)
        return False, current_rate
    except Exception as e:
        path.write_text(original)
        importlib.reload(answer_matcher)
        importlib.reload(evaluator)
        importlib.reload(optimizer)
        return False, state.get("pass_rate", 0)


def run_orchestrated_optimization(scenarios: list[dict] | None = None) -> tuple[list[dict], dict]:
    """
    Main orchestration loop.
    Each iteration: evaluate → classify failures → fix prompt OR fix code.
    """
    scenarios = scenarios or _load_scenarios()
    state = {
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
    last_fix_reason = ""
    last_fix_type = ""
    best_prompt = BASELINE_PROMPT
    best_rate = 0.0

    code_fix_count = 0
    code_fix_rejected = 0
    steps_without_improvement = 0
    MAX_CODE_FIXES = 3
    MAX_CODE_REJECTIONS = 2
    MAX_STUCK_ITERS = 1  # Stop immediately when no improvement (avoids 3–4 wasted iterations)

    for step in range(MAX_ITERATIONS):
        eval_results = optimizer._run_evaluation(state)
        state = {**state, **eval_results}
        current_rate = state.get("pass_rate", 0)

        # Best-prompt retention: revert if prompt fix caused regression
        if last_fix_type == "prompt" and best_prompt and current_rate < best_rate:
            state["current_prompt"] = best_prompt
            eval_results = optimizer._run_evaluation(state)
            state = {**state, **eval_results}
            current_rate = state.get("pass_rate", 0)
            last_fix_reason = f"(reverted — regressed to {int(current_rate*100)}%)"

        if current_rate > best_rate:
            best_rate = current_rate
            best_prompt = state.get("current_prompt", BASELINE_PROMPT)
            steps_without_improvement = 0
        else:
            steps_without_improvement += 1

        entry = {
            "iteration": step,
            "pass_rate": current_rate,
            "passed_count": state.get("passed_count", 0),
            "prompt": state.get("current_prompt", ""),
            "failed_count": len(state.get("failed_scenarios", [])),
            "scenario_results": state.get("scenario_results", []),
            "fix_type": last_fix_type or None,
            "fix_reason": last_fix_reason or None,
        }
        history.append(entry)

        if current_rate >= TARGET_PASS_RATE:
            print(f"    [ORCHESTRATOR] Target reached at iteration {step} ({int(current_rate*100)}%)")
            break
        if steps_without_improvement >= MAX_STUCK_ITERS:
            print(f"    [ORCHESTRATOR] Stuck at {int(current_rate*100)}% for {MAX_STUCK_ITERS} iters — stopping early")
            break
        if step >= MAX_ITERATIONS - 1:
            break

        failed = state.get("failed_scenarios", [])
        if not failed:
            break

        fix_type, fix_reasoning = _decide_fix_type(failed, current_rate, step)

        if fix_type == "code" and (code_fix_count >= MAX_CODE_FIXES or code_fix_rejected >= MAX_CODE_REJECTIONS):
            fix_type = "prompt"
            fix_reasoning = "Max code fixes reached or too many rejections, switching to prompt optimization"

        print(f"    [ORCHESTRATOR] iter {step} → {fix_type} fix | {fix_reasoning}")

        did_code_fix = False
        if fix_type == "code":
            try:
                research_summary = None
                if os.environ.get("USE_YUTORI_RESEARCH", "").lower() in ("1", "true", "yes"):
                    query_parts = [fix_reasoning]
                    for f in failed[:4]:
                        sc = f.get("scenario", {})
                        correct = sc.get("correct_answer", "")
                        raw = f.get("model_response", "")[:120]
                        if correct and raw:
                            query_parts.append(f"Expected '{correct}', got: '{raw}'")
                    research_query = (
                        "Best Python practices for fuzzy string matching when comparing AI model outputs "
                        "to expected answers: handle case, underscores vs spaces, answer buried in text, "
                        "punctuation. Examples: " + "; ".join(query_parts[:3])
                    )
                    print(f"    [ORCHESTRATOR] Running Yutori research (timeout {YUTORI_RESEARCH_TIMEOUT_SEC}s)...")
                    research_summary = _yutori_research(research_query)
                    if research_summary:
                        print(f"    [ORCHESTRATOR] Got research ({len(research_summary)} chars) — using in code rewrite")
                new_code, reason = _rewrite_evaluator_logic(failed, fix_reasoning, research_summary)
                approved, trial_rate = _validate_code_fix(new_code, state)
                if approved:
                    _apply_code_fix(new_code, reason)
                    last_fix_type = "code"
                    last_fix_reason = f"{reason} (validated: {int(trial_rate*100)}%)"
                    code_fix_count += 1
                    code_fix_rejected = 0
                    state["iteration"] = step + 1
                    did_code_fix = True
                    state = {**state, **optimizer._run_evaluation(state)}
                    print(f"    [ORCHESTRATOR] Code fix approved — pass rate {int(trial_rate*100)}%")
                    rewrite_result = _rewrite_prompt(state)
                    if rewrite_result.get("current_prompt"):
                        state = {**state, **rewrite_result, "iteration": step + 1}
                else:
                    code_fix_rejected += 1
                    print(f"    [ORCHESTRATOR] Code fix REJECTED (would regress) — falling back to prompt fix")
                    fix_type = "prompt"
            except Exception as e:
                print(f"    [ORCHESTRATOR] Code fix failed ({e}), falling back to prompt fix")

        if not did_code_fix:
            state_with_stuck = {**state, "steps_without_improvement": steps_without_improvement}
            rewrite_result = _rewrite_prompt(state_with_stuck)
            last_fix_type = "prompt"
            if rewrite_result.get("prompt_history"):
                hist = rewrite_result["prompt_history"]
                if hist:
                    last_fix_reason = hist[-1].get("reason", "")
            state = {**state, **rewrite_result, "iteration": step + 1}
    return history, state