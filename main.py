"""
Automated Prompt Optimizer for Small Models.
Single entry point: python main.py
Runs scenario generation, optimization loop, and visualization.
Use --orchestrator to enable reasoning vs structural error classification and code fixes.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

# Weave init - use create_react_agent's infrastructure
def _init_weave():
    try:
        import weave
        project = os.environ.get("WEAVE_PROJECT", "prompt-optimizer")
        weave.init(project, global_attributes={"app": "prompt-optimizer"})
        return True
    except Exception:
        return False


def _weave_op(func):
    try:
        import weave
        return weave.op()(func)
    except Exception:
        return func


@_weave_op
def _run_optimization_iteration(scenarios):
    """Weave-traced optimization run."""
    from optimizer import run_optimization
    return run_optimization(scenarios)


@_weave_op
def _run_orchestrated_iteration(scenarios):
    """Weave-traced orchestrator run (reasoning vs structural classification)."""
    from orchestrator import run_orchestrated_optimization
    return run_orchestrated_optimization(scenarios)


def main(orchestrator: bool = False):
    print("=" * 60)
    print("Automated Prompt Optimizer for Small Models")
    print("=" * 60)
    print()

    weave_ok = _init_weave()
    if weave_ok:
        project = os.environ.get("WEAVE_PROJECT", "prompt-optimizer")
        print(f"✓ W&B Weave — observability enabled (project: {project})")
    else:
        print("○ W&B Weave — disabled")
    if orchestrator:
        yutori = "✓" if os.environ.get("USE_YUTORI_RESEARCH", "").lower() in ("1", "true", "yes") else "○"
        tavily = "✓" if (os.environ.get("TAVILY_API_KEY") or "").strip() and os.environ.get("USE_TAVILY_FOR_PROMPT", "true").lower() in ("1", "true", "yes") else "○"
        senso = "✓" if (os.environ.get("SENSO_API_KEY") or os.environ.get("SENSO_KEY") or "").strip() else "○"
        eval_model = os.environ.get("EVAL_MODEL", "reka-flash-3").strip() or "reka-flash-3"
        print(f"  Yutori {yutori}  Tavily {tavily}  Senso {senso}  |  Eval model: {eval_model}")
    print()

    # 1. Generate scenarios
    print("[1/4] Generating scenarios")
    from scenario_generator import generate_scenarios
    scenarios = generate_scenarios()
    print(f"     {len(scenarios)} scenarios → scenarios.json")
    print()

    # 2. Run optimization loop
    if os.environ.get("DEMO_FAST") == "1":
        print("     (--fast: 20 scenarios, 6 iterations)")
    if orchestrator:
        print("[2/4] Running orchestrator (Yutori + Tavily + Senso + GPT)")
    else:
        print("[2/4] Running optimization loop")
    print()
    baseline_prompt = "You are a helpful assistant. Answer the question."
    if orchestrator:
        history, final_state = _run_orchestrated_iteration(scenarios)
    else:
        history, final_state = _run_optimization_iteration(scenarios)

    # 3. Print iteration summary
    print()
    print("[3/4] Optimization complete")
    print("-" * 50)
    baseline_rate = history[0]["pass_rate"] * 100 if history else 0
    final_rate = history[-1]["pass_rate"] * 100 if history else 0
    for h in history:
        status = "✓ PASS" if h["pass_rate"] >= 0.9 else "✗"
        total = h.get("passed_count", 0) + h.get("failed_count", 0) or len(scenarios)
        print(f"  Iteration {h['iteration']}: {h['pass_rate']*100:.0f}% ({h['passed_count']}/{total}) {status}")
        print(f"    Prompt:\n{h['prompt']}\n")
        fix_reason = h.get("fix_reason") or h.get("prompt_change_reason")
        if fix_reason:
            fix_type = h.get("fix_type", "prompt")
            print(f"    → {fix_type} fix: {fix_reason[:60]}...")
        print()
    print("-" * 50)
    print(f"  Baseline pass rate: {baseline_rate:.0f}%")
    print(f"  Final pass rate:    {final_rate:.0f}%")
    print(f"  Improvement:        +{final_rate - baseline_rate:.0f}%")
    print()
    print("Final optimized prompt:")
    print("-" * 50)
    final_prompt = final_state.get("current_prompt", baseline_prompt)
    print(final_prompt)
    print("-" * 50)
    print()

    # 4. Neo4j + Pyvis visualization
    print("[4/4] Generating optimization graph")
    from graph_visualizer import write_pyvis_html, update_neo4j_from_history
    html_path = write_pyvis_html(history, "optimization_graph.html")
    update_neo4j_from_history(history)
    print(f"     Graph saved: {html_path}")
    print()

    # Open in browser (non-blocking, suppress errors)
    if html_path and Path(html_path).exists():
        abs_path = str(Path(html_path).resolve())
        try:
            if platform.system() == "Darwin":
                subprocess.Popen(["open", abs_path], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            elif platform.system() == "Linux":
                subprocess.Popen(["xdg-open", abs_path], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            elif platform.system() == "Windows":
                subprocess.Popen(["start", abs_path], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            print("     Opened optimization_graph.html in browser")
        except Exception:
            pass
        print(f"     View at: {abs_path}")

    if weave_ok:
        try:
            import weave
            weave.finish()
        except Exception:
            pass

    print()
    print("Done.")


STRICT_ANSWER_MATCHER = '''"""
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
'''


def _reset_answer_matcher():
    """Restore strict answer_matcher for a fresh demo run."""
    path = Path(__file__).parent / "answer_matcher.py"
    path.write_text(STRICT_ANSWER_MATCHER)
    print("     Reset answer_matcher.py")


def _parse_args():
    p = argparse.ArgumentParser(description="Automated Prompt Optimizer")
    p.add_argument("--orchestrator", action="store_true", help="Classify failures as reasoning vs structural, fix prompt or code accordingly")
    p.add_argument("--reset", action="store_true", help="Restore strict answer_matcher before running (for repeatable demo)")
    p.add_argument("--fast", action="store_true", help="Fast demo: 10 scenarios, 5 iterations, skip Senso when cache used")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.fast:
        os.environ["DEMO_FAST"] = "1"
    if args.reset:
        _reset_answer_matcher()
        print()
    main(orchestrator=args.orchestrator)
