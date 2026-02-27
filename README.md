# fr-debug

CLI tool to run and debug LangGraph-based agents.

## Multi-Agent Architecture

The agent is a **multi-agent system** with three specialized agents:

- **Orchestrator Agent** – Breaks down the user query into subtasks, delegates to specialists, monitors results, and synthesizes the final answer.
- **Research Agent** – Handles web search and weather/data retrieval (`web_search`, `mock_weather`).
- **Reasoning Agent** – Handles math, unit conversions, date arithmetic, and logical deductions (`calculator`, `unit_converter`, `get_current_datetime`).

The orchestrator delegates subtasks via `delegate_to_research` and `delegate_to_reasoning`, enabling complex multi-step workflows where coordination errors can arise.

## Install

```bash
pip install -e .
```

## Usage

**Same commands as before** — they now run the multi-agent system and self-healing workflow:

```bash
# Run the multi-agent system (Orchestrator → Research/Reasoning agents)
fr-debug run "What tools did you call?"

# Run with self-healing: retries on failure, analyzes traces, modifies query
fr-debug selfheal "Convert 5 miles to km and add 10%" --max-attempts 3

# Inspect logs
fr-debug logs list
fr-debug logs show --last 20
```

### Testing the multi-agent self-correcting workflow

The same commands work: `fr-debug run` and `fr-debug selfheal` both use the multi-agent
system (Orchestrator + Research + Reasoning). Complex tasks can elicit coordination
errors: wrong delegation, mispassed data between agents, etc. The self-healing loop
detects failures via Weave traces and retries with modified queries.

Example complex tasks (see `COMPLEX_TASK_PROMPTS` in `create_react_agent.py`):

```bash
# Multi-step calculation
fr-debug run "Convert 5 miles to km, then add 10% for elevation gain, and tell me how long it would take to walk at 3 mph."

# Weather + conditional logic
fr-debug run "What's the current temperature in Boston? If I triple that number and subtract 50, do I get a positive result?"

# Search + percentage
fr-debug run "Search for the population of Tokyo, then calculate what percentage of world population (8B) that is."
```

Self-heal on any task (catches tool failures, API errors, etc.):

```bash
fr-debug selfheal "Convert 5 miles to km and add 10%" --max-attempts 3
```

#### Running the demo
```bash
bash demo_scenarios.sh
```

Generates `graph_attempt_*.html` for each attempt, showing execution flow and error nodes.

### Automatic self‑healing

A new helper and CLI command implement the recursive repair loop described
above.  The Python API lives in ``create_react_agent.py`` as
``run_and_self_heal(query, ...)``; it:

1. runs the agent and obtains the weave call ID (using
   ``run_agent_with_call_id``)
2. fetches the trace and builds a networkx graph
3. finds the root cause using the existing RCA logic
4. writes an interactive HTML graph for the attempt (`graph_attempt_<n>.html`)
5. modifies the query via ``fix_query_for_root`` and repeats

#### Testing

Tests validate the repair loop with simulated and complex tasks:

```bash
pytest tests/test_self_heal.py tests/test_broken_tool.py -v
```

Open the generated `graph_attempt_*.html` files to inspect the call hierarchy;
red nodes indicate failures. The self-heal loop modifies the query and retries
until success or max attempts. To invoke from the CLI:

```bash
fr-debug selfheal "Convert 5 miles to km and add 10%" --max-attempts 3
```

This pattern can be extended to detect and fix more kinds of logical bugs
as you build the recursive self‑repair logic.
## Automated Prompt Optimizer for Small Models

A separate product: automatically improves a small model's system prompt through iterative error detection and self-correction. Model weights never change — the prompt gets smarter each iteration.

### Run

```bash
python main.py
```

### Requirements

- `OPENAI_API_KEY` (required) — for meta-optimizer and fallback small model
- `TAVILY_API_KEY` (optional) — for scenario generation; falls back to curated scenarios
- `REKA_API_KEY` (optional) — for Reka Flash as small model; falls back to GPT-4o-mini if unset
- `EVAL_MODEL` (optional) — which model to optimize: `reka-flash-3`, `gpt-4o-mini`, `gpt-3.5-turbo`, `function-gemma` (270M), or `gemma-2-2b` (2B, stronger)
- `HUGGINGFACE_HUB_TOKEN` (required for FunctionGemma) — for `google/functiongemma-270m-it`; also `pip install transformers torch accelerate`
- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` (optional) — for Neo4j graph; pyvis HTML works without it

### Flow

1. **Scenario Generator** — Uses Tavily to find math/reasoning problems, or curated fallbacks
2. **Evaluator** — Runs Reka Flash (or GPT-4o-mini) on each scenario, scores pass/fail
3. **Optimizer** — LangGraph loop: evaluate → if &lt;90% pass rate, rewrite prompt → repeat (max 5 iters)
4. **Graph Visualizer** — Pyvis HTML shows optimization journey (red=failed, green=success)

Output: `optimization_graph.html` (opens in browser), `scenarios.json`, Weave traces.

---

## Package Layout

```text
fr_debug/
  cli/           # Typer app + entrypoint
  agents/        # Agent discovery/loading
  analysis/      # Trace graph + RCA/diff/scoring
  integrations/  # External service clients (Weave)
  storage/       # Local log file helpers
  common/        # Shared settings/constants
  core/          # Backward-compatibility shims
```
