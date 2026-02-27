#!/bin/bash

# Demo script: Test self-healing agent with complex tasks
# Complex tasks can elicit organic logical errors (wrong tool choice,
# calculation mistakes, misread results). The self-healing loop detects
# failures, analyzes the trace, and retries with modified queries.

set -e

source .venv/bin/activate

echo "═══════════════════════════════════════════════════════════════════"
echo "🚀 DEMO: Self-Healing Agent with Complex Tasks"
echo "═══════════════════════════════════════════════════════════════════"
echo ""
echo "Running complex tasks that may trigger organic errors."
echo "If the agent fails (tool error, API timeout, etc.), the self-heal"
echo "loop will backtrack, graph the trace, and retry with a fixed query."
echo ""

# Clean up old graphs
rm -f graph_attempt_*.html graph_summary.html

echo "📊 Task 1: Multi-step calculation with units"
echo "────────────────────────────────────────────"
fr-debug selfheal "Convert 5 miles to km, then add 10% for elevation gain, and tell me how long it would take to walk at 3 mph." --max-attempts 3
echo ""
sleep 2

rm -f graph_attempt_*.html

echo "📊 Task 2: Weather + conditional logic"
echo "──────────────────────────────────────"
fr-debug selfheal "What's the current temperature in Boston? If I triple that number and subtract 50, do I get a positive result? Show your work." --max-attempts 3
echo ""
sleep 2

rm -f graph_attempt_*.html

echo "📊 Task 3: Search + percentage calculation"
echo "──────────────────────────────────────────"
fr-debug selfheal "Search for the population of Tokyo, then calculate what percentage of world population (8B) that is. Double-check your math." --max-attempts 3
echo ""

echo "═══════════════════════════════════════════════════════════════════"
echo "✅ DEMO COMPLETE"
echo "═══════════════════════════════════════════════════════════════════"
echo ""
echo "📈 What to observe:"
echo "   • Complex tasks may cause tool errors, timeouts, or logical mistakes"
echo "   • The self-healing loop detects failures via Weave traces"
echo "   • Queries are rewritten (e.g. 'Be precise...') and retried"
echo "   • Graphs (graph_attempt_*.html) show execution flow and error nodes"
echo ""
echo "🔍 To examine graphs: open graph_attempt_*.html or graph_summary.html"
echo "🧪 To run tests: pytest tests/test_self_heal.py tests/test_broken_tool.py -v"
echo ""
