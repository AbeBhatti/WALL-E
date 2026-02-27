# file: multi_tool_agent.py
import argparse
import os
import datetime
import math
import json
import uuid
from typing import Annotated, Sequence, Literal, Any
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun

# We expose some weave client helpers at module level so that callers
# (especially tests) can monkeypatch them easily.
from fr_debug.integrations.weave_client import get_weave_trace

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition, InjectedState

try:
    import weave
    _WEAVE_IMPORT_ERROR: str | None = None
except Exception as e:
    weave = None
    _WEAVE_IMPORT_ERROR = str(e)

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

llm = ChatOpenAI(model="gpt-5-mini", temperature=0.2)  # slightly higher temp for creativity
DEFAULT_WEAVE_PROJECT = os.getenv("WEAVE_PROJECT", "lang-graph-agent")


def weave_op(func):
    if weave is None:
        return func
    try:
        return weave.op()(func)
    except Exception:
        return func


def init_weave_tracing(project_name: str = DEFAULT_WEAVE_PROJECT, enabled: bool = True) -> bool:
    if not enabled:
        print("Weave tracing: disabled")
        return False

    if weave is None:
        print(f"Weave tracing unavailable: {_WEAVE_IMPORT_ERROR or 'weave import failed'}")
        return False

    try:
        weave.init(project_name, global_attributes={"app": "lang-graph-agent"})
        print(f"Weave tracing enabled for project: {project_name}")
        return True
    except Exception as e:
        print(f"Weave tracing init failed: {e}")
        return False

# ──────────────────────────────────────
# TOOLS (split by agent responsibility)
# ──────────────────────────────────────

search = DuckDuckGoSearchRun()

@tool
def web_search(query: str) -> str:
    """Search the internet for current or factual information."""
    return search.invoke(query)

@tool
def mock_weather(city: str) -> str:
    """Get current weather for a US city using the National Weather Service API."""
    import urllib.request

    city_coords = {
        "san jose": (37.3382, -121.8863),
        "new york": (40.7128, -74.0060),
        "los angeles": (34.0522, -118.2437),
        "chicago": (41.8781, -87.6298),
        "houston": (29.7604, -95.3698),
        "phoenix": (33.4484, -112.0740),
        "san francisco": (37.7749, -122.4194),
        "seattle": (47.6062, -122.3321),
        "denver": (39.7392, -104.9903),
        "boston": (42.3601, -71.0589),
    }
    coords = city_coords.get(city.lower())
    if not coords:
        return f"City '{city}' not supported. Try: {', '.join(city_coords.keys())}."
    lat, lon = coords
    headers = {"User-Agent": "lang-graph-agent/1.0"}
    try:
        req = urllib.request.Request(f"https://api.weather.gov/points/{lat},{lon}", headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            points = json.loads(r.read())
        stations_url = points["properties"]["observationStations"]
        req = urllib.request.Request(stations_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            stations = json.loads(r.read())
        station_id = stations["features"][0]["properties"]["stationIdentifier"]
        req = urllib.request.Request(
            f"https://api.weather.gov/stations/{station_id}/observations/latest",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            obs = json.loads(r.read())["properties"]
        temp_c = obs.get("temperature", {}).get("value")
        temp_str = f"{temp_c:.1f}°C / {(temp_c * 9/5) + 32:.1f}°F" if temp_c is not None else "N/A"
        description = obs.get("textDescription", "N/A")
        humidity = obs.get("relativeHumidity", {}).get("value")
        humidity_str = f"{humidity:.0f}%" if humidity is not None else "N/A"
        wind_speed = obs.get("windSpeed", {}).get("value")
        wind_str = f"{wind_speed:.1f} km/h" if wind_speed is not None else "N/A"
        return (
            f"Weather in {city.title()} (station {station_id}): "
            f"{description}, {temp_str}, humidity {humidity_str}, wind {wind_str}"
        )
    except Exception as e:
        return f"Error fetching weather: {e}"

# Research agent tools: web search + weather
research_tools = [web_search, mock_weather]

@tool
def calculator(expression: str) -> str:
    """Evaluate a safe math expression. Supports +, -, *, /, **, math functions like sin, cos, sqrt."""
    allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed_names.update({"__builtins__": {}})  # block dangerous stuff
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_current_datetime(format: Literal["date", "time", "full"] = "full") -> str:
    """Get the current date and/or time."""
    now = datetime.datetime.now()
    if format == "date":
        return now.strftime("%Y-%m-%d")
    elif format == "time":
        return now.strftime("%H:%M:%S")
    else:
        return now.strftime("%Y-%m-%d %H:%M:%S %Z")

@tool
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units: length (m↔ft, km↔mi), weight (kg↔lb), temp (C↔F)."""
    conversions = {
        ("m", "ft"): value * 3.28084,
        ("ft", "m"): value / 3.28084,
        ("km", "mi"): value * 0.621371,
        ("mi", "km"): value / 0.621371,
        ("kg", "lb"): value * 2.20462,
        ("lb", "kg"): value / 2.20462,
        ("c", "f"): (value * 9/5) + 32,
        ("f", "c"): (value - 32) * 5/9,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        return f"{value} {from_unit} = {conversions[key]:.2f} {to_unit}"
    return "Unsupported conversion. Try: m↔ft, km↔mi, kg↔lb, C↔F"

# Reasoning agent tools: math, datetime, unit conversion
reasoning_tools = [calculator, get_current_datetime, unit_converter]

@tool
def summarize_text(
    state: Annotated[dict, InjectedState],
    text: str = "",
    max_length: int = 220,
) -> str:
    """Summarize text with awareness of prior tool outputs in the current graph flow."""

    def _to_text(content: object) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(str(part) for part in content)
        return str(content)

    source_text = text.strip()
    if not source_text:
        # Build context from recent messages, including tool outputs.
        snippets = []
        for msg in reversed(state.get("messages", [])):
            content = _to_text(getattr(msg, "content", "")).strip()
            if not content:
                continue
            if isinstance(msg, ToolMessage):
                label = f"Tool[{msg.name}]"
            elif isinstance(msg, HumanMessage):
                label = "User"
            elif isinstance(msg, AIMessage):
                label = "Assistant"
            else:
                label = msg.__class__.__name__
            snippets.append(f"{label}: {content[:500]}")
            if len(snippets) >= 14:
                break
        snippets.reverse()
        source_text = "\n".join(snippets)

    if not source_text:
        return "No prior context available to summarize."

    prompt = (
        "Summarize this flow concisely.\n"
        "Focus on key tool outputs and final conclusions.\n"
        "Preserve important numbers, dates, and units.\n"
        f"Target length: <= {max_length} characters.\n\n"
        f"{source_text}"
    )
    summary = llm.invoke(prompt).content
    summary_text = summary.strip() if isinstance(summary, str) else str(summary).strip()
    if len(summary_text) <= max_length:
        return summary_text
    return summary_text[: max_length - 3].rstrip() + "..."

# ──────────────────────────────────────
# STATE (shared by all agents)
# ──────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ──────────────────────────────────────
# RESEARCH AGENT (web search + weather retrieval)
# ──────────────────────────────────────
RESEARCH_SYSTEM = (
    "You are a Research Agent. Your job is to retrieve data: web search, weather, facts.\n"
    "Use web_search for current information, factual lookups, news.\n"
    "Use mock_weather for current weather in supported US cities.\n"
    "Return concise, factual results. Do not do math or unit conversions."
)
research_llm = llm.bind_tools(research_tools)
research_tool_node = ToolNode(research_tools)

def _research_agent_node(state: AgentState):
    msgs = [SystemMessage(content=RESEARCH_SYSTEM)] + list(state["messages"])
    out = research_llm.invoke(msgs)
    return {"messages": [out]}

research_workflow = StateGraph(AgentState)
research_workflow.add_node("agent", _research_agent_node)
research_workflow.add_node("tools", research_tool_node)
research_workflow.add_edge(START, "agent")
research_workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
research_workflow.add_edge("tools", "agent")

# ──────────────────────────────────────
# REASONING AGENT (math, unit conversion, date logic)
# ──────────────────────────────────────
REASONING_SYSTEM = (
    "You are a Reasoning Agent. Your job is math, unit conversions, date arithmetic, logical deductions.\n"
    "Use calculator for numeric expressions. Use unit_converter for m/ft, km/mi, kg/lb, C/F.\n"
    "Use get_current_datetime for today's date or time.\n"
    "Do NOT search the web or fetch weather. Return clear numeric results with units."
)
reasoning_llm = llm.bind_tools(reasoning_tools)
reasoning_tool_node = ToolNode(reasoning_tools)

def _reasoning_agent_node(state: AgentState):
    msgs = [SystemMessage(content=REASONING_SYSTEM)] + list(state["messages"])
    out = reasoning_llm.invoke(msgs)
    return {"messages": [out]}

reasoning_workflow = StateGraph(AgentState)
reasoning_workflow.add_node("agent", _reasoning_agent_node)
reasoning_workflow.add_node("tools", reasoning_tool_node)
reasoning_workflow.add_edge(START, "agent")
reasoning_workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
reasoning_workflow.add_edge("tools", "agent")


def _run_sub_agent_to_completion(workflow: StateGraph, task: str, agent_name: str) -> str:
    """Run a sub-agent until it returns a final response (no more tool calls)."""
    tid = f"{agent_name}_{uuid.uuid4().hex[:8]}"
    mem = MemorySaver()
    g = workflow.compile(checkpointer=mem)
    result = g.invoke(
        {"messages": [HumanMessage(content=task)]},
        {"configurable": {"thread_id": tid}},
    )
    msgs = result.get("messages", [])
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and m.content and not (m.tool_calls):
            return str(m.content).strip()
    return "No response produced."


def _delegate_to_research_impl(task: str) -> str:
    return _run_sub_agent_to_completion(research_workflow, task, "research")


def _delegate_to_reasoning_impl(task: str) -> str:
    return _run_sub_agent_to_completion(reasoning_workflow, task, "reasoning")


@tool
def delegate_to_research(task: str) -> str:
    """Delegate a research subtask to the Research Agent. Use for: web search, weather lookup, factual data retrieval, current events."""
    return _delegate_to_research_impl(task)


@tool
def delegate_to_reasoning(task: str) -> str:
    """Delegate a reasoning subtask to the Reasoning Agent. Use for: math, unit conversions, date arithmetic, logical deductions, calculations."""
    return _delegate_to_reasoning_impl(task)


ORCHESTRATOR_SYSTEM = (
    "You are the Orchestrator Agent. Break down the user's query into subtasks and delegate to specialists.\n"
    "- Use delegate_to_research for: web search, weather, factual lookups, current data.\n"
    "- Use delegate_to_reasoning for: math, unit conversions, dates, logical deductions.\n"
    "You may call multiple delegates in sequence. Monitor their results and synthesize a final answer.\n"
    "If a subtask needs both research and reasoning, delegate research first to get data, then delegate reasoning for the calculations.\n"
    "Never do the work yourself—always delegate. Return a clear final answer to the user."
)

orchestrator_tools = [delegate_to_research, delegate_to_reasoning, summarize_text]
tool_node = ToolNode(orchestrator_tools)
llm_with_tools = llm.bind_tools(orchestrator_tools)
SYSTEM_PROMPT = ORCHESTRATOR_SYSTEM


def _stringify_content(content: Any, max_chars: int = 1200) -> str:
    if isinstance(content, str):
        text = content
    else:
        text = json.dumps(content, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _serialize_message(msg: BaseMessage) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": msg.__class__.__name__,
        "content": _stringify_content(getattr(msg, "content", "")),
    }
    if isinstance(msg, ToolMessage):
        item["tool_name"] = msg.name
        item["tool_call_id"] = msg.tool_call_id
    if isinstance(msg, AIMessage):
        item["tool_calls"] = msg.tool_calls or []
    return item


def _extract_retrieved_documents(tool_name: str, output_text: str, max_docs: int = 6) -> list[dict[str, Any]]:
    if tool_name != "web_search":
        return []
    lines = [line.strip(" •-\t") for line in output_text.splitlines() if line.strip()]
    docs = []
    for i, line in enumerate(lines[:max_docs], start=1):
        docs.append({"rank": i, "content": _stringify_content(line, max_chars=500)})
    return docs


class EventRecorder:
    """Write structured agent events to a JSONL file."""

    def __init__(self, thread_id: str):
        logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_thread = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in thread_id)
        self.path = os.path.join(logs_dir, f"events_{safe_thread}_{ts}.jsonl")
        self._fh = open(self.path, "a", encoding="utf-8")
        self._seq = 0
        self._session_id = uuid.uuid4().hex

    def record(self, event_type: str, payload: dict[str, Any]) -> None:
        self._seq += 1
        row = {
            "session_id": self._session_id,
            "seq": self._seq,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": event_type,
            "payload": payload,
        }
        self._fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

def _last_tool_was_summarize(messages: Sequence[BaseMessage]) -> bool:
    if not messages:
        return False
    last = messages[-1]
    return isinstance(last, ToolMessage) and last.name == "summarize_text"


def _build_agent_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    prompt_messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
    if _last_tool_was_summarize(messages):
        prompt_messages.append(
            SystemMessage(
                content=(
                    "summarize_text has already been called for this turn. "
                    "Do not call summarize_text again. "
                    "Respond with the final answer directly."
                )
            )
        )
    prompt_messages.extend(messages)
    return prompt_messages


@weave_op
def traced_llm_with_tools_call(prompt_messages: Sequence[BaseMessage]) -> AIMessage:
    """Trace the model+tool planning call as a distinct Weave op."""
    response = llm_with_tools.invoke(prompt_messages)
    if not isinstance(response, AIMessage):
        return AIMessage(content=_stringify_content(getattr(response, "content", response)))
    return response

# ──────────────────────────────────────
# NODES
# ──────────────────────────────────────
def agent(state: AgentState):
    prompt_messages = _build_agent_messages(state["messages"])
    response = traced_llm_with_tools_call(prompt_messages)
    return {"messages": [response]}

# ──────────────────────────────────────
# BUILD GRAPH
# ──────────────────────────────────────
workflow = StateGraph(state_schema=AgentState)

workflow.add_node("agent", agent)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition,  # if AIMessage has tool_calls → go to "tools", else END
    {"tools": "tools", END: END},
)

workflow.add_edge("tools", "agent")  # after tools → back to agent (loop!)

memory = MemorySaver()  # for thread persistence
graph = workflow.compile(checkpointer=memory)

# ──────────────────────────────────────
# RUN HELPER (nice printing)
# ──────────────────────────────────────
@weave_op
def run_agent(query: str, thread_id: str = "multi_tool_thread"):
    # Build a fresh graph with its own memory for every invocation.  The
    # previously defined global ``graph`` is re-used elsewhere (e.g. during
    # tests) but it retains internal state between calls which caused
    # conversation history to leak across attempts.  Creating a new graph each
    # time guarantees a clean starting point.
    local_memory = MemorySaver()
    local_graph = workflow.compile(checkpointer=local_memory)

    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=query)]}
    recorder = EventRecorder(thread_id=thread_id)
    pending_tool_calls: dict[str, dict[str, Any]] = {}
    previous_messages: list[BaseMessage] = []

    print("\n" + "="*60)
    print(f"QUERY: {query}")
    print("="*60 + "\n")
    print(f"🧾 Event log: {recorder.path}\n")

    recorder.record("session_start", {"thread_id": thread_id})
    recorder.record("system_prompt", {"content": SYSTEM_PROMPT})
    recorder.record("user_prompt", {"content": query})

    try:
        for event in local_graph.stream(inputs, config, stream_mode="values"):
            messages = list(event.get("messages", []))
            last_msg = messages[-1]

            new_messages = messages[len(previous_messages):]
            recorder.record(
                "state_change",
                {
                    "message_count_before": len(previous_messages),
                    "message_count_after": len(messages),
                    "new_messages": [_serialize_message(m) for m in new_messages],
                },
            )
            previous_messages = messages

            if isinstance(last_msg, AIMessage):
                prompt_messages = _build_agent_messages(messages[:-1])
                recorder.record(
                    "model_prompt",
                    {"messages": [_serialize_message(m) for m in prompt_messages]},
                )
                recorder.record(
                    "model_output",
                    {
                        "content": _stringify_content(last_msg.content),
                        "tool_calls": last_msg.tool_calls or [],
                    },
                )

                print(f"🤖 Agent thinks: {last_msg.content.strip()}")

                if last_msg.tool_calls:
                    for c in last_msg.tool_calls:
                        name = c.get("name", "")
                        task_preview = (c.get("args", {}).get("task", "") or "")[:80]
                        if name == "delegate_to_research":
                            print(f"   🔬 Delegating to Research Agent: {task_preview}{'...' if len(task_preview) >= 80 else ''}")
                        elif name == "delegate_to_reasoning":
                            print(f"   🧮 Delegating to Reasoning Agent: {task_preview}{'...' if len(task_preview) >= 80 else ''}")
                    calls = [f"{c['name']}({c['args']})" for c in last_msg.tool_calls]
                    print(f"   → Planning to call: {', '.join(calls)}")
                    for call in last_msg.tool_calls:
                        call_id = call.get("id") or uuid.uuid4().hex
                        pending_tool_calls[call_id] = {
                            "tool_name": call.get("name"),
                            "tool_input": call.get("args", {}),
                        }
                        recorder.record(
                            "tool_call",
                            {
                                "tool_call_id": call_id,
                                "tool_name": call.get("name"),
                                "tool_input": call.get("args", {}),
                            },
                        )

            elif isinstance(last_msg, ToolMessage):
                tool_call = pending_tool_calls.pop(last_msg.tool_call_id, {})
                tool_name = last_msg.name or tool_call.get("tool_name", "unknown_tool")
                tool_input = tool_call.get("tool_input", {})
                tool_output = _stringify_content(last_msg.content, max_chars=2500)

                print(f"   Tool '{tool_name}' returned: {tool_output[:300]}{'...' if len(tool_output)>300 else ''}")

                recorder.record(
                    "tool_result",
                    {
                        "tool_call_id": last_msg.tool_call_id,
                        "tool_name": tool_name,
                        "tool_input": tool_input,
                        "tool_output": tool_output,
                    },
                )

                docs = _extract_retrieved_documents(tool_name, tool_output)
                if docs:
                    recorder.record(
                        "retrieved_documents",
                        {
                            "tool_name": tool_name,
                            "tool_input": tool_input,
                            "documents": docs,
                        },
                    )
    except Exception as e:
        recorder.record(
            "error",
            {
                "error_type": e.__class__.__name__,
                "message": str(e),
            },
        )
        raise
    finally:
        recorder.record("session_end", {"thread_id": thread_id})
        recorder.close()

    print()



# ---------------------------------------------------------------------------
# Self‑healing / recursive helpers
# ---------------------------------------------------------------------------


def run_agent_with_call_id(query: str, thread_id: str = "multi_tool_thread", weave_project: str = DEFAULT_WEAVE_PROJECT) -> str | None:
    """Run the agent and return the Weave call ID for the trace.

    This wraps ``run_agent`` (which does the actual message/tool orchestration)
    and then uses the helper in ``fr_debug.integrations.weave_client`` to
    ask Weave what the last call ID was.  The return value may be ``None`` if
    weaving is disabled or no call could be found.

    If the agent raises an exception (for example, because a tool failed), we
    swallow it here so that callers can still obtain the trace ID and perform
    root‑cause analysis.  The exception will have been recorded in the
    log/trace by ``run_agent`` itself.
    """
    from fr_debug.integrations.weave_client import get_latest_call_id

    init_weave_tracing(project_name=weave_project, enabled=True)
    try:
        run_agent(query, thread_id=thread_id)
    except Exception:
        # ignore: the error will be analyzed by callers
        pass
    return get_latest_call_id(weave_project)


def visualize_graph(graph, output_path: str):
    """Write an interactive HTML visualization of a networkx DiGraph.

    Nodes colored red/green based on their ``status`` attribute.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        print("pyvis not installed; skipping graph visualization")
        return

    net = Network(directed=True, notebook=False)
    for node, data in graph.nodes(data=True):
        color = "red" if data.get("status") == "error" else "green"
        # derive a shorter label from the operation name for readability
        op = data.get("op_name", "") or ""
        short = op
        # drop any leading path components
        if "/" in short:
            short = short.rsplit("/", 1)[-1]
        # drop trailing colon/uuid suffixes
        if ":" in short:
            short = short.split(":", 1)[0]
        # append truncated call-id so nodes remain unique
        short = f"{short}\n{node[:8]}"
        # full details on hover
        title = f"{op}\n{node}"
        net.add_node(node, label=short, title=title, color=color)
    for u, v in graph.edges():
        net.add_edge(u, v)
    # directly write the HTML file; ``show`` tries to open a browser or
    # render in a notebook which may fail in headless/test environments.
    net.write_html(output_path)


def fix_query_for_root(query: str, root_tag: str | None, root_node: str | None) -> str:
    """Return a modified query that attempts to avoid the reported root cause.

    For organic errors (Tool Failure, Retrieval Failure, etc.), we try generic
    retry strategies: add context, simplify, or rephrase. When no specific fix
    applies, return the original query (caller will abort if unchanged).
    """
    if root_tag == "Tool Failure":
        # If a tool failed (e.g. invalid input, API error), try adding more
        # explicit instructions to be more careful.
        if "Be precise" in query or "step by step" in query.lower():
            return query  # Already tried, no further fix
        return f"Be precise and verify each step. {query}"

    if root_tag == "Retrieval Failure":
        # Web search or similar failed; try rephrasing the search intent
        if "Try alternative phrasing:" in query:
            return query
        return f"Try alternative phrasing: {query}"

    if root_tag == "Model Failure":
        # LLM-related failure; simplify the task
        if "Simplified task:" in query:
            return query
        return f"Simplified task: {query}"

    if root_tag == "Agent Loop":
        # Agent is looping; add a constraint
        if "Limit to 3 steps max" in query:
            return query
        return f"Limit to 3 steps max. {query}"

    return query


def generate_summary_html(attempts: list[dict], output_path: str = "graph_summary.html") -> str:
    """Generate an HTML summary page showing all self-heal attempts.
    
    Args:
        attempts: List of dicts with keys: attempt, query, status, graph_file, root_cause
        output_path: Where to write the summary HTML
    
    Returns:
        Path to the generated summary HTML
    """
    html_rows = []
    for attempt_info in attempts:
        attempt_num = attempt_info["attempt"]
        query = attempt_info["query"]
        status = attempt_info["status"]  # "success" or "error"
        graph_file = attempt_info["graph_file"]
        root_cause = attempt_info.get("root_cause", "")
        
        # Color and icon for status
        if status == "success":
            status_badge = '<span style="color: green; font-weight: bold;">✓ SUCCESS</span>'
            row_color = "#f0fff0"  # light green
        else:
            status_badge = '<span style="color: red; font-weight: bold;">✗ ERROR</span>'
            row_color = "#fff5f5"  # light red
        
        root_cause_text = f'<small style="color: #666;">{root_cause}</small>' if root_cause else ""
        
        html_rows.append(f"""
        <tr style="background-color: {row_color};">
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center; font-weight: bold;">
                {attempt_num}
            </td>
            <td style="padding: 12px; border: 1px solid #ddd; font-family: monospace; font-size: 13px;">
                {query}
            </td>
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">
                {status_badge}
            </td>
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">
                <a href="{graph_file}" target="_blank" style="color: #0066cc; text-decoration: none; font-weight: bold;">
                    View Graph →
                </a>
            </td>
            <td style="padding: 12px; border: 1px solid #ddd; font-size: 12px;">
                {root_cause_text}
            </td>
        </tr>
        """)
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Self-Healing Agent Summary</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                margin: 20px;
                background-color: #f9f9f9;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background-color: white;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                padding: 20px;
            }}
            h1 {{
                color: #333;
                margin-bottom: 10px;
            }}
            .subtitle {{
                color: #666;
                margin-bottom: 20px;
                font-size: 14px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }}
            thead {{
                background-color: #f0f0f0;
                border-bottom: 2px solid #ccc;
            }}
            th {{
                padding: 12px;
                text-align: left;
                font-weight: bold;
                color: #333;
            }}
            td {{
                padding: 12px;
                border: 1px solid #ddd;
            }}
            .success {{
                color: green;
                font-weight: bold;
            }}
            .error {{
                color: red;
                font-weight: bold;
            }}
            a {{
                color: #0066cc;
                text-decoration: none;
            }}
            a:hover {{
                text-decoration: underline;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔄 Self-Healing Agent Progression</h1>
            <div class="subtitle">
                Showing repair attempts and their outcomes
            </div>
            
            <table>
                <thead>
                    <tr>
                        <th style="width: 60px;">Attempt</th>
                        <th>Query</th>
                        <th style="width: 100px;">Status</th>
                        <th style="width: 110px;">Graph</th>
                        <th style="width: 200px;">Root Cause</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(html_rows)}
                </tbody>
            </table>
            
            <div style="margin-top: 20px; padding: 15px; background-color: #f0f8ff; border-left: 4px solid #0066cc; font-size: 13px; color: #333;">
                <strong>💡 How to read this:</strong> Each row shows one attempt of the self-healing loop. 
                The query is modified after each error to fix the issue. Click "View Graph" to see the execution trace.
                Red nodes indicate failures; green nodes indicate success.
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(output_path, "w") as f:
        f.write(html_content)
    
    return output_path


def run_and_self_heal(query: str, max_attempts: int = 3, weave_project: str = DEFAULT_WEAVE_PROJECT, thread_id: str = "multi_tool_thread"):
    """Try running the agent, analyze the trace, and automatically retry.

    Returns a tuple ``(final_query, graph, call_id, root_cause)`` where
    ``root_cause`` is ``None`` on success.  Writes per-attempt graphs to
    ``graph_attempt_<n>.html`` in the working directory so you can inspect them.
    Also generates a summary HTML file showing all attempts.
    """
    from fr_debug.analysis.graph_builder import build_graph
    from fr_debug.analysis.rca import find_root_cause
    from fr_debug.analysis.mast import tag_all
    from fr_debug.integrations.weave_client import get_weave_trace

    attempt = 0
    current = query
    attempts_log = []  # Track all attempts for summary
    
    while attempt < max_attempts:
        attempt += 1
        print(f"\n=== attempt {attempt}: running with query:\n{current}\n")
        # use a distinct thread id so the LangGraph memory doesn't carry over
        attempt_thread = f"{thread_id}_attempt{attempt}"
        call_id = run_agent_with_call_id(current, thread_id=attempt_thread, weave_project=weave_project)
        trace = get_weave_trace(call_id, weave_project)
        g = build_graph(trace)
        root = find_root_cause(g)
        tags = tag_all(g)

        graph_file = f"graph_attempt_{attempt}.html"
        visualize_graph(g, graph_file)
        print(f"graph for attempt {attempt} written to {graph_file}")

        # Log this attempt
        if root is None:
            status = "success"
            root_cause_label = ""
        else:
            status = "error"
            root_cause_label = tags.get(root, "Unknown")
            print(f"root cause node {root} tagged {root_cause_label}")

        attempts_log.append({
            "attempt": attempt,
            "query": current,
            "status": status,
            "graph_file": graph_file,
            "root_cause": root_cause_label
        })

        if root is None:
            print("no root cause found – success")
            # Generate summary and print path
            summary_path = generate_summary_html(attempts_log)
            print(f"\n📊 Summary: {summary_path}")
            return current, g, call_id, None

        new_query = fix_query_for_root(current, root_cause_label, root)
        if new_query == current:
            print("unable to modify query further, aborting")
            return current, g, call_id, root
        current = new_query

    # If we max out attempts, generate summary before raising
    summary_path = generate_summary_html(attempts_log)
    print(f"\n📊 Summary: {summary_path}")
    raise RuntimeError(f"failed to self-heal after {max_attempts} attempts")



# ---------------------------------------------------------------------------
# command-line argument parsing remains unchanged
# ---------------------------------------------------------------------------

# Complex tasks that can elicit organic logical errors (wrong tool choice,
# calculation mistakes, misread results). Use these to test if the self-heal
# loop catches and fixes real mistakes.
# complex_tasks.py
# These prompts are designed to create naturally complex execution graphs
# by introducing ambiguity, multi-dependency chains, and conflicting constraints.
# They do NOT hardcode errors — complexity emerges organically from the tasks.

COMPLEX_TASK_PROMPTS = [

    # ── WEATHER + JUDGMENT ──────────────────────────────────────────────────
    # Forces two weather calls, a comparison, and subjective reasoning.
    # The agent must reconcile two different climates and make a real recommendation.
    "I'm flying from San Jose to Boston tomorrow. Should I pack a jacket? "
    "Compare the weather in both cities and factor in that I'm used to California weather.",

    # ── ITERATIVE MATH + DATE CHAINING ──────────────────────────────────────
    # Chains datetime → repeated calculator calls. Compounding math errors
    # occur naturally if the agent misreads intermediate results.
    "Get today's date. I want to run a 10K race in 8 weeks. "
    "I can currently run 3 miles at 5 mph, and I need to increase my weekly distance by 10% each week. "
    "Will I be ready in time? What will my longest training run be by week 8, in both miles and km?",

    # ── MULTI-SEARCH + UNIT CHAIN ────────────────────────────────────────────
    # Three tool dependencies where each output feeds the next.
    # Ambiguous search results for gold price and exchange rate create natural failure points.
    "Search for the current price of gold per ounce. Convert that to price per gram. "
    "Then tell me what 2.5 pounds of gold is worth. Show each step.",

    # ── TRAVEL PLANNING + CONFLICTING CONSTRAINTS ───────────────────────────
    # Requires search for distance, calculator for fuel and time, and
    # the agent must juggle multiple variables simultaneously.
    "I need to drive from San Jose to Denver. Search for the approximate driving distance. "
    "Calculate the fuel cost assuming 28 mpg and $3.50 per gallon. "
    "Then tell me total drive time at an average of 65 mph, and how many days that is if I drive 8 hours a day.",

    # ── WEATHER + UNIT CONVERSION + CONDITIONAL LOGIC ───────────────────────
    # The agent must fetch real data, convert units, then apply conditional reasoning.
    # Tricky because the conclusion changes depending on which unit system is used.
    "What's the current temperature in both San Jose and Boston? "
    "Convert both to Fahrenheit and Celsius. "
    "If the average of the two cities (in Celsius) is above 10°C, I'll go outside. Should I?",

    # ── DATE ARITHMETIC + MULTI-STEP DEPENDENCY ─────────────────────────────
    # The agent must get today's date, do forward date math, then chain into
    # a second calculation. Easy to make an off-by-one error organically.
    "Get today's date. My lease ends in exactly 90 days. "
    "How many weeks is that? If I need to give 60 days notice, what is the latest date I can give notice? "
    "And how many days do I have left before that notice deadline from today?",

    # ── POPULATION + PERCENTAGE + SANITY CHECK ──────────────────────────────
    # Builds on the Tokyo test that already showed search indecisiveness.
    # Added a sanity check step forces the agent to verify its own math.
    "Search for the current population of Tokyo and the current population of California. "
    "Calculate what percentage of California's population would fit in Tokyo. "
    "Does that number seem reasonable? Sanity check it against the world population of 8 billion.",

    # ── COMPOUND UNIT CONVERSION + FINANCIAL MATH ───────────────────────────
    # Multi-hop: distance → time → cost. Each step depends on the last.
    # Realistic failure point: agent may forget to convert units mid-chain.
    "I want to bike from San Jose to San Francisco. "
    "Search for the approximate distance in miles. Convert it to km. "
    "If I bike at 12 mph, how long will it take? "
    "If I burn 400 calories per hour biking, how many calories will I burn total? "
    "And how many 200-calorie granola bars should I bring?",

]

# Use this as the default if no query is passed via CLI

DEFAULT_QUERY = COMPLEX_TASK_PROMPTS[0]


def _parse_args():
    parser = argparse.ArgumentParser(description="LangGraph multi-tool CLI")
    parser.add_argument(
        "query",
        nargs="?",
        default=DEFAULT_QUERY,
        help="User query to run through the agent",
    )
    parser.add_argument(
        "--thread-id",
        default="multi_tool_thread",
        help="Conversation thread id for LangGraph memory",
    )
    parser.add_argument(
        "--weave-project",
        default=DEFAULT_WEAVE_PROJECT,
        help="Weights & Biases Weave project name",
    )
    parser.add_argument(
        "--no-weave",
        action="store_true",
        help="Disable Weave automatic tracing",
    )
    return parser.parse_args()


# ──────────────────────────────────────
# Try it!
# ──────────────────────────────────────
if __name__ == "__main__":
    args = _parse_args()
    weave_enabled = init_weave_tracing(
        project_name=args.weave_project,
        enabled=not args.no_weave,
    )
    try:
        run_agent(args.query, thread_id=args.thread_id)
    finally:
        if weave_enabled and weave is not None:
            try:
                weave.finish()
            except Exception:
                pass
