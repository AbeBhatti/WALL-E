from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from fr_debug.agents.loader import load_agent_func
from fr_debug.storage.log_store import format_payload, iter_log_files, read_jsonl
from fr_debug.common.settings import DEFAULT_THREAD_ID, DEFAULT_WEAVE_PROJECT, console


app = typer.Typer(help="fr-debug CLI for running and debugging agent traces")
logs_app = typer.Typer(help="Inspect local JSONL debug logs")
app.add_typer(logs_app, name="logs")


@app.command()
def run(
    query: str = typer.Argument(..., help="User query to run through the agent"),
    agent: Optional[str] = typer.Option(None, "--agent", help="Agent callable as 'module.path:function_name'"),
    thread_id: str = typer.Option(DEFAULT_THREAD_ID, "--thread-id", help="Thread id used by LangGraph memory"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
    no_weave: bool = typer.Option(False, "--no-weave", help="Disable Weave tracing"),
) -> None:
    """Run an agent for a query. Auto-scans the current project for agent callables."""
    run_fn, init_fn = load_agent_func(agent)

    weave_enabled = False
    weave_mod = None
    if not no_weave:
        if init_fn is not None:
            weave_enabled = init_fn(project_name=weave_project, enabled=True)
            try:
                import weave as weave_mod  # type: ignore[no-redef]
            except ImportError:
                weave_mod = None
        else:
            try:
                import weave as weave_mod  # type: ignore[no-redef]

                weave_mod.init(weave_project)
                weave_enabled = True
            except Exception as exc:
                console.print(f"[yellow]Weave init failed:[/yellow] {exc}")

    try:
        sig = inspect.signature(run_fn)
        if "thread_id" in sig.parameters:
            run_fn(query, thread_id=thread_id)
        else:
            run_fn(query)
    finally:
        if weave_enabled and weave_mod is not None:
            try:
                weave_mod.finish()
            except Exception:
                pass


@logs_app.command("list")
def logs_list() -> None:
    """List available log files."""
    files = iter_log_files()
    if not files:
        console.print("[dim]No log files found in ./logs[/dim]")
        raise typer.Exit()

    table = Table(title=f"Found {len(files)} log file(s)")
    table.add_column("#", style="dim", width=4)
    table.add_column("Path")
    for idx, path in enumerate(files, start=1):
        table.add_row(str(idx), str(path))
    console.print(table)


@logs_app.command("show")
def logs_show(
    file: Optional[str] = typer.Option(None, "--file", help="Path to a log file (defaults to latest)"),
    event: Optional[str] = typer.Option(None, "--event", help="Filter by event type (example: tool_call)"),
    last: Optional[int] = typer.Option(None, "--last", help="Show only the last N events"),
    max_chars: int = typer.Option(800, "--max-chars", help="Max chars per payload"),
) -> None:
    """Show events from a log file."""
    if file:
        path = Path(file).expanduser().resolve()
    else:
        files = iter_log_files()
        if not files:
            console.print("[red]No log files found in ./logs[/red]")
            raise typer.Exit(code=1)
        path = files[0]

    if not path.exists():
        console.print(f"[red]Log file not found:[/red] {path}")
        raise typer.Exit(code=1)

    rows = read_jsonl(path)
    if event:
        rows = [row for row in rows if row.get("event") == event]
    if last is not None:
        rows = rows[-last:]

    console.print(f"[bold]Log:[/bold] {path}")
    console.print(f"[bold]Events shown:[/bold] {len(rows)}\n")

    for row in rows:
        seq = row.get("seq", "?")
        timestamp = row.get("timestamp", "?")
        event_name = row.get("event", "unknown")
        payload = format_payload(row.get("payload", {}), max_chars)
        console.print(f"[dim]\\[{seq}][/dim] [cyan]{timestamp}[/cyan] [bold]{event_name}[/bold]")
        console.print(f"  [dim]{payload}[/dim]")


@app.command()
def selfheal(
    query: str = typer.Argument(..., help="User query to run and automatically self-heal"),
    max_attempts: int = typer.Option(3, "--max-attempts", help="Maximum repair attempts"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
    no_open: bool = typer.Option(False, "--no-open", help="Don't auto-open the summary HTML"),
) -> None:
    """Run the agent, analyze the resulting trace, and retry until no root cause.

    HTML graphs for each attempt are written to ``graph_attempt_<n>.html``.
    A summary page ``graph_summary.html`` shows all attempts and their outcomes.
    """
    import subprocess
    import platform
    
    from create_react_agent import run_and_self_heal

    final_query, graph, call_id, root = run_and_self_heal(query, max_attempts=max_attempts, weave_project=weave_project)
    console.print(f"[bold green]Final query:[/bold green] {final_query}")
    if root is None:
        console.print(f"[bold blue]Run succeeded without root cause. call_id={call_id}[/bold blue]")
    else:
        console.print(f"[bold red]Stopped with unresolved root cause {root}; call_id={call_id}[/bold red]")
    
    # Auto-open summary in browser
    if not no_open:
        try:
            summary_path = "graph_summary.html"
            if platform.system() == "Darwin":  # macOS
                subprocess.Popen(["open", summary_path])
            elif platform.system() == "Linux":
                subprocess.Popen(["xdg-open", summary_path])
            elif platform.system() == "Windows":
                subprocess.Popen(["start", summary_path])
        except Exception as e:
            console.print(f"[yellow]Could not auto-open summary:[/yellow] {e}")
            console.print(f"[cyan]Open manually:[/cyan] {summary_path}")


@app.command()
def analyze(
    call_id: str = typer.Argument(..., help="Weave call ID to analyze"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
) -> None:
    """Analyze a Weave call trace: root cause, MAST tags, suspicion scores."""
    from fr_debug.analysis.graph_builder import build_graph
    from fr_debug.analysis.mast import tag_all
    from fr_debug.analysis.rca import find_root_cause
    from fr_debug.analysis.scoring import score_nodes
    from fr_debug.integrations.weave_client import get_weave_trace

    console.print(f"[bold]Fetching trace[/bold] {call_id} from project [cyan]{weave_project}[/cyan]...")
    trace = get_weave_trace(call_id, weave_project)

    graph = build_graph(trace)
    root = find_root_cause(graph)
    tags = tag_all(graph)
    scores = score_nodes(graph, tags)

    console.print(f"\n[bold red]Root Cause Node:[/bold red] {root}")
    if root:
        root_data = graph.nodes[root]
        console.print(f"  op_name : {root_data.get('op_name', 'N/A')}")
        console.print(f"  MAST tag: {tags.get(root, 'N/A')}")
        console.print(f"  score   : {scores.get(root, 0.0):.3f}")
        console.print(f"  exception: {root_data.get('exception', 'None')}")

    top3 = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:3]
    console.print("\n[bold yellow]Top 3 Suspicious Nodes:[/bold yellow]")
    for node_id, score in top3:
        data = graph.nodes[node_id]
        console.print(
            f"  [{score:.3f}] {node_id}  op={data.get('op_name', '')}  "
            f"tag={tags.get(node_id, 'OK')}  status={data.get('status', 'ok')}"
        )


@app.command()
def debug(
    call_id: Optional[str] = typer.Argument(None, help="Weave call ID to debug (defaults to most recent trace)"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip LLM review; use rule-based hypotheses and convergence only"),
) -> None:
    """Cascading failure analysis: the Rover navigates the graph, an LLM reviews every step, then identifies the root cause (or reports all fine)."""
    from fr_debug.integrations.weave_client import get_weave_trace, get_latest_call_id
    from fr_debug.analysis.graph_builder import build_graph
    from fr_debug.analysis.rca import find_root_cause
    from fr_debug.analysis.mast import tag_all
    from fr_debug.analysis.scoring import score_nodes
    from fr_debug.analysis.rover import run_rover, get_root_cause_step
    from rich.panel import Panel

    resolved_id = call_id
    if not resolved_id:
        console.print(f"[dim]No call ID given — fetching most recent trace from [cyan]{weave_project}[/cyan]...[/dim]")
        resolved_id = get_latest_call_id(weave_project)
        if not resolved_id:
            console.print("[red]No traces found in this project.[/red]")
            raise typer.Exit(code=1)
        console.print(f"[dim]Using call: [cyan]{resolved_id}[/cyan][/dim]\n")

    try:
        trace = get_weave_trace(resolved_id, weave_project)
    except Exception as exc:
        console.print(f"[red]Failed to fetch trace:[/red] {exc}")
        raise typer.Exit(code=1)

    try:
        g = build_graph(trace)
    except Exception as exc:
        console.print(f"[red]Failed to build graph:[/red] {exc}")
        raise typer.Exit(code=1)

    if g.number_of_nodes() == 0:
        console.print("[yellow]Trace has no nodes to analyze.[/yellow]")
        raise typer.Exit(code=1)

    root_cause_id = find_root_cause(g)
    tags = tag_all(g)
    scores = score_nodes(g, tags)
    steps = run_rover(g, tags, scores, root_cause_id)
    root_step = get_root_cause_step(steps, root_cause_id)

    # ── Narrative: Cascading Failures ─────────────────────────────────────────
    op_display = (trace.get("op_name") or "unknown").split("/")[-1].split(":")[0]
    console.print(Panel(
        f"[bold]Trace[/bold] [cyan]{resolved_id}[/cyan]\n[dim]{op_display}[/dim]",
        title="[bold]Rover · Cascading Failure Analysis[/bold]",
        border_style="cyan",
    ))
    console.print()

    failure_nodes = [s for s in steps if s.status == "error"]
    if failure_nodes:
        fail_step = failure_nodes[0]
        console.print(
            "[bold]Agentic Search[/bold]: The Rover starts at the [red]Failure Node[/red] "
            f"(Step {fail_step.step_index}: [bold]{fail_step.short_name}[/bold]) "
            "and walks backward through the graph.\n"
        )
    else:
        console.print(
            "[bold]Agentic Search[/bold]: The Rover inspects the trace and walks backward "
            "from the most suspicious nodes.\n"
        )

    use_llm = not no_llm
    llm = None
    if use_llm:
        try:
            from fr_debug.analysis.llm_review import get_llm, review_step, get_root_cause_verdict
            llm = get_llm()
        except Exception as exc:
            console.print(f"[yellow]LLM review skipped:[/yellow] {exc}")
            use_llm = False

    if use_llm and llm:
        # ── LLM reviews each step; show what we're reviewing, then the model's assessment ──
        step_reviews: list[tuple[int, str, str]] = []  # (step_index, short_name, review_text)
        console.print("[bold]LLM review[/bold]: reviewing each step, then synthesizing root cause.\n")
        for s in steps:
            what = f"Step {s.step_index}: [bold]{s.short_name}[/bold] — status={s.status}, tag={s.tag}, latency={s.latency_ms/1000:.2f}s"
            if s.exception:
                what += ", [red]exception present[/red]"
            console.print(f"  [dim]Reviewing[/dim] {what}")
            node_data = dict(g.nodes[s.node_id])
            try:
                review_text = review_step(llm, s, node_data)
                step_reviews.append((s.step_index, s.short_name, review_text))
                console.print(f"    [green]{review_text}[/green]")
            except Exception as e:
                console.print(f"    [red]Review failed:[/red] {e}")
                step_reviews.append((s.step_index, s.short_name, f"(Review failed: {e})"))
            console.print()
        console.print("[dim]Synthesizing root cause from step reviews...[/dim]\n")
        try:
            verdict = get_root_cause_verdict(llm, step_reviews)
            console.print(Panel(verdict, title="[bold]Verdict[/bold]", border_style="yellow"))
        except Exception as e:
            console.print(f"[red]Verdict failed:[/red] {e}")
    else:
        # ── Rule-based: hypothesis generation and convergence ──
        console.print("[bold]Hypothesis Generation[/bold]:\n")
        for i, s in enumerate(steps, start=1):
            letter = chr(ord("A") + (i - 1)) if i <= 26 else str(i)
            console.print(f"  [bold]Hypothesis {letter}[/bold] (Step {s.step_index}, confidence [cyan]{s.confidence:.2f}[/cyan]):")
            console.print(f"    [dim]Node[/dim] {s.node_id[:24]}...  [dim]op[/dim] {s.short_name}")
            console.print(f"    [dim]{s.status}[/dim]  [dim]tag[/dim] {s.tag}")
            console.print(f"    [yellow]{s.hypothesis}[/yellow]")
            if s.exception:
                console.print(f"    [red]Exception:[/red] {str(s.exception)[:200]}")
            console.print()
        if root_step:
            console.print(
                "[bold]Convergence[/bold]: The Rover finds the [bold yellow]Root Cause Step[/bold yellow] "
                f"where confidence is highest: [bold]Step {root_step.step_index}[/bold] "
                f"([cyan]{root_step.confidence:.2f}[/cyan])."
            )
            console.print(f"  [bold]Op[/bold] {root_step.short_name}")
            console.print(f"  [bold]Hypothesis[/bold] {root_step.hypothesis}")
            if root_step.exception:
                console.print(f"  [red]Exception[/red] {root_step.exception}")
        else:
            console.print("[dim]No single root cause step identified.[/dim]")
    console.print()


@app.command()
def graph(
    call_id: Optional[str] = typer.Argument(None, help="Weave call ID to visualize (defaults to most recent trace)"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Save graph to file (.png, .svg, .html, or .mmd)"),
    view: bool = typer.Option(False, "--view", "-v", help="Open the interactive flowchart in your browser"),
) -> None:
    """Visualize a Weave call trace as a graph. Defaults to the most recent trace."""
    import webbrowser
    import tempfile
    from fr_debug.integrations.weave_client import get_weave_trace, get_latest_call_id
    from fr_debug.analysis.graph_builder import build_graph
    from fr_debug.analysis.rca import find_root_cause
    from fr_debug.analysis.mast import tag_all
    from fr_debug.analysis.scoring import score_nodes

    # Resolve call_id
    resolved_id = call_id
    if not resolved_id:
        console.print(f"[dim]No call ID given — fetching most recent trace from [cyan]{weave_project}[/cyan]...[/dim]")
        resolved_id = get_latest_call_id(weave_project)
        if not resolved_id:
            console.print("[red]No traces found in this project.[/red]")
            raise typer.Exit(code=1)
        console.print(f"[dim]Using call: {resolved_id}[/dim]\n")

    try:
        trace = get_weave_trace(resolved_id, weave_project)
    except Exception as exc:
        console.print(f"[red]Failed to fetch trace:[/red] {exc}")
        raise typer.Exit(code=1)

    try:
        g = build_graph(trace)
    except Exception as exc:
        console.print(f"[red]Failed to build graph from trace:[/red] {exc}")
        raise typer.Exit(code=1)

    if g.number_of_nodes() == 0:
        console.print("[yellow]Trace has no nodes to visualize.[/yellow]")
        raise typer.Exit(code=1)

    root_cause = find_root_cause(g)
    tags = tag_all(g)
    scores = score_nodes(g, tags)

    # ── Summary Metrics ────────────────────────────────────────────────────────
    from rich.table import Table
    summary = trace.get("summary", {})
    usage = summary.get("usage", {})
    total_tokens = 0
    if isinstance(usage, dict):
        for m_usage in usage.values():
            if isinstance(m_usage, dict):
                total_tokens += m_usage.get("total_tokens", 0)

    weave_meta = summary.get("weave", {}) or {}
    latency_ms = trace.get("latency_ms") or weave_meta.get("latency_ms") or 0.0
    latency_s = float(latency_ms) / 1000.0
    ui_url = trace.get("ui_url")

    table = Table(title="[bold cyan]W&B Weave Trace Summary[/bold cyan]", box=None, show_header=False, padding=(0, 2))
    table.add_row("Call ID", f"[cyan]{resolved_id}[/cyan]")
    table.add_row("Trace Name", f"[bold]{trace.get('op_name', 'unknown').split('/')[-1]}[/bold]")
    table.add_row("Latency", f"{latency_s:.2f}s")
    if total_tokens > 0:
        table.add_row("Total Tokens", f"[bold]{total_tokens}[/bold]")
    if ui_url:
        table.add_row("W&B Weave UI", f"[blue underline]{ui_url}[/blue underline]")

    console.print(table)
    console.print()

    # ── Terminal graph ─────────────────────────────────────────────────────────
    _render_terminal_graph(g, tags, scores, root_cause)

    # ── File export ────────────────────────────────────────────────────────────
    if output or view:
        import webbrowser
        import tempfile
        from pathlib import Path

        out_path = Path(output) if output else Path(tempfile.mktemp(suffix=".html"))
        suffix = out_path.suffix.lower()

        if suffix == ".html":
            _export_html(g, tags, scores, root_cause, out_path)
        elif suffix in (".png", ".svg", ".pdf"):
            _export_image(g, tags, scores, root_cause, out_path)
        elif suffix in (".mmd", ".mermaid"):
            _export_mermaid(g, tags, scores, root_cause, out_path)
        else:
            console.print(f"[yellow]Unknown extension '{suffix}'. Supported: .html .png .svg .pdf .mmd[/yellow]")
            raise typer.Exit(code=1)

        if output:
            console.print(f"\n[green]Graph saved:[/green] {out_path.resolve()}")
        
        if view:
            if suffix != ".html":
                # If they asked for --view but an image/mermaid, we'll still make a temp HTML to open if possible,
                # but for now let's just assume we open the HTML we just made.
                if suffix in (".png", ".svg", ".pdf"):
                    console.print(f"[dim]Opening image: {out_path}[/dim]")
                else:
                    console.print(f"[yellow]--view only works with .html or image files.[/yellow]")
            webbrowser.open(f"file://{out_path.resolve()}")


# ── Graph export helpers ───────────────────────────────────────────────────────

_STATUS_HEX = {"error": "#e74c3c", "ok": "#2ecc71", "root_cause": "#ff6b00"}


def _export_mermaid(g, tags: dict, scores: dict, root_cause: str | None, path: Path) -> None:
    """Export to Mermaid.js TD flowchart format."""
    lines = ["graph TD"]
    
    # Define styles
    lines.append("    classDef ok fill:#2ecc71,stroke:#333,stroke-width:2px,color:#fff")
    lines.append("    classDef error fill:#e74c3c,stroke:#333,stroke-width:2px,color:#fff")
    lines.append("    classDef root fill:#ff6b00,stroke:#333,stroke-width:4px,color:#fff,font-weight:bold")

    for nid in g.nodes:
        data = g.nodes[nid]
        op = data.get("op_name", nid).split(".")[-1]
        status = data.get("status", "ok")
        
        # Determine class
        cls = "ok"
        if status == "error":
            cls = "error"
        if nid == root_cause:
            cls = "root"
            
        # Node label with tokens and latency
        latency = data.get("latency_ms", 0.0) / 1000.0
        summary = data.get("summary", {})
        usage = summary.get("usage", {})
        total_tokens = 0
        if isinstance(usage, dict):
            for m_usage in usage.values():
                if isinstance(m_usage, dict):
                    total_tokens += m_usage.get("total_tokens", 0)

        label = f'"{op}<br/>({latency:.2f}s, {total_tokens} tokens)"'
        lines.append(f"    {nid}[{label}]")
        lines.append(f"    class {nid} {cls}")

    for src, dst in g.edges:
        lines.append(f"    {src} --> {dst}")

    path.write_text("\n".join(lines))


def _render_terminal_graph(g, tags: dict, scores: dict, root_cause: str | None) -> None:
    import networkx as nx
    from rich.panel import Panel
    from rich.text import Text
    from rich.tree import Tree

    # 1. Quick stats check - helps debugging if nothing shows up
    console.print(f"[dim]Building graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges[/dim]")

    def _short_op(nid: str) -> str:
        raw_op = g.nodes[nid].get("op_name", nid)
        op = str(raw_op) if raw_op is not None else str(nid)
        if "/" in op:
            op = op.split("/op/")[-1] if "/op/" in op else op.split("/")[-1]
        return op.split(":")[0]

    def _node_color(nid: str) -> str:
        if nid == root_cause:
            return "yellow"
        return "red" if g.nodes[nid].get("status", "ok") == "error" else "green"

    def _label(nid: str) -> Panel:
        data = g.nodes[nid]
        status = str(data.get("status", "ok"))
        latency = float(data.get("latency_ms", 0.0) or 0.0)
        tag = tags.get(nid, "OK")
        color = _node_color(nid)

        # Extract metrics (tokens) from summary
        summary = data.get("summary", {})
        usage = summary.get("usage", {})
        total_tokens = 0
        if isinstance(usage, dict):
            for m_usage in usage.values():
                if isinstance(m_usage, dict):
                    total_tokens += m_usage.get("total_tokens", 0)

        text = Text()
        text.append(_short_op(nid), style=f"bold {color}")
        text.append(f"\n[{status}]", style="dim")
        text.append(f" {latency/1000:.2f}s", style="dim")
        if total_tokens > 0:
            text.append(f"\n{total_tokens} tokens", style="cyan")
        if tag != "OK":
            text.append(f"\ntag={tag}", style="yellow dim")
        
        return Panel(text, border_style=color, padding=(0, 1), expand=False)

    def _add_children(branch: Tree, nid: str, path: set[str]) -> None:
        children = sorted(g.successors(nid), key=_short_op)
        for child in children:
            if child in path:
                loop_text = Text("↺ loop -> ", style="magenta")
                loop_text.append(_short_op(child), style="bold magenta")
                branch.add(loop_text)
                continue
            child_branch = branch.add(_label(child))
            _add_children(child_branch, child, path | {child})

    # 2. Robust Root Finding
    # Standard: find nodes with no incoming edges
    roots = [nid for nid, deg in g.in_degree() if deg == 0]
    
    # Fallback 1: If it's a cycle (no start), pick the first node
    if not roots and g.number_of_nodes() > 0:
        roots = [next(iter(g.nodes))]

    if len(roots) > 1:
        console.print(f"[dim]Disconnected components: {len(roots)} roots[/dim]")

    # 3. Render
    if not roots:
        console.print("[yellow]Warning: Graph is empty or invalid.[/yellow]")
    
    for idx, root in enumerate(sorted(roots, key=_short_op), start=1):
        tree = Tree(_label(root), guide_style="dim")
        _add_children(tree, root, {root})
        console.print(tree)
        if idx < len(roots):
            console.print()

    console.print()
    console.print("[green]●[/green] ok  [red]●[/red] error  [yellow]●[/yellow] root cause")

def _node_hex(nid: str, g, root_cause: str | None) -> str:
    if nid == root_cause:
        return _STATUS_HEX["root_cause"]
    return _STATUS_HEX.get(g.nodes[nid].get("status", "ok"), "#95a5a6")


def _export_html(g, tags: dict, scores: dict, root_cause: str | None, path: Path) -> None:
    try:
        from pyvis.network import Network  # type: ignore[import]
    except ImportError:
        console.print("[red]pyvis is required for HTML export:[/red] pip install pyvis")
        raise typer.Exit(code=1)

    net = Network(height="750px", width="100%", directed=True, notebook=False)
    net.set_options('{"layout":{"hierarchical":{"enabled":true,"direction":"UD"}}}')

    for nid in g.nodes:
        data = g.nodes[nid]
        op = data.get("op_name", nid)
        latency = data.get("latency_ms", 0.0)
        tag = tags.get(nid, "OK")
        score = scores.get(nid, 0.0)
        color = _node_hex(nid, g, root_cause)

        summary = data.get("summary", {})
        usage = summary.get("usage", {})
        total_tokens = 0
        if isinstance(usage, dict):
            for m_usage in usage.values():
                if isinstance(m_usage, dict):
                    total_tokens += m_usage.get("total_tokens", 0)

        title = f"id: {nid}<br>op: {op}<br>{latency/1000:.2f}s<br>tokens: {total_tokens}<br>tag: {tag}<br>score: {score:.2f}"
        net.add_node(nid, label=op.split(".")[-1], title=title, color=color)

    for src, dst in g.edges:
        net.add_edge(src, dst)

    net.save_graph(str(path))


def _export_image(g, tags: dict, scores: dict, root_cause: str | None, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore[import]
        import networkx as nx
    except ImportError:
        console.print("[red]matplotlib is required for image export:[/red] pip install matplotlib")
        raise typer.Exit(code=1)

    try:
        pos = nx.nx_agraph.graphviz_layout(g, prog="dot")
    except Exception:
        pos = nx.spring_layout(g, seed=42)

    colors = [_node_hex(n, g, root_cause) for n in g.nodes]
    labels = {n: g.nodes[n].get("op_name", n).split(".")[-1] for n in g.nodes}

    fig, ax = plt.subplots(figsize=(14, 8))
    nx.draw(g, pos, labels=labels, node_color=colors, node_size=1800,
            font_size=8, arrows=True, arrowsize=15, edge_color="#888", ax=ax)
    ax.set_title("Weave call graph  |  green=ok  red=error  orange=root cause", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(path), dpi=150)
    plt.close(fig)


@app.command()
def diff(
    pass_call_id: str = typer.Argument(..., help="Call ID for the passing run"),
    fail_call_id: str = typer.Argument(..., help="Call ID for the failing run"),
    weave_project: str = typer.Option(DEFAULT_WEAVE_PROJECT, "--weave-project", help="W&B Weave project"),
) -> None:
    """Diff a passing and failing Weave call to find the first diverging node."""
    from fr_debug.analysis.diff_engine import diff_calls
    from fr_debug.integrations.weave_client import get_weave_trace

    console.print(f"[bold]Fetching pass trace[/bold] {pass_call_id}...")
    pass_trace = get_weave_trace(pass_call_id, weave_project)

    console.print(f"[bold]Fetching fail trace[/bold] {fail_call_id}...")
    fail_trace = get_weave_trace(fail_call_id, weave_project)

    result = diff_calls(pass_trace, fail_trace)

    if result["first_diverging_node"] is None:
        console.print("[green]No diverging nodes found — traces appear identical in structure.[/green]")
        return

    console.print("\n[bold red]First Diverging Node:[/bold red]")
    console.print(f"  call_id    : {result['first_diverging_node']}")
    console.print(f"  op_name    : {result['op_name']}")
    console.print(f"  pass_status: {result['pass_status']}")
    console.print(f"  fail_status: {result['fail_status']}")


def main() -> None:
    app()
