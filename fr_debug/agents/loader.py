from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Callable

import typer

from fr_debug.agents.scanner import scan
from fr_debug.common.settings import console


AgentCallable = Callable[..., Any]
WeaveInitCallable = Callable[..., bool]


def _fallback_agent() -> tuple[AgentCallable, WeaveInitCallable]:
    from create_react_agent import run_agent, init_weave_tracing

    return run_agent, init_weave_tracing


def _load_from_spec(agent_spec: str) -> tuple[AgentCallable, None]:
    if ":" not in agent_spec:
        raise typer.BadParameter(
            f"--agent must be in 'module.path:function_name' format, got: {agent_spec}"
        )
    module_path, func_name = agent_spec.rsplit(":", 1)
    mod = importlib.import_module(module_path)
    return getattr(mod, func_name), None


def load_agent_func(agent_spec: str | None) -> tuple[AgentCallable, WeaveInitCallable | None]:
    """Resolve the runnable agent callable and optional weave init callable."""
    if agent_spec:
        return _load_from_spec(agent_spec)

    candidates = scan(Path.cwd())
    if not candidates:
        console.print("[dim]No agent candidates found — falling back to create_react_agent.[/dim]")
        return _fallback_agent()

    if len(candidates) == 1:
        candidate = candidates[0]
        console.print(f"[dim]Found agent: {candidate.display_name}[/dim]")
        return candidate.load(), None

    preferred = [candidate for candidate in candidates if candidate.is_agent_import]
    if len(preferred) == 1:
        selected = preferred[0]
        console.print(f"[dim]Auto-selected agent: {selected.display_name}[/dim]")
        return selected.load(), None

    if not sys.stdin.isatty():
        selected = candidates[0]
        console.print(
            f"[dim]Non-interactive mode: auto-selected {selected.display_name}.[/dim]"
        )
        return selected.load(), None

    console.print("\n[bold]Found multiple agent candidates:[/bold]")
    for idx, candidate in enumerate(candidates, start=1):
        marker = "[green]*[/green]" if candidate.is_agent_import else " "
        console.print(
            f"  {marker} [cyan]{idx}[/cyan]  {candidate.display_name}  [dim]({candidate.file_path})[/dim]"
        )

    choice = typer.prompt(
        "Select agent number (or 0 to use create_react_agent fallback)",
        default="1",
    )
    try:
        selected_idx = int(choice)
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid selection: {choice}") from exc

    if selected_idx == 0:
        return _fallback_agent()

    if not (1 <= selected_idx <= len(candidates)):
        raise typer.BadParameter(f"Selection out of range: {selected_idx}")

    selected = candidates[selected_idx - 1]
    console.print(f"[dim]Using: {selected.display_name}[/dim]")
    return selected.load(), None
