"""Scan a project directory for agent entry-point callables."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

# Function names that look like agent entry points
AGENT_FUNC_NAMES = {
    "run_agent", "run", "invoke", "execute", "chat", "call",
    "arun", "ainvoke", "aexecute",
}

# Imports that signal a file is likely agent-related
AGENT_IMPORTS = {
    "langgraph", "langchain", "langchain_core", "langchain_openai",
    "langchain_community", "openai", "anthropic",
}

# Directories to skip during scan
SKIP_DIRS = {
    ".git", ".conda", ".venv", "venv", "env", "__pycache__", ".mypy_cache",
    ".ruff_cache", ".nox", ".tox",
    "node_modules", ".pytest_cache", "dist", "build", ".eggs",
    "site-packages", "fr_debug", "fr-debug",
}


@dataclass
class AgentCandidate:
    file_path: Path
    module_path: str   # dotted module path relative to project root
    func_name: str
    is_agent_import: bool  # True if file imports a known agent framework

    @property
    def display_name(self) -> str:
        return f"{self.module_path}:{self.func_name}"

    def load(self):
        """Import the module and return the callable."""
        spec = importlib.util.spec_from_file_location(self.module_path, self.file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[self.module_path] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, self.func_name)


def _file_to_module(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return str(rel).replace("/", ".").replace("\\", ".")


def _has_agent_import(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                names = [node.module or ""]
            for name in names:
                if any(name == pkg or name.startswith(pkg + ".") for pkg in AGENT_IMPORTS):
                    return True
    return False


def _find_agent_funcs(tree: ast.Module) -> list[str]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in AGENT_FUNC_NAMES:
            found.append(node.name)
    return found


def scan(root: Path | None = None) -> list[AgentCandidate]:
    """Scan *root* (defaults to cwd) for agent entry-point callables."""
    if root is None:
        root = Path.cwd()

    candidates: list[AgentCandidate] = []

    for py_file in root.rglob("*.py"):
        # Skip unwanted directories
        if any(part in SKIP_DIRS for part in py_file.parts):
            continue
        if any(part.startswith(".") for part in py_file.relative_to(root).parts):
            continue
        try:
            source = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(py_file))
        except SyntaxError:
            continue

        agent_import = _has_agent_import(tree)
        funcs = _find_agent_funcs(tree)

        for func in funcs:
            candidates.append(
                AgentCandidate(
                    file_path=py_file,
                    module_path=_file_to_module(py_file, root),
                    func_name=func,
                    is_agent_import=agent_import,
                )
            )

    # Sort: files with agent framework imports first, then alphabetically
    candidates.sort(key=lambda c: (not c.is_agent_import, c.display_name))
    return candidates
