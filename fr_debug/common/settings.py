from pathlib import Path

from rich.console import Console


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_THREAD_ID = "multi_tool_thread"
DEFAULT_WEAVE_PROJECT = Path.cwd().name
console = Console()

