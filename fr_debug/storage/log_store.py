from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fr_debug.common.settings import ROOT_DIR


def logs_dir() -> Path:
    return ROOT_DIR / "logs"


def iter_log_files() -> list[Path]:
    log_dir = logs_dir()
    if not log_dir.exists():
        return []
    return sorted(log_dir.glob("events_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"event": "parse_error", "payload": {"raw": line}})
    return rows


def format_payload(payload: Any, max_chars: int) -> str:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
