from __future__ import annotations

_weave_initialized: set[str] = set()


def _serialize(obj, _seen=None):
    """Best-effort serialization of weave objects to plain dicts/strings.
    Uses a recursion guard to avoid infinite loops on circular refs (e.g. LangChain messages)."""
    if _seen is None:
        _seen = set()
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    # Guard against circular references
    obj_id = id(obj)
    if obj_id in _seen:
        return "[cyclic]"
    if isinstance(obj, dict):
        _seen.add(obj_id)
        try:
            return {k: _serialize(v, _seen) for k, v in obj.items()}
        finally:
            _seen.discard(obj_id)
    if isinstance(obj, (list, tuple)):
        _seen.add(obj_id)
        try:
            return [_serialize(v, _seen) for v in obj]
        finally:
            _seen.discard(obj_id)
    # Try dict-like weave objects (avoid diving into complex SDK objects)
    try:
        _seen.add(obj_id)
        result = {k: _serialize(v, _seen) for k, v in vars(obj).items()}
        return result
    except (TypeError, RecursionError):
        return str(obj)[:500]
    finally:
        _seen.discard(obj_id)


def _call_to_dict(call) -> dict:
    children = []
    try:
        for child in call.children():
            children.append(_call_to_dict(child))
    except Exception:
        pass

    return {
        "id": getattr(call, "id", None),
        "op_name": getattr(call, "op_name", ""),
        "inputs": _serialize(getattr(call, "inputs", {})),
        "output": _serialize(getattr(call, "output", None)),
        "summary": _serialize(getattr(call, "summary", {})),
        "started_at": getattr(call, "started_at", None),
        "ended_at": getattr(call, "ended_at", None),
        "exception": getattr(call, "exception", None),
        "ui_url": getattr(call, "ui_url", None),
        "children": children,
    }


def get_session_metrics(started_after, started_before, project: str) -> dict | None:
    """
    Find the Weave root call that overlaps a log session's time window and
    return its summary metrics (tokens, latency, status).

    started_after / started_before are datetime objects (timezone-aware).
    Returns None if no matching call is found.
    """
    import weave
    from weave.trace_server.trace_server_interface import CallsFilter

    # Always call init; Weave is idempotent about re-init within a process
    wc = weave.init(project)
    _weave_initialized.add(project)

    calls = list(wc.get_calls(filter=CallsFilter(trace_roots_only=True), limit=100))

    # Find the call whose started_at falls within the log session window
    matched = None
    for call in calls:
        ts = call.started_at
        if ts is None:
            continue
        if started_after <= ts <= started_before:
            matched = call
            break

    if matched is None:
        return None

    summary = matched.summary or {}
    usage = dict(summary.get("usage", {}))
    weave_meta = dict(summary.get("weave", {}))

    # Flatten token counts across all models
    total_prompt = total_completion = total_tokens = 0
    for model_usage in usage.values():
        total_prompt += model_usage.get("prompt_tokens", 0)
        total_completion += model_usage.get("completion_tokens", 0)
        total_tokens += model_usage.get("total_tokens", 0)

    status_counts = dict(summary.get("status_counts", {}))
    error_count = sum(v for k, v in status_counts.items() if "error" in str(k).lower())

    return {
        "call_id": matched.id,
        "trace_name": weave_meta.get("trace_name", matched.op_name.split("/")[-1].split(":")[0]),
        "latency_ms": weave_meta.get("latency_ms"),
        "status": str(weave_meta.get("status", "unknown")),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "error_count": error_count,
        "ui_url": getattr(matched, "ui_url", None),
    }


def get_latest_call_id(project: str) -> str | None:
    """Return the call ID of the most recent root trace in the project."""
    import weave
    from weave.trace_server.trace_server_interface import CallsFilter

    wc = weave.init(project)
    _weave_initialized.add(project)

    from weave.trace_server.trace_server_interface import SortBy

    calls = list(wc.get_calls(
        filter=CallsFilter(trace_roots_only=True),
        limit=1,
        sort_by=[SortBy(field="started_at", direction="desc")],
    ))
    return calls[0].id if calls else None


def get_weave_trace(call_id: str, project: str) -> dict:
    """Fetch a Weave call tree by call_id and return a nested dict."""
    import weave

    # Always re-use (or create) the same client so .children() calls work
    wc = weave.init(project)
    _weave_initialized.add(project)

    call = wc.get_call(call_id)
    if call is None:
        raise ValueError(f"Call {call_id} not found in project {project}")
    return _call_to_dict(call)
