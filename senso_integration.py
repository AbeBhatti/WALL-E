"""
Senso integration for Yutori research monitoring.
Uploads research results to Senso, indexes them, and queries for relevant guidance
before the self-healing agent rewrites code — ensures the agent follows Yutori's instructions.
Based on test.py flow: apiv2.senso.ai, upload → poll → search.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SENSO_BASE = "https://apiv2.senso.ai/api/v1"
SENSO_POLL_TIMEOUT_SEC = 60
SENSO_POLL_INTERVAL_SEC = 2
RESEARCH_RESULTS_FILE = Path("research_results.txt")


def _get_senso_key() -> str | None:
    """Senso key from SENSO_KEY or SENSO_API_KEY."""
    key = os.environ.get("SENSO_KEY") or os.environ.get("SENSO_API_KEY")
    return (key or "").strip() or None


def save_research_to_file(text: str, path: Path | None = None) -> Path:
    """Save Yutori research to a local file. Returns the path."""
    p = path or RESEARCH_RESULTS_FILE
    p.write_text(text, encoding="utf-8")
    return p


def senso_upload_and_wait(file_path: Path) -> str | None:
    """
    Upload file to Senso, poll until processed. Returns content_id if successful.
    Returns None if key missing, upload fails, or timeout.
    """
    key = _get_senso_key()
    if not key:
        return None

    try:
        import requests
    except ImportError:
        print("    [SENSO] requests not installed")
        return None

    headers = {"X-API-Key": key, "Content-Type": "application/json"}
    file_bytes = file_path.read_bytes()

    # Step 1: Request upload URL
    resp = requests.post(
        f"{SENSO_BASE}/org/ingestion/upload",
        headers=headers,
        json={
            "files": [{
                "filename": file_path.name,
                "file_size_bytes": len(file_bytes),
                "content_type": "text/plain",
                "content_hash_md5": hashlib.md5(file_bytes).hexdigest(),
            }]
        },
        timeout=30,
    )
    if resp.status_code != 200:
        print(f"    [SENSO] Upload failed ({resp.status_code})")
        return None

    try:
        result = resp.json()["results"][0]
        content_id = result["content_id"]
        upload_url = result["upload_url"]
    except (KeyError, IndexError):
        print("    [SENSO] Invalid upload response")
        return None

    # Step 2: Upload to S3
    upload_resp = requests.put(upload_url, data=file_bytes, timeout=30)
    if upload_resp.status_code not in (200, 204):
        print(f"    [SENSO] Upload failed ({upload_resp.status_code})")
        return None

    # Step 3: Poll until processed
    deadline = time.monotonic() + SENSO_POLL_TIMEOUT_SEC
    while time.monotonic() < deadline:
        item = requests.get(f"{SENSO_BASE}/org/content/{content_id}", headers=headers, timeout=15)
        if item.status_code != 200:
            time.sleep(SENSO_POLL_INTERVAL_SEC)
            continue
        status = item.json().get("processing_status", "")
        if status == "complete":
            return content_id
        if status == "failed":
            print("    [SENSO] Processing failed")
            return None
        time.sleep(SENSO_POLL_INTERVAL_SEC)

    print(f"    [SENSO] Indexing timed out")
    return None


def senso_search(query: str, max_results: int = 5) -> str | None:
    """
    Search Senso knowledge base. Returns combined answer + relevant chunks, or None.
    """
    key = _get_senso_key()
    if not key:
        return None

    try:
        import requests
    except ImportError:
        return None

    headers = {"X-API-Key": key, "Content-Type": "application/json"}
    resp = requests.post(
        f"{SENSO_BASE}/org/search",
        headers=headers,
        json={"query": query, "max_results": max_results},
        timeout=15,
    )
    if resp.status_code != 200:
        return None

    data = resp.json()
    parts = []
    if data.get("answer"):
        parts.append(data["answer"])
    for r in data.get("results", []):
        chunk = r.get("chunk_text", "")
        if chunk:
            parts.append(chunk)
    return "\n\n".join(parts) if parts else None


def senso_monitor_research(
    research_text: str,
    fix_reasoning: str,
    failed_examples: list[dict],
) -> str | None:
    """
    Save Yutori research to file, upload to Senso, then search with fix context
    to get curated guidance for the self-healing agent. Returns combined guidance or None.
    """
    if not research_text or not research_text.strip():
        return None

    key = _get_senso_key()
    if not key:
        save_research_to_file(research_text)
        return research_text[:4000]  # Fallback: use raw research

    # Save to file
    save_research_to_file(research_text)
    print(f"    [SENSO] Saved research ({len(research_text)} chars)")

    # Upload and index
    print("    [SENSO] Uploading to Senso and waiting for indexing...")
    content_id = senso_upload_and_wait(RESEARCH_RESULTS_FILE)
    if not content_id:
        print("    [SENSO] Indexing failed — using raw research")
        return research_text[:4000]

    print("    [SENSO] Querying for curated guidance")

    # Build search query from fix context
    query_parts = [fix_reasoning]
    for ex in failed_examples[:3]:
        sc = ex.get("scenario", {})
        correct = sc.get("correct_answer", "")
        raw = ex.get("model_response", "")[:80]
        if correct and raw:
            query_parts.append(f"Expected {correct}, got: {raw}")

    query = (
        "What are the key Python best practices for fuzzy string matching and answer validation "
        "based on these failures? "
        + " ".join(query_parts[:2])
    )

    guidance = senso_search(query, max_results=5)
    if guidance:
        return f"YUTORI RESEARCH (curated by Senso):\n{guidance}"
    return research_text[:4000]
