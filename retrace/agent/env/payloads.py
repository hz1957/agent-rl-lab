"""Shared structured parsing for tool result payloads."""
from __future__ import annotations

import json
from typing import Any


_METADATA_KEYS = (
    "buyable",
    "route_count",
    "budget_remaining",
    "violations",
    "termination_recommended",
)


def decode_tool_content(content: Any) -> tuple[str, dict[str, Any] | None]:
    text = content if isinstance(content, str) else json.dumps(content)
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text, None
    return text, payload if isinstance(payload, dict) else None


def parse_tool_result(content: Any, tool_name: str | None = None) -> dict[str, Any]:
    """Project an arbitrary tool payload into protocol-level metadata.

    This is intentionally based on payload shape, never on the tool name, so
    agent code can react to structured results without hard-coding tool
    identities.
    """
    text, payload = decode_tool_content(content)
    metadata: dict[str, Any] = {}
    if tool_name:
        metadata["tool"] = tool_name
    status = "ok"
    termination = False
    error: str | None = None

    if payload is not None:
        for key in _METADATA_KEYS:
            if key in payload:
                metadata[key] = payload[key]
        if "_result_id" in payload:
            metadata["result_id"] = payload["_result_id"]
        elif "result_id" in payload:
            metadata["result_id"] = payload["result_id"]
        rows = payload.get("results")
        if isinstance(rows, list):
            buyability_rows = [
                row for row in rows
                if isinstance(row, dict) and "buyable" in row
            ]
            if buyability_rows:
                metadata["buyability_rows"] = buyability_rows
        if payload.get("status") == "budget_exhausted":
            status = "budget_exhausted"
        if isinstance(payload.get("error"), str):
            error = payload["error"]
            status = "error"
        elif payload.get("ok") is False and "error" in payload:
            error = str(payload["error"])
            status = "error"
        termination = bool(payload.get("termination_recommended", False))
    elif not text.strip():
        status = "error"
        error = f"Tool {tool_name or '?'} returned empty output"

    if error is not None:
        metadata["error"] = error
    return {
        "content": text,
        "status": status,
        "metadata": metadata,
        "termination_recommended": termination,
    }
