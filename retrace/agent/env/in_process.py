"""In-process implementation of the ``RetroEnv`` protocol."""
from __future__ import annotations

import json
from typing import Any

from env.payloads import decode_tool_content, parse_tool_result
from env.protocol import (
    Observation,
    RetroTask,
    RouteSubmission,
    Score,
    ToolResult,
    ToolSchema,
)


class InProcessRetroEnv:
    """Thin adapter over an ``EnvRuntime``'s environment-scoped tool registry."""

    def __init__(self, runtime: Any):
        self._runtime = runtime
        self._closed = False
        self.current_task: RetroTask | None = None

    @property
    def registry(self):
        return self._runtime.tools

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RetroEnv is closed")

    def reset(self, task: RetroTask) -> Observation:
        self._ensure_open()
        if not task.smiles:
            raise ValueError("RetroTask.smiles must be non-empty")
        self.current_task = task
        return Observation(
            task=task,
            message=f"Episode reset for target {task.smiles}",
        )

    def tools(self) -> list[ToolSchema]:
        self._ensure_open()
        return [
            ToolSchema.from_tool(tool)
            for tool in self.registry._resolved_tools().values()
            if not tool.name.startswith("_")
        ]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        self._ensure_open()
        tool = self.registry.get(name)
        if tool is None:
            message = f"Unknown tool: {name}"
            return ToolResult(
                content=json.dumps({"error": message}),
                status="error",
                metadata={"error": message, "tool": name},
            )
        try:
            raw = tool.execute(**dict(args or {}))
        except Exception as exc:
            return ToolResult(
                content=json.dumps({"error": str(exc)}),
                status="error",
                metadata={"error": str(exc), "tool": name},
            )

        parsed = parse_tool_result(raw, tool_name=name)
        return ToolResult(
            content=parsed["content"],
            status=parsed["status"],
            metadata=parsed["metadata"],
            termination_recommended=parsed["termination_recommended"],
        )

    def submit(self, routes: RouteSubmission) -> Score:
        self._ensure_open()
        if not routes.routes:
            raise ValueError("RouteSubmission must contain at least one route")
        scorer = self.registry.get("score_route")
        if scorer is None:
            raise RuntimeError("Environment has no score_route tool registered")

        best_score: float | None = None
        best_payload: dict[str, Any] = {}
        all_scores: list[float | None] = []
        for index, route in enumerate(routes.routes):
            try:
                raw = scorer.execute(
                    smiles=routes.smiles,
                    route_steps=json.dumps(route),
                )
            except Exception as exc:
                raise RuntimeError(f"Route scoring failed: {exc}") from exc
            _, payload = decode_tool_content(raw)
            if payload is None:
                raise RuntimeError(f"score_route returned non-JSON output for route {index}")
            if "error" in payload:
                raise RuntimeError(f"score_route failed: {payload['error']}")
            value = payload.get("total_score")
            try:
                numeric = float(value) if value is not None else None
            except (TypeError, ValueError):
                numeric = None
            all_scores.append(numeric)
            if numeric is not None and (best_score is None or numeric > best_score):
                best_score = numeric
                best_payload = payload

        return Score(
            total_score=best_score,
            components={
                k: v for k, v in best_payload.items() if k != "total_score"
            },
            metadata={
                "route_index": (
                    all_scores.index(best_score) if best_score is not None else None
                ),
                "route_count": len(all_scores),
                "all_scores": all_scores,
                "tool": "score_route",
            },
        )

    def close(self) -> None:
        self._closed = True
        self.current_task = None
