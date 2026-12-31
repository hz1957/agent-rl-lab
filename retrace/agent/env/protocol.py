"""Narrow in-process protocol between agent harness and retro environment."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass(frozen=True)
class RetroTask:
    """One retrosynthesis task given to the environment."""

    smiles: str
    task_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSchema:
    """LLM-facing tool definition owned by the environment."""

    name: str
    description: str
    parameters: dict[str, Any]

    @classmethod
    def from_tool(cls, tool: Any) -> "ToolSchema":
        return cls(
            name=tool.name,
            description=getattr(tool, "description", ""),
            parameters=getattr(tool, "parameters", {}),
        )

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


@dataclass
class Observation:
    """Result of ``reset(task)``."""

    task: RetroTask
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    termination_recommended: bool = False


@dataclass
class ToolResult:
    """Result of one environment tool call."""

    content: str
    status: Literal["ok", "error", "budget_exhausted"] = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
    termination_recommended: bool = False


@dataclass
class RouteSubmission:
    """Candidate routes for the current task.

    Each route is an ordered list of reaction-step dicts
    (``{"reactants": [...], "product": "..."}``).
    """

    smiles: str
    routes: list[list[dict[str, Any]]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    """Environment score for a route submission."""

    total_score: float | None = None
    components: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RetroEnv(Protocol):
    """Stable boundary shared by in-process, HTTP and MCP transports."""

    def reset(self, task: RetroTask) -> Observation: ...

    def tools(self) -> list[ToolSchema]: ...

    def call(self, name: str, args: dict[str, Any]) -> ToolResult: ...

    def submit(self, routes: RouteSubmission) -> Score: ...

    def close(self) -> None: ...
