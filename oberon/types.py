# oberon/types.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


class ActionResult(TypedDict, total=False):
    """Kernel executes Agent's next_action and returns this result."""
    success: bool
    output: Any
    error: str | None
    artifacts: dict[str, bytes] | None   # from ToolResult
    files: dict[str, bytes] | None       # from SandboxResult


class Observation(TypedDict, total=False):
    task: str | None
    sub_results: list[dict] | None
    action_result: ActionResult | None
    events: list[dict] | None
    error: str | None


class ActionRequest(TypedDict):
    type: str
    name: str
    params: dict


class SubTask(TypedDict, total=False):
    agent_type: str
    task: str
    allowed_tools: list[str]
    depth: int
    memory_prefix: str | None      # None = Kernel auto-generates


class AgentResult(TypedDict, total=False):
    done: bool
    output: Any
    thought: str | None
    next_action: ActionRequest | None
    sub_tasks: list[SubTask] | None


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int
    files: dict[str, bytes] = field(default_factory=dict)


@dataclass
class ToolResult:
    output: Any
    error: str | None = None
    artifacts: dict[str, bytes] | None = None


class MemorySearchResult(TypedDict):
    key: str
    value: Any
    score: float
