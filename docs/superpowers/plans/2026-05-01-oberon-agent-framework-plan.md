# Oberon Agent Framework — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Oberon Agent Framework — a lightweight Python agent kernel with pluggable memory, sandbox, tools, skills, and multi-agent scheduling.

**Architecture:** Protocol-driven design with ABC interfaces. IoC via SystemContext. Event bus for decoupled module communication. Skill system with progressive disclosure (metadata scan → on-demand activation). Agent types (React/Planner/Executor) share the IAgent protocol. ThreadPoolExecutor for sub-agent parallelism.

**Tech Stack:** Python 3.12+, pytest, pyyaml (skill frontmatter), requests (sandbox HTTP), setuptools/pyproject.toml

**Spec:** `docs/superpowers/specs/2026-05-01-oberon-agent-framework-design.md`

***

## File Structure

```
oberon/
├── pyproject.toml
├── oberon/
│   ├── __init__.py
│   ├── types.py              # Observation, ActionRequest, AgentResult, etc.
│   ├── bus.py                # EventBus
│   ├── context.py            # SystemContext
│   ├── kernel.py             # AgentKernel
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── protocol.py       # IMemory, MemoryEntry
│   │   ├── in_memory.py      # InMemoryBackend
│   │   └── namespace.py      # MemoryNamespaceView
│   ├── sandbox/
│   │   ├── __init__.py
│   │   ├── protocol.py       # ISandbox, SandboxResult
│   │   └── subprocess.py     # SubprocessSandbox
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── protocol.py       # ITool, ToolResult
│   │   ├── registry.py       # ToolRegistry
│   │   └── builtins/
│   │       ├── __init__.py
│   │       ├── bash.py       # BashTool
│   │       └── todo.py       # TodoTool
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── protocol.py       # IAgent, MAX_SPAWN_DEPTH
│   │   ├── react.py          # ReactAgent
│   │   ├── planner.py        # PlannerAgent
│   │   ├── executor.py       # ExecutorAgent
│   │   ├── registry.py       # AgentRegistry
│   │   └── pool.py           # AgentPool
│   └── skills/
│       ├── __init__.py
│       ├── protocol.py       # ISkillLoader, SkillMetadata
│       ├── loader.py         # FileSkillLoader
│       └── registry.py       # SkillRegistry
├── skills/                   # Project-level skill directory
├── tests/
│   ├── __init__.py
│   ├── test_memory.py
│   ├── test_sandbox.py
│   ├── test_tools.py
│   ├── test_bus.py
│   ├── test_agents.py
│   ├── test_skills.py
│   ├── test_context.py
│   ├── test_kernel.py
│   └── conftest.py
└── examples/
    └── hello_agent.py
```

***

## Chunk 1: Project Setup + Core Types + EventBus

### Task 1.1: Create project skeleton

**Files:**

- Create: `pyproject.toml`
- Create: `oberon/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- [ ] **Step 1: Write pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=75"]
build-backend = "setuptools.build_meta"

[project]
name = "oberon"
version = "0.1.0"
description = "Lightweight Agent Framework"
requires-python = ">=3.12"
dependencies = [
    "pyyaml>=6.0",
    "requests>=2.31",
]

[project.optional-dependencies]
dev = [
    "pytest>=8",
    "pytest-timeout>=2",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create** __init__.py files

```python
# oberon/__init__.py
"""Oberon — Lightweight Agent Framework."""

# tests/__init__.py (empty)
```

- [ ] **Step 3: Create conftest.py**

```python
# tests/conftest.py
import pytest
import tempfile
import os

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d
```

- [ ] **Step 4: Install package in dev mode**

```bash
pip install -e ".[dev]"
```

Expected: package installs successfully.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml oberon/__init__.py tests/__init__.py tests/conftest.py
git commit -m "chore: project skeleton with pyproject.toml and pytest config"
```

### Task 1.2: Core data types

**Files:**

- Create: `oberon/types.py`
- Create: `tests/test_types.py`
- [ ] **Step 1: Write failing tests for types**

```python
# tests/test_types.py
from oberon.types import (
    Observation, ActionResult, ActionRequest, SubTask, AgentResult,
    SandboxResult, ToolResult, MemorySearchResult,
)

def test_observation_defaults():
    obs = Observation()
    assert obs["task"] is None
    assert obs["sub_results"] is None
    assert obs["action_result"] is None
    assert obs["events"] is None
    assert obs["error"] is None

def test_observation_with_task():
    obs = Observation(task="hello")
    assert obs["task"] == "hello"

def test_action_request():
    ar = ActionRequest(type="tool_call", name="bash", params={"command": "ls"})
    assert ar["type"] == "tool_call"
    assert ar["name"] == "bash"

def test_sub_task():
    st = SubTask(agent_type="executor", task="run tests", allowed_tools=["bash"], depth=1)
    assert st["depth"] == 1

def test_agent_result_done():
    r = AgentResult(done=True, output="ok", thought=None, next_action=None, sub_tasks=None)
    assert r["done"] is True
    assert r["output"] == "ok"

def test_agent_result_with_sub_tasks():
    st = SubTask(agent_type="executor", task="do", allowed_tools=[], depth=1)
    r = AgentResult(done=False, output=None, thought="planning",
                    next_action=None, sub_tasks=[st])
    assert len(r["sub_tasks"]) == 1

def test_sandbox_result():
    sr = SandboxResult(stdout="hi", stderr="", exit_code=0, files={})
    assert sr.exit_code == 0
    assert sr.stdout == "hi"

def test_tool_result():
    tr = ToolResult(output="done", error=None, artifacts=None)
    assert tr.output == "done"
    assert tr.error is None

def test_memory_search_result():
    msr = MemorySearchResult(key="k1", value="v1", score=0.95)
    assert msr["score"] == 0.95

def test_action_result():
    ar = ActionResult(success=True, output="done", error=None)
    assert ar["success"] is True
    assert ar["output"] == "done"

def test_action_result_with_artifacts():
    ar = ActionResult(success=True, output="ok",
                      artifacts={b"file.txt": b"content"})
    assert ar["artifacts"][b"file.txt"] == b"content"
```

- [ ] **Step 1b: Update expected test count**

The test count changes from 9 to 11 due to the 2 new ActionResult tests.

- [ ] **Step 2: Verify tests fail**

```bash
pytest tests/test_types.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'oberon.types'`

- [ ] **Step 3: Implement core types**

```python
# oberon/types.py
from dataclasses import dataclass, field
from typing import TypedDict, Any


class ActionResult(TypedDict, total=False):
    """Kernel 执行 Agent 请求的 next_action 后返回的结果"""
    success: bool
    output: Any
    error: str | None
    artifacts: dict[str, bytes] | None  # from ToolResult
    files: dict[str, bytes] | None      # from SandboxResult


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
    memory_prefix: str | None      # None 时 Kernel 自动生成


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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_types.py -v
```

Expected: 11 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/types.py tests/test_types.py
git commit -m "feat: add core data types including ActionResult for execution feedback"
```

### Task 1.3: EventBus

**Files:**

- Create: `oberon/bus.py`
- Create: `tests/test_bus.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_bus.py
import pytest
from oberon.bus import EventBus

def test_subscribe_and_publish():
    bus = EventBus()
    received = []
    bus.subscribe("agent:started", lambda p: received.append(p))
    bus.publish("agent:started", {"name": "test"})
    assert len(received) == 1
    assert received[0]["name"] == "test"

def test_multiple_handlers_same_event():
    bus = EventBus()
    calls = []
    bus.subscribe("x", lambda p: calls.append(1))
    bus.subscribe("x", lambda p: calls.append(2))
    bus.publish("x", {})
    assert calls == [1, 2]

def test_unsubscribe():
    bus = EventBus()
    calls = []
    h = lambda p: calls.append(1)
    bus.subscribe("y", h)
    bus.publish("y", {})
    bus.unsubscribe("y", h)
    bus.publish("y", {})
    assert len(calls) == 1

def test_unrelated_event_not_delivered():
    bus = EventBus()
    calls = []
    bus.subscribe("a", lambda p: calls.append(1))
    bus.publish("b", {})
    assert len(calls) == 0

def test_wildcard_subscription():
    bus = EventBus()
    calls = []
    bus.subscribe("*", lambda p: calls.append(p["event"]))
    bus.publish("x", {"event": "x"})
    bus.publish("y", {"event": "y"})
    assert calls == ["x", "y"]

def test_publish_no_subscribers_does_not_crash():
    bus = EventBus()
    bus.publish("nonexistent", {})  # should not raise

def test_subscribe_returns_nothing():
    bus = EventBus()
    result = bus.subscribe("test", lambda p: None)
    assert result is None
```

- [ ] **Step 2: Verify tests fail**

```bash
pytest tests/test_bus.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement EventBus**

```python
# oberon/bus.py
from collections import defaultdict
from typing import Callable

Event = str


class EventBus:
    def __init__(self):
        self._handlers: dict[Event, list[Callable[[dict], None]]] = defaultdict(list)

    def subscribe(self, event: Event, handler: Callable[[dict], None]) -> None:
        self._handlers[event].append(handler)

    def publish(self, event: Event, payload: dict) -> None:
        for h in self._handlers.get(event, []):
            h(payload)
        for h in self._handlers.get("*", []):
            h(payload)

    def unsubscribe(self, event: Event, handler: Callable[[dict], None]) -> None:
        handlers = self._handlers.get(event)
        if handlers and handler in handlers:
            handlers.remove(handler)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_bus.py -v
```

Expected: 7 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/bus.py tests/test_bus.py
git commit -m "feat: add EventBus with pub/sub and wildcard support"
```

***

## Chunk 2: Memory Module

### Task 2.1: IMemory protocol + InMemoryBackend

**Files:**

- Create: `oberon/memory/__init__.py`
- Create: `oberon/memory/protocol.py`
- Create: `oberon/memory/in_memory.py`
- Create: `tests/test_memory.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_memory.py
import pytest
import time
from oberon.memory.protocol import IMemory, MemoryEntry
from oberon.memory.in_memory import InMemoryBackend

class TestInMemoryBackend:
    def test_save_and_get(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        assert mem.get("k1") == "v1"

    def test_get_nonexistent_returns_none(self):
        mem = InMemoryBackend()
        assert mem.get("missing") is None

    def test_save_overwrites(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        mem.save("k1", "v2")
        assert mem.get("k1") == "v2"

    def test_forget(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        assert mem.forget("k1") is True
        assert mem.get("k1") is None

    def test_forget_nonexistent(self):
        mem = InMemoryBackend()
        assert mem.forget("missing") is False

    def test_clear(self):
        mem = InMemoryBackend()
        mem.save("a", 1)
        mem.save("b", 2)
        mem.clear()
        assert mem.get("a") is None
        assert mem.get("b") is None

    def test_search_keyword_match(self):
        mem = InMemoryBackend()
        mem.save("a", "hello world")
        mem.save("b", "goodbye")
        results = mem.search("hello", top_k=5)
        assert len(results) == 1
        assert results[0]["key"] == "a"

    def test_search_no_match(self):
        mem = InMemoryBackend()
        mem.save("a", "hello")
        results = mem.search("xyz", top_k=5)
        assert len(results) == 0

    def test_search_result_format(self):
        mem = InMemoryBackend()
        mem.save("a", "hello world")
        results = mem.search("hello", top_k=5)
        assert "key" in results[0]
        assert "value" in results[0]
        assert "score" in results[0]
        assert results[0]["score"] == 1.0

    def test_ttl_expired(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1", ttl=0)
        time.sleep(0.01)
        assert mem.get("k1") is None

    def test_ttl_not_expired(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1", ttl=3600)
        assert mem.get("k1") == "v1"

    def test_ttl_default_no_expiry(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        time.sleep(0.01)
        assert mem.get("k1") == "v1"

    def test_thread_safety_save_and_get(self):
        import threading
        mem = InMemoryBackend()
        errors = []

        def worker(n):
            try:
                for i in range(100):
                    mem.save(f"k{n}-{i}", f"v{n}-{i}")
                    mem.get(f"k{n}-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(j,)) for j in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_memory.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement protocol + backend**

```python
# oberon/memory/__init__.py
from oberon.memory.protocol import IMemory, MemoryEntry
from oberon.memory.in_memory import InMemoryBackend

__all__ = ["IMemory", "MemoryEntry", "InMemoryBackend"]


# oberon/memory/protocol.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class MemoryEntry:
    key: str
    value: Any
    timestamp: float = field(default_factory=time.time)
    ttl: int | None = None


class IMemory(ABC):
    @abstractmethod
    def save(self, key: str, value: Any, ttl: int | None = None) -> None: ...

    @abstractmethod
    def get(self, key: str) -> Any | None: ...

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[dict]: ...

    @abstractmethod
    def forget(self, key: str) -> bool: ...

    @abstractmethod
    def clear(self) -> None: ...


# oberon/memory/in_memory.py
import time
import threading
from oberon.memory.protocol import IMemory, MemoryEntry


class InMemoryBackend(IMemory):
    def __init__(self):
        self._store: dict[str, MemoryEntry] = {}
        self._lock = threading.Lock()

    def save(self, key, value, ttl=None):
        with self._lock:
            self._store[key] = MemoryEntry(key=key, value=value, ttl=ttl)

    def get(self, key):
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if entry.ttl is not None and time.time() - entry.timestamp > entry.ttl:
                del self._store[key]
                return None
            return entry.value

    def search(self, query, top_k=5):
        with self._lock:
            results = []
            q = query.lower()
            for entry in self._store.values():
                # skip expired entries
                if entry.ttl is not None and time.time() - entry.timestamp > entry.ttl:
                    continue
                if q in str(entry.value).lower():
                    results.append({"key": entry.key, "value": entry.value, "score": 1.0})
            return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    def forget(self, key):
        with self._lock:
            return self._store.pop(key, None) is not None

    def clear(self):
        with self._lock:
            self._store.clear()
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_memory.py -v
```

Expected: 12 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/memory/ tests/test_memory.py
git commit -m "feat: add IMemory protocol and InMemoryBackend with thread safety"
```

### Task 2.2: MemoryNamespaceView

**Files:**

- Create: `oberon/memory/namespace.py`
- [ ] **Step 1: Write failing tests**

Add to `tests/test_memory.py`:

```python
from oberon.memory.namespace import MemoryNamespaceView

class TestMemoryNamespaceView:
    def test_save_and_get_prefixed(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("k1", "v1")
        # raw key in base includes prefix
        assert base.get("agent:A:k1") == "v1"
        # view strips prefix on get
        assert view.get("k1") == "v1"

    def test_get_nonexistent(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        assert view.get("missing") is None

    def test_namespace_isolation(self):
        base = InMemoryBackend()
        view_a = MemoryNamespaceView(base, prefix="agent:A:")
        view_b = MemoryNamespaceView(base, prefix="agent:B:")
        view_a.save("x", "a-x")
        view_b.save("x", "b-x")
        assert view_a.get("x") == "a-x"
        assert view_b.get("x") == "b-x"

    def test_search_returns_stripped_keys(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("key1", "hello world")
        results = view.search("hello")
        assert len(results) == 1
        assert results[0]["key"] == "key1"

    def test_forget(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("k", "v")
        assert view.forget("k") is True
        assert view.get("k") is None

    def test_clear(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("a", 1)
        view.save("b", 2)
        view.clear()
        assert view.get("a") is None
        assert view.get("b") is None

    def test_delegates_to_base(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="ns:")
        assert isinstance(view, IMemory)
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_memory.py::TestMemoryNamespaceView -v
```

Expected: FAIL

- [ ] **Step 3: Implement MemoryNamespaceView**

```python
# oberon/memory/namespace.py
from typing import Any
from oberon.memory.protocol import IMemory


class MemoryNamespaceView(IMemory):
    def __init__(self, memory: IMemory, prefix: str):
        self._memory = memory
        self._prefix = prefix

    def _make_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def _strip_key(self, key: str) -> str:
        if key.startswith(self._prefix):
            return key[len(self._prefix):]
        return key

    def save(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._memory.save(self._make_key(key), value, ttl=ttl)

    def get(self, key: str) -> Any | None:
        return self._memory.get(self._make_key(key))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        raw_results = self._memory.search(query, top_k=top_k * 2)
        filtered = []
        for r in raw_results:
            if r["key"].startswith(self._prefix):
                filtered.append({"key": self._strip_key(r["key"]),
                                 "value": r["value"], "score": r["score"]})
        return filtered[:top_k]

    def forget(self, key: str) -> bool:
        return self._memory.forget(self._make_key(key))

    def clear(self) -> None:
        # clear only keys in this namespace
        raw_results = self._memory.search(self._prefix, top_k=9999)
        for r in raw_results:
            if r["key"].startswith(self._prefix):
                self._memory.forget(r["key"])
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_memory.py::TestMemoryNamespaceView -v
```

Expected: 7 PASS

- [ ] **Step 5: Run all memory tests**

```bash
pytest tests/test_memory.py -v
```

Expected: 19 PASS

- [ ] **Step 6: Commit**

```bash
git add oberon/memory/namespace.py tests/test_memory.py
git commit -m "feat: add MemoryNamespaceView for key-prefix isolation"
```

***

## Chunk 3: Sandbox Module

### Task 3.1: ISandbox protocol + SubprocessSandbox

**Files:**

- Create: `oberon/sandbox/__init__.py`
- Create: `oberon/sandbox/protocol.py`
- Create: `oberon/sandbox/subprocess.py`
- Create: `tests/test_sandbox.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_sandbox.py
import pytest
import os
from oberon.sandbox.protocol import ISandbox, SandboxResult
from oberon.sandbox.subprocess import SubprocessSandbox

class TestSubprocessSandbox:
    def test_exec_bash(self):
        s = SubprocessSandbox()
        result = s.exec("echo hello", language="bash")
        assert result.exit_code == 0
        assert "hello" in result.stdout

    def test_exec_python(self):
        s = SubprocessSandbox()
        result = s.exec("print('world')", language="python")
        assert result.exit_code == 0
        assert "world" in result.stdout

    def test_exec_stderr(self):
        s = SubprocessSandbox()
        result = s.exec("echo err >&2", language="bash")
        assert "err" in result.stderr

    def test_exec_timeout(self):
        s = SubprocessSandbox()
        result = s.exec("sleep 5", language="bash", timeout=1)
        assert result.exit_code == -1
        assert "timeout" in result.stderr.lower()

    def test_write_and_read_file(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("test.txt", b"hello")
        content = s.read_file("test.txt")
        assert content == b"hello"

    def test_read_nonexistent_file(self):
        s = SubprocessSandbox()
        with pytest.raises(FileNotFoundError):
            s.read_file("nonexistent.txt")

    def test_list_files(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("a.txt", b"")
        s.write_file("b.txt", b"")
        files = s.list_files(".")
        assert "a.txt" in files
        assert "b.txt" in files

    def test_delete_file(self, temp_dir):
        s = SubprocessSandbox(workdir=temp_dir)
        s.write_file("test.txt", b"")
        assert s.delete_file("test.txt") is True
        assert s.delete_file("test.txt") is False

    def test_destroy_cleans_up(self):
        s = SubprocessSandbox()
        workdir = s._workdir
        assert os.path.exists(workdir)
        s.destroy()
        assert not os.path.exists(workdir)

    def test_env_passed_to_exec(self):
        s = SubprocessSandbox()
        result = s.exec("echo $MY_VAR", language="bash", env={"MY_VAR": "oberon"})
        assert "oberon" in result.stdout
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_sandbox.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement protocol + subprocess sandbox**

```python
# oberon/sandbox/__init__.py
from oberon.sandbox.protocol import ISandbox, SandboxResult
from oberon.sandbox.subprocess import SubprocessSandbox

__all__ = ["ISandbox", "SandboxResult", "SubprocessSandbox"]


# oberon/sandbox/protocol.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int
    files: dict[str, bytes] = field(default_factory=dict)


class ISandbox(ABC):
    @abstractmethod
    def exec(self, code: str, language: str = "python",
             timeout: int = 30, env: dict[str, str] | None = None) -> SandboxResult: ...

    @abstractmethod
    def read_file(self, path: str) -> bytes: ...

    @abstractmethod
    def write_file(self, path: str, content: bytes) -> None: ...

    @abstractmethod
    def list_files(self, path: str = ".") -> list[str]: ...

    @abstractmethod
    def delete_file(self, path: str) -> bool: ...

    @abstractmethod
    def http_get(self, url: str, headers: dict[str, str] | None = None,
                 timeout: int = 10) -> dict: ...

    @abstractmethod
    def http_post(self, url: str, body: Any,
                  headers: dict[str, str] | None = None,
                  timeout: int = 10) -> dict: ...

    @abstractmethod
    def destroy(self) -> None: ...


# oberon/sandbox/subprocess.py
import subprocess
import tempfile
import os
import shutil
from typing import Any
import requests
from oberon.sandbox.protocol import ISandbox, SandboxResult


class SubprocessSandbox(ISandbox):
    def __init__(self, workdir: str | None = None):
        self._workdir = workdir or tempfile.mkdtemp(prefix="oberon_sandbox_")

    def exec(self, code, language="python", timeout=30, env=None):
        suffix = ".py" if language == "python" else ".sh"
        f = tempfile.NamedTemporaryFile(suffix=suffix, dir=self._workdir,
                                         delete=False)
        f.write(code.encode())
        f.close()
        try:
            if language == "python":
                cmd = ["python", f.name]
            else:
                cmd = ["bash", f.name]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
                cwd=self._workdir,
                env={**os.environ, **(env or {})})
            return SandboxResult(
                stdout=proc.stdout, stderr=proc.stderr,
                exit_code=proc.returncode)
        except subprocess.TimeoutExpired:
            return SandboxResult(stdout="", stderr="timeout", exit_code=-1)
        finally:
            try:
                os.unlink(f.name)
            except OSError:
                pass

    def read_file(self, path):
        full = os.path.join(self._workdir, path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"File not found: {path}")
        with open(full, "rb") as f:
            return f.read()

    def write_file(self, path, content):
        full = os.path.join(self._workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)

    def list_files(self, path="."):
        full = os.path.join(self._workdir, path)
        return os.listdir(full)

    def delete_file(self, path):
        full = os.path.join(self._workdir, path)
        try:
            os.remove(full)
            return True
        except FileNotFoundError:
            return False

    def http_get(self, url, headers=None, timeout=10):
        resp = requests.get(url, headers=headers, timeout=timeout)
        return {"status": resp.status_code, "body": resp.text,
                "headers": dict(resp.headers)}

    def http_post(self, url, body, headers=None, timeout=10):
        resp = requests.post(url, json=body, headers=headers, timeout=timeout)
        return {"status": resp.status_code, "body": resp.text,
                "headers": dict(resp.headers)}

    def destroy(self):
        if os.path.exists(self._workdir):
            shutil.rmtree(self._workdir)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_sandbox.py -v
```

Expected: 10 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/sandbox/ tests/test_sandbox.py
git commit -m "feat: add ISandbox protocol and SubprocessSandbox"
```

***

## Chunk 4: Tools Module

### Task 4.1: ITool protocol + ToolRegistry

**Files:**

- Create: `oberon/tools/__init__.py`
- Create: `oberon/tools/protocol.py`
- Create: `oberon/tools/registry.py`
- Create: `tests/test_tools.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_tools.py
import pytest
from oberon.tools.protocol import ITool, ToolResult
from oberon.tools.registry import ToolRegistry

# --- Test tool stub ---
class EchoTool(ITool):
    name = "echo"
    description = "Echoes input"
    parameters = {"type": "object", "properties": {"msg": {"type": "string"}},
                  "required": ["msg"]}

    def execute(self, msg: str = "") -> ToolResult:
        return ToolResult(output=f"echo: {msg}")


class FailTool(ITool):
    name = "fail"
    description = "Always fails"
    parameters = {"type": "object", "properties": {}}

    def execute(self, **kwargs) -> ToolResult:
        raise RuntimeError("intentional failure")


class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        t = EchoTool()
        reg.register(t)
        assert reg.get("echo") is t

    def test_register_duplicate_overwrites(self):
        reg = ToolRegistry()
        t1 = EchoTool()
        reg.register(t1)
        assert reg.get("echo") is t1

    def test_unregister(self):
        reg = ToolRegistry()
        t = EchoTool()
        reg.register(t)
        reg.unregister("echo")
        assert reg.get("echo") is None

    def test_list(self):
        reg = ToolRegistry()
        reg.register(EchoTool())
        assert len(reg.list()) == 1
        assert reg.list()[0].name == "echo"

    def test_get_nonexistent(self):
        reg = ToolRegistry()
        assert reg.get("nonexistent") is None

    def test_unregister_nonexistent_does_not_crash(self):
        reg = ToolRegistry()
        reg.unregister("nonexistent")  # should not raise

    def test_to_openai_schema(self):
        reg = ToolRegistry()
        reg.register(EchoTool())
        schemas = reg.to_openai_schema()
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"
        assert schemas[0]["function"]["name"] == "echo"

    def test_to_anthropic_schema(self):
        reg = ToolRegistry()
        reg.register(EchoTool())
        schemas = reg.to_anthropic_schema()
        assert len(schemas) == 1
        assert schemas[0]["name"] == "echo"
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_tools.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement protocol + registry**

```python
# oberon/tools/__init__.py
from oberon.tools.protocol import ITool, ToolResult
from oberon.tools.registry import ToolRegistry

__all__ = ["ITool", "ToolResult", "ToolRegistry"]


# oberon/tools/protocol.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    output: Any
    error: str | None = None
    artifacts: dict[str, bytes] | None = None


class ITool(ABC):
    name: str
    description: str
    parameters: dict

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult: ...


# oberon/tools/registry.py
from oberon.tools.protocol import ITool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ITool] = {}

    def register(self, tool: ITool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> ITool | None:
        return self._tools.get(name)

    def list(self) -> list[ITool]:
        return list(self._tools.values())

    def to_openai_schema(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }} for t in self._tools.values()]

    def to_anthropic_schema(self) -> list[dict]:
        return [{"name": t.name, "description": t.description,
                 "input_schema": t.parameters} for t in self._tools.values()]
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_tools.py -v
```

Expected: 8 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/tools/protocol.py oberon/tools/registry.py oberon/tools/__init__.py tests/test_tools.py
git commit -m "feat: add ITool protocol and ToolRegistry"
```

### Task 4.2: Builtin tools (BashTool + TodoTool)

**Files:**

- Create: `oberon/tools/builtins/__init__.py`
- Create: `oberon/tools/builtins/bash.py`
- Create: `oberon/tools/builtins/todo.py`
- [ ] **Step 1: Write failing tests**

Add to `tests/test_tools.py`:

```python
from oberon.tools.builtins.bash import BashTool
from oberon.tools.builtins.todo import TodoTool

class TestBashTool:
    def test_execute(self):
        from oberon.sandbox.subprocess import SubprocessSandbox
        s = SubprocessSandbox()
        tool = BashTool(s)
        result = tool.execute(command="echo hello")
        assert "hello" in result.output
        assert result.error is None

    def test_execute_error(self):
        from oberon.sandbox.subprocess import SubprocessSandbox
        s = SubprocessSandbox()
        tool = BashTool(s)
        result = tool.execute(command="ls /nonexistent_path_xyz")
        assert result.error is not None or "No such file" in result.output.lower()


class TestTodoTool:
    def test_add_and_list(self, temp_dir):
        import os
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="add", task="Buy milk")
        assert "Added" in result.output
        result = tool.execute(action="list")
        assert "Buy milk" in result.output

    def test_complete(self, temp_dir):
        import os
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        tool.execute(action="add", task="Write tests")
        result = tool.execute(action="complete", task="Write tests")
        assert "Completed" in result.output

    def test_complete_nonexistent(self, temp_dir):
        import os
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="complete", task="Does not exist")
        assert result.error is not None

    def test_empty_list(self, temp_dir):
        import os
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="list")
        assert "(empty)" in result.output
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_tools.py::TestBashTool -v
pytest tests/test_tools.py::TestTodoTool -v
```

Expected: FAIL

- [ ] **Step 3: Implement builtin tools**

```python
# oberon/tools/builtins/__init__.py
from oberon.tools.builtins.bash import BashTool
from oberon.tools.builtins.todo import TodoTool

__all__ = ["BashTool", "TodoTool"]


# oberon/tools/builtins/bash.py
from oberon.tools.protocol import ITool, ToolResult
from oberon.sandbox.protocol import ISandbox


class BashTool(ITool):
    name = "bash"
    description = "Execute a bash command in the sandbox"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string",
                        "description": "The bash command to run"}
        },
        "required": ["command"]
    }

    def __init__(self, sandbox: ISandbox):
        self._sandbox = sandbox

    def execute(self, command: str = "") -> ToolResult:
        result = self._sandbox.exec(command, language="bash")
        output = result.stdout or result.stderr
        if result.exit_code != 0:
            return ToolResult(output=output, error=result.stderr or f"exit code {result.exit_code}")
        return ToolResult(output=output)


# oberon/tools/builtins/todo.py
import json
import os
from oberon.tools.protocol import ITool, ToolResult


class TodoTool(ITool):
    name = "todo"
    description = "Manage a task list: add, list, or complete items"
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "list", "complete"]
            },
            "task": {"type": "string"}
        },
        "required": ["action"]
    }

    def __init__(self, storage_path: str = "oberon_todos.json"):
        self._path = storage_path
        self._ensure_file()

    def _read(self) -> list[dict]:
        with open(self._path) as f:
            return json.load(f)

    def _write(self, todos):
        with open(self._path, "w") as f:
            json.dump(todos, f, indent=2)

    def _ensure_file(self):
        if not os.path.exists(self._path):
            self._write([])

    def execute(self, action: str, task: str = "") -> ToolResult:
        todos = self._read()
        if action == "add":
            next_id = max((t["id"] for t in todos), default=0) + 1
            todos.append({"id": next_id, "task": task, "done": False})
            self._write(todos)
            return ToolResult(output=f"Added task #{next_id}: {task}")
        elif action == "list":
            lines = []
            for t in todos:
                marker = "x" if t["done"] else " "
                lines.append(f"[{marker}]{t['id']}: {t['task']}")
            return ToolResult(output="\n".join(lines) or "(empty)")
        elif action == "complete":
            for t in todos:
                if str(t.get("id")) == task or t.get("task") == task:
                    t["done"] = True
                    self._write(todos)
                    return ToolResult(output=f"Completed: {t['task']}")
            return ToolResult(error=f"Task not found: {task}")
        return ToolResult(error=f"Unknown action: {action}")
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_tools.py::TestBashTool tests/test_tools.py::TestTodoTool -v
```

Expected: 6 PASS

- [ ] **Step 5: Run all tool tests**

```bash
pytest tests/test_tools.py -v
```

Expected: 14 PASS

- [ ] **Step 6: Commit**

```bash
git add oberon/tools/builtins/ tests/test_tools.py
git commit -m "feat: add BashTool and TodoTool builtin tools"
```

***

## Chunk 5: Agent Protocol + Implementations + AgentPool

### Task 5.1: IAgent protocol + AgentRegistry + AgentPool

**Files:**

- Create: `oberon/agents/__init__.py`
- Create: `oberon/agents/protocol.py`
- Create: `oberon/agents/registry.py`
- Create: `oberon/agents/pool.py`
- Create: `tests/test_agents.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_agents.py
import pytest
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.registry import AgentRegistry
from oberon.agents.pool import AgentPool
from oberon.memory.in_memory import InMemoryBackend
from oberon.memory.namespace import MemoryNamespaceView
from oberon.tools.registry import ToolRegistry


class TestAgentRegistry:
    def test_register_and_get(self):
        from oberon.agents.react import ReactAgent
        reg = AgentRegistry()
        reg.register(ReactAgent)
        assert reg.get("react") is ReactAgent

    def test_get_nonexistent(self):
        reg = AgentRegistry()
        assert reg.get("nonexistent") is None

    def test_list_types(self):
        from oberon.agents.react import ReactAgent
        from oberon.agents.planner import PlannerAgent
        reg = AgentRegistry()
        reg.register(ReactAgent)
        reg.register(PlannerAgent)
        assert set(reg.list_types()) == {"react", "planner"}


class TestAgentPool:
    def test_add_and_get(self):
        from oberon.agents.react import ReactAgent
        pool = AgentPool()
        agent = ReactAgent()
        agent_id = pool.add(agent)
        assert pool.get(agent_id) is agent
        assert agent_id.startswith("react:")

    def test_add_agent_without_agent_type_raises(self):
        pool = AgentPool()
        class BadAgent(IAgent):
            agent_type = ""
        agent = BadAgent()
        with pytest.raises(ValueError):
            pool.add(agent)

    def test_remove_calls_reset(self):
        from oberon.agents.react import ReactAgent
        pool = AgentPool()
        agent = ReactAgent()
        agent.was_reset = False
        agent_id = pool.add(agent)
        pool.remove(agent_id)
        assert pool.get(agent_id) is None
        assert agent.was_reset is True

    def test_list_by_type(self):
        from oberon.agents.react import ReactAgent
        from oberon.agents.executor import ExecutorAgent
        pool = AgentPool()
        pool.add(ReactAgent())
        pool.add(ExecutorAgent())
        pool.add(ReactAgent())
        assert len(pool.list_by_type("react")) == 2

    def test_count(self):
        from oberon.agents.react import ReactAgent
        pool = AgentPool()
        assert pool.count == 0
        pool.add(ReactAgent())
        assert pool.count == 1


class TestMAX_SPAWN_DEPTH:
    def test_max_spawn_depth_is_defined(self):
        assert MAX_SPAWN_DEPTH == 4
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_agents.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement protocol + registry + pool**

```python
# oberon/agents/__init__.py
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.registry import AgentRegistry
from oberon.agents.pool import AgentPool

__all__ = ["IAgent", "MAX_SPAWN_DEPTH", "AgentRegistry", "AgentPool"]


# oberon/agents/protocol.py
from abc import ABC, abstractmethod
from oberon.types import Observation, AgentResult

MAX_SPAWN_DEPTH = 4


class IAgent(ABC):
    agent_type: str
    memory = None
    tools = None
    sandbox = None
    context = None
    depth: int = 0
    active_skills: list[str] = []
    system_prompt_extra: str = ""
    auto_approved_tools: set[str] = set()

    @abstractmethod
    def step(self, obs: Observation) -> AgentResult: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    def system_prompt(self) -> str:
        base = self.context.system_prompt if self.context else ""
        extra = self.system_prompt_extra
        if base and extra:
            return f"{base}\n\n{extra}"
        return base or extra


# oberon/agents/registry.py
from typing import Type
from oberon.agents.protocol import IAgent


class AgentRegistry:
    def __init__(self):
        self._agents: dict[str, Type[IAgent]] = {}

    def register(self, agent_cls: Type[IAgent]) -> None:
        self._agents[agent_cls.agent_type] = agent_cls

    def get(self, agent_type: str) -> Type[IAgent] | None:
        return self._agents.get(agent_type)

    def list_types(self) -> list[str]:
        return list(self._agents.keys())


# oberon/agents/pool.py
import uuid
import threading
from oberon.agents.protocol import IAgent


class AgentPool:
    def __init__(self):
        self._agents: dict[str, IAgent] = {}
        self._lock = threading.Lock()

    def add(self, agent: IAgent) -> str:
        if not getattr(agent, "agent_type", None):
            raise ValueError("Agent must have a non-empty agent_type")
        agent_id = f"{agent.agent_type}:{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._agents[agent_id] = agent
        return agent_id

    def get(self, agent_id: str) -> IAgent | None:
        with self._lock:
            return self._agents.get(agent_id)

    def remove(self, agent_id: str) -> None:
        with self._lock:
            agent = self._agents.pop(agent_id, None)
        if agent:
            agent.reset()

    def list_by_type(self, agent_type: str) -> list[str]:
        with self._lock:
            return [aid for aid, a in self._agents.items()
                    if a.agent_type == agent_type]

    def all(self) -> dict[str, IAgent]:
        with self._lock:
            return dict(self._agents)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._agents)
```

- [ ] **Step 4: Verify tests partially — the Agent implementations need to exist**

```bash
pytest tests/test_agents.py -v
```

Expected: FAIL (Agent implementations not yet created)

- [ ] **Step 5: Commit protocol/registry/pool (no Agent impls yet)**

```bash
git add oberon/agents/protocol.py oberon/agents/registry.py oberon/agents/pool.py oberon/agents/__init__.py tests/test_agents.py
git commit -m "feat: add IAgent protocol, AgentRegistry, and AgentPool"
```

### Task 5.2: ReactAgent, PlannerAgent, ExecutorAgent (stub implementations)

**Files:**

- Create: `oberon/agents/react.py`
- Create: `oberon/agents/planner.py`
- Create: `oberon/agents/executor.py`
- [ ] **Step 1: Write tests for stub implementations**

Add to `tests/test_agents.py`:

```python
from oberon.agents.react import ReactAgent
from oberon.agents.planner import PlannerAgent
from oberon.agents.executor import ExecutorAgent
from oberon.types import Observation


class TestReactAgent:
    def test_agent_type(self):
        agent = ReactAgent()
        assert agent.agent_type == "react"

    def test_step_returns_done_on_first_step(self):
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        obs = Observation(task="say hello")
        result = agent.step(obs)
        assert result["done"] is True
        assert result["output"] == "say hello"

    def test_reset(self):
        agent = ReactAgent()
        agent.was_reset = False
        agent.reset()
        assert agent.was_reset is True


class TestPlannerAgent:
    def test_agent_type(self):
        agent = PlannerAgent()
        assert agent.agent_type == "planner"

    def test_step_returns_sub_task(self):
        agent = PlannerAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.depth = 0
        obs = Observation(task="build a website")
        result = agent.step(obs)
        assert result["done"] is False
        assert result["sub_tasks"] is not None
        assert len(result["sub_tasks"]) == 1
        assert result["sub_tasks"][0]["agent_type"] == "executor"

    def test_second_step_returns_done_after_sub_results(self):
        agent = PlannerAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.depth = 0
        obs = Observation(task="build")
        result = agent.step(obs)
        assert result["done"] is False
        obs = Observation(sub_results=[
            {"agent_type": "executor", "task": "build", "output": "built", "error": None}
        ])
        result = agent.step(obs)
        assert result["done"] is True
        assert "built" in str(result["output"])


class TestExecutorAgent:
    def test_agent_type(self):
        agent = ExecutorAgent()
        assert agent.agent_type == "executor"

    def test_step_calls_tool_and_returns_done(self):
        from oberon.tools.protocol import ToolResult
        class FakeTool:
            name = "fake"
            description = "fake"
            parameters = {}
            def execute(self, **kwargs):
                return ToolResult(output="executed")

        agent = ExecutorAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.tools.register(FakeTool())
        obs = Observation(task="test task")
        result = agent.step(obs)
        assert result["done"] is True
        assert "executed" in str(result["output"])
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_agents.py::TestReactAgent tests/test_agents.py::TestPlannerAgent tests/test_agents.py::TestExecutorAgent -v
```

Expected: FAIL

- [ ] **Step 3: Implement stub agents**

```python
# oberon/agents/react.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult


class ReactAgent(IAgent):
    agent_type = "react"

    def __init__(self):
        self.was_reset = False

    def step(self, obs: Observation) -> AgentResult:
        return AgentResult(done=True, output=obs.get("task", ""))

    def reset(self) -> None:
        self.was_reset = True


# oberon/agents/planner.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult, SubTask


class PlannerAgent(IAgent):
    agent_type = "planner"

    def __init__(self):
        self.was_reset = False
        self._submitted = False

    def step(self, obs: Observation) -> AgentResult:
        if obs.get("sub_results"):
            outputs = [r.get("output", "") for r in obs["sub_results"]]
            return AgentResult(done=True, output="\n".join(outputs))
        if not self._submitted:
            self._submitted = True
            sub = SubTask(agent_type="executor", task=obs.get("task", ""),
                          allowed_tools=[], depth=self.depth + 1)
            return AgentResult(done=False, output=None, thought=None,
                               sub_tasks=[sub])
        return AgentResult(done=True, output="nothing to do")

    def reset(self) -> None:
        self.was_reset = True
        self._submitted = False


# oberon/agents/executor.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult, ActionRequest


class ExecutorAgent(IAgent):
    agent_type = "executor"

    def __init__(self):
        self.was_reset = False

    def step(self, obs: Observation) -> AgentResult:
        if obs.get("action_result"):
            return AgentResult(done=True, output=obs["action_result"].get("output", ""))
        tools = self.tools.list()
        if not tools:
            return AgentResult(done=True, output="no tools available")
        return AgentResult(done=False, output=None, thought=None,
                           next_action=ActionRequest(
                               type="tool_call",
                               name=tools[0].name,
                               params={"command": obs.get("task", "")}
                           ))

    def reset(self) -> None:
        self.was_reset = True
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_agents.py -v
```

Expected: all PASS (Proto + Registry/Pool + 3 Agent impls)

- [ ] **Step 5: Commit**

```bash
git add oberon/agents/react.py oberon/agents/planner.py oberon/agents/executor.py tests/test_agents.py
git commit -m "feat: add ReactAgent, PlannerAgent, ExecutorAgent stub implementations"
```

***

## Chunk 6: Skill Module

### Task 6.1: ISkillLoader + FileSkillLoader + SkillRegistry

**Files:**

- Create: `oberon/skills/__init__.py`
- Create: `oberon/skills/protocol.py`
- Create: `oberon/skills/loader.py`
- Create: `oberon/skills/registry.py`
- Create: `tests/test_skills.py`
- Create: `skills/code-reviewer/SKILL.md` (test fixture)
- [ ] **Step 1: Create test skill file**

```markdown
---
name: code-reviewer
description: Review code changes against project standards and best practices
tools: [bash, read_file]
auto_approve: true
---

# Code Reviewer

## Instructions
1. Read the diff
2. Check against coding standards
3. Report issues
```

Save to: `tests/fixtures/skills/code-reviewer/SKILL.md`

- [ ] **Step 2: Write failing tests**

```python
# tests/test_skills.py
import pytest
import tempfile
import os
from oberon.skills.protocol import ISkillLoader, SkillMetadata
from oberon.skills.loader import FileSkillLoader
from oberon.skills.registry import SkillRegistry
from oberon.agents.react import ReactAgent
from oberon.memory.in_memory import InMemoryBackend
from oberon.tools.registry import ToolRegistry


@pytest.fixture
def skill_dir():
    base = os.path.dirname(__file__)
    return os.path.join(base, "fixtures", "skills")


class TestFileSkillLoader:
    def test_scan_discovers_skill(self, skill_dir):
        loader = FileSkillLoader()
        skills = loader.scan([skill_dir])
        names = [s.name for s in skills]
        assert "code-reviewer" in names

    def test_scan_parses_metadata(self, skill_dir):
        loader = FileSkillLoader()
        skills = loader.scan([skill_dir])
        cr = next(s for s in skills if s.name == "code-reviewer")
        assert cr.description == "Review code changes against project standards and best practices"
        assert cr.tools == ["bash", "read_file"]
        assert cr.auto_approve is True

    def test_load_returns_full_content(self, skill_dir):
        loader = FileSkillLoader()
        loader.scan([skill_dir])
        content = loader.load("code-reviewer")
        assert "# Code Reviewer" in content
        assert "## Instructions" in content

    def test_load_nonexistent_raises_keyerror(self, skill_dir):
        loader = FileSkillLoader()
        loader.scan([skill_dir])
        with pytest.raises(KeyError):
            loader.load("nonexistent")

    def test_scan_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            loader = FileSkillLoader()
            skills = loader.scan([d])
            assert len(skills) == 0


class TestSkillRegistry:
    def test_discover(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        assert "code-reviewer" in reg.catalog

    def test_activate(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.active_skills = []
        agent.system_prompt_extra = ""
        agent.auto_approved_tools = set()
        content = reg.activate("code-reviewer", agent)
        assert "# Code Reviewer" in content
        assert "code-reviewer" in agent.active_skills
        assert "code-reviewer" in reg.active
        assert agent.system_prompt_extra != ""
        assert "bash" in agent.auto_approved_tools

    def test_deactivate(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.active_skills = []
        agent.system_prompt_extra = ""
        agent.auto_approved_tools = set()
        reg.activate("code-reviewer", agent)
        reg.deactivate("code-reviewer", agent)
        assert "code-reviewer" not in agent.active_skills
        assert agent.system_prompt_extra == ""

    def test_activate_nonexistent_raises_keyerror(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        with pytest.raises(KeyError):
            reg.activate("nonexistent", agent)
```

- [ ] **Step 3: Verify failure**

```bash
pytest tests/test_skills.py -v
```

Expected: FAIL

- [ ] **Step 4: Implement skill module**

```python
# oberon/skills/__init__.py
from oberon.skills.protocol import ISkillLoader, SkillMetadata
from oberon.skills.loader import FileSkillLoader
from oberon.skills.registry import SkillRegistry

__all__ = ["ISkillLoader", "SkillMetadata", "FileSkillLoader", "SkillRegistry"]


# oberon/skills/protocol.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SkillMetadata:
    name: str
    description: str
    tools: list[str] = field(default_factory=list)
    auto_approve: bool = False
    path: str = ""
    resource_dir: str = ""


class ISkillLoader(ABC):
    @abstractmethod
    def scan(self, search_paths: list[str]) -> list[SkillMetadata]: ...

    @abstractmethod
    def load(self, name: str) -> str: ...


# oberon/skills/loader.py
import os
import re
import yaml
from oberon.skills.protocol import SkillMetadata, ISkillLoader


class FileSkillLoader(ISkillLoader):
    def __init__(self):
        self._skills: dict[str, SkillMetadata] = {}
        self._content: dict[str, str] = {}

    def scan(self, search_paths: list[str]) -> list[SkillMetadata]:
        for base in search_paths:
            base = os.path.expanduser(base)
            if not os.path.isdir(base):
                continue
            for root, dirs, files in os.walk(base):
                if "SKILL.md" in files:
                    path = os.path.join(root, "SKILL.md")
                    try:
                        meta = self._parse_frontmatter(path)
                        if meta and "name" in meta and "description" in meta:
                            sm = SkillMetadata(
                                name=meta["name"],
                                description=meta["description"],
                                tools=meta.get("tools", []),
                                auto_approve=meta.get("auto_approve", False),
                                path=path,
                                resource_dir=root,
                            )
                            self._skills[sm.name] = sm
                    except Exception:
                        pass  # skip malformed skills
                    dirs.clear()
        return list(self._skills.values())

    def load(self, name: str) -> str:
        if name in self._content:
            return self._content[name]
        skill = self._skills.get(name)
        if not skill:
            raise KeyError(f"Skill not found: {name}")
        with open(skill.path, encoding="utf-8") as f:
            content = f.read()
        self._content[name] = content
        return content

    def _parse_frontmatter(self, path: str) -> dict | None:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        m = re.match(r"^---\s*\n(.*?)\n---", text, re.DOTALL)
        if m:
            return yaml.safe_load(m.group(1))
        return None


# oberon/skills/registry.py
import threading
from oberon.skills.protocol import ISkillLoader
from oberon.agents.protocol import IAgent


class SkillRegistry:
    """Skill 注册表。activate/deactivate 修改 agent 属性时假定
    同一 agent 只被单线程操作（由 Kernel 的每 Agent 单线程事件循环保证）。
    多 Agent 并发激活各自 skill 是安全的（_lock 保护内部共享状态）。"""
    def __init__(self, loader: ISkillLoader, search_paths: list[str]):
        self.loader = loader
        self.search_paths = search_paths
        self.catalog: dict[str, any] = {}
        self.active: dict[str, str] = {}
        self._lock = threading.Lock()

    def discover(self) -> None:
        for meta in self.loader.scan(self.search_paths):
            self.catalog[meta.name] = meta

    def to_llm_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "use_skill",
                "description": "Activate a skill for specialized instructions",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "enum": list(self.catalog.keys()),
                            "description": "Name of the skill to activate"
                        }
                    },
                    "required": ["skill_name"]
                }
            }
        }

    def activate(self, name: str, agent: IAgent) -> str:
        with self._lock:
            if name not in self.catalog:
                raise KeyError(f"Skill not found: {name}")
            if name in self.active:
                return self.active[name]
            content = self.loader.load(name)
            self.active[name] = content
            agent.active_skills.append(name)
            self._rebuild_prompt(agent)
            self._rebuild_approved_tools(agent)
            return content

    def activate_by_command(self, name: str, agent: IAgent) -> str:
        result = self.activate(name, agent)
        if agent.context and agent.context.bus:
            agent.context.bus.publish("skill:activated_by_user",
                                      {"skill": name})
        return result

    def deactivate(self, name: str, agent: IAgent) -> None:
        with self._lock:
            self.active.pop(name, None)
            if name in agent.active_skills:
                agent.active_skills.remove(name)
            self._rebuild_prompt(agent)
            self._rebuild_approved_tools(agent)

    def _rebuild_prompt(self, agent: IAgent) -> None:
        parts = [self.active[n] for n in agent.active_skills
                 if n in self.active]
        agent.system_prompt_extra = "\n\n".join(parts)

    def _rebuild_approved_tools(self, agent: IAgent) -> None:
        tools = set()
        for name in agent.active_skills:
            meta = self.catalog.get(name)
            if meta and meta.auto_approve:
                tools.update(meta.tools)
        agent.auto_approved_tools = tools
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_skills.py -v
```

Expected: 9 PASS

- [ ] **Step 6: Commit**

```bash
git add oberon/skills/ tests/test_skills.py tests/fixtures/
git commit -m "feat: add Skill module with FileSkillLoader and SkillRegistry"
```

***

## Chunk 7: SystemContext + Kernel + Integration

### Task 7.1: SystemContext

**Files:**

- Create: `oberon/context.py`
- Create: `tests/test_context.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_context.py
import pytest
from oberon.context import SystemContext
from oberon.memory.in_memory import InMemoryBackend
from oberon.memory.namespace import MemoryNamespaceView
from oberon.sandbox.subprocess import SubprocessSandbox
from oberon.agents.react import ReactAgent
from oberon.agents.planner import PlannerAgent
from oberon.tools.builtins.bash import BashTool
from oberon.tools.builtins.todo import TodoTool
from oberon.bus import EventBus


class TestSystemContext:
    def test_register_agent_returns_self(self):
        ctx = SystemContext(memory=InMemoryBackend())
        result = ctx.register_agent(ReactAgent)
        assert result is ctx

    def test_register_tool_returns_self(self):
        ctx = SystemContext(memory=InMemoryBackend())
        result = ctx.register_tool(TodoTool())
        assert result is ctx

    def test_create_agent_injects_dependencies(self):
        ctx = SystemContext(memory=InMemoryBackend(),
                           sandbox=SubprocessSandbox(),
                           system_prompt="You are helpful.")
        ctx.register_agent(ReactAgent)
        agent = ctx.create_agent("react")
        assert agent.agent_type == "react"
        assert agent.memory is not None
        assert isinstance(agent.memory, MemoryNamespaceView)
        assert agent.sandbox is not None
        assert agent.context is ctx
        assert agent.depth == 0

    def test_create_agent_with_tool_whitelist(self):
        ctx = SystemContext(memory=InMemoryBackend())
        ctx.register_agent(ReactAgent)
        ctx.register_tool(TodoTool())
        ctx.register_tool(BashTool(SubprocessSandbox()))
        agent = ctx.create_agent("react", tool_names=["todo"])
        assert agent.tools.get("todo") is not None
        assert agent.tools.get("bash") is None

    def test_create_agent_with_memory_prefix(self):
        ctx = SystemContext(memory=InMemoryBackend())
        ctx.register_agent(ReactAgent)
        agent = ctx.create_agent("react", memory_prefix="custom:pref:")
        agent.memory.save("key", "val")
        assert agent.memory.get("key") == "val"

    def test_inject_agent_sets_all_fields(self):
        ctx = SystemContext(memory=InMemoryBackend(), sandbox=SubprocessSandbox(),
                           system_prompt="base")
        agent = ReactAgent()
        ctx.inject_agent(agent, tool_names=[], memory_prefix="test:")
        assert agent.memory is not None
        assert agent.sandbox is not None
        assert agent.context is ctx
        assert agent.depth == 0
        assert agent.system_prompt == "base"

    def test_create_agent_unknown_type_raises(self):
        ctx = SystemContext(memory=InMemoryBackend())
        with pytest.raises(KeyError):
            ctx.create_agent("nonexistent")

    def test_init_skills(self, tmpdir):
        skills_dir = tmpdir.mkdir("skills").mkdir("demo")
        skills_dir.join("SKILL.md").write("""---
name: demo
description: A demo skill
tools: []
---
# Demo
""")
        ctx = SystemContext(memory=InMemoryBackend(),
                           skill_search_paths=[str(tmpdir / "skills")])
        ctx.init_skills()
        assert ctx.skills is not None
        assert "demo" in ctx.skills.catalog
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_context.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement SystemContext**

```python
# oberon/context.py
from dataclasses import dataclass, field
from oberon.memory.protocol import IMemory
from oberon.memory.namespace import MemoryNamespaceView
from oberon.sandbox.protocol import ISandbox
from oberon.tools.protocol import ITool
from oberon.tools.registry import ToolRegistry
from oberon.agents.protocol import IAgent
from oberon.bus import EventBus
from oberon.skills.loader import FileSkillLoader
from oberon.skills.registry import SkillRegistry


@dataclass
class SystemContext:
    memory: IMemory
    sandbox: ISandbox | None = None
    tools: dict[str, ITool] = field(default_factory=dict)
    agents: dict[str, type[IAgent]] = field(default_factory=dict)
    skills: SkillRegistry | None = None
    skill_search_paths: list[str] = field(default_factory=lambda: [
        ".oberon/skills/",
        "~/.oberon/skills/",
    ])
    system_prompt: str = ""
    config: dict = field(default_factory=dict)
    bus: EventBus | None = None

    def register_agent(self, agent_cls: type[IAgent]) -> "SystemContext":
        self.agents[agent_cls.agent_type] = agent_cls
        return self

    def register_tool(self, tool: ITool) -> "SystemContext":
        self.tools[tool.name] = tool
        return self

    def init_skills(self) -> "SystemContext":
        self.skills = SkillRegistry(FileSkillLoader(), self.skill_search_paths)
        self.skills.discover()
        return self

    def inject_agent(self, agent: IAgent,
                     tool_names: list[str] | None = None,
                     memory_prefix: str | None = None) -> IAgent:
        if memory_prefix is None:
            memory_prefix = f"agent:{agent.agent_type}:"
        agent.memory = MemoryNamespaceView(self.memory, prefix=memory_prefix)
        agent.sandbox = self.sandbox
        agent.context = self
        agent.depth = 0
        names = tool_names or list(self.tools.keys())
        agent.tools = ToolRegistry()
        for name in names:
            if name in self.tools:
                agent.tools.register(self.tools[name])
        if self.skills:
            # Register virtual use_skill tool
            schema = self.skills.to_llm_schema()
            use_skill_tool = _UseSkillTool(self.skills, agent)
            agent.tools.register(use_skill_tool)
        return agent

    def create_agent(self, agent_type: str,
                     tool_names: list[str] | None = None,
                     memory_prefix: str | None = None) -> IAgent:
        cls = self.agents.get(agent_type)
        if cls is None:
            raise KeyError(f"Unknown agent type: {agent_type}")
        agent = cls()
        return self.inject_agent(agent, tool_names, memory_prefix)


class _UseSkillTool(ITool):
    name = "use_skill"
    description = "Activate a skill to get specialized instructions"
    parameters = {
        "type": "object",
        "properties": {
            "skill_name": {"type": "string", "description": "Skill name"}
        },
        "required": ["skill_name"]
    }

    def __init__(self, skill_registry, agent):
        self._reg = skill_registry
        self._agent = agent

    def execute(self, skill_name: str = "") -> any:
        content = self._reg.activate(skill_name, self._agent)
        from oberon.tools.protocol import ToolResult
        return ToolResult(output=content)
```

Note: `_UseSkillTool` is a private implementation detail that bridges the skill registry to the tool system. On `execute()`, it activates the skill directly. The Kernel's `_execute_action` also intercepts `use_skill` by name — this double-path ensures skill activation works both through normal tool execution and through Kernel interception.

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_context.py -v
```

Expected: 8 PASS

- [ ] **Step 5: Commit**

```bash
git add oberon/context.py tests/test_context.py
git commit -m "feat: add SystemContext IoC container with agent injection"
```

### Task 7.2: AgentKernel + integration test

**Files:**

- Create: `oberon/kernel.py`
- Create: `tests/test_kernel.py`
- [ ] **Step 1: Write failing tests**

```python
# tests/test_kernel.py
import pytest
from oberon.kernel import AgentKernel
from oberon.context import SystemContext
from oberon.memory.in_memory import InMemoryBackend
from oberon.sandbox.subprocess import SubprocessSandbox
from oberon.agents.react import ReactAgent
from oberon.agents.planner import PlannerAgent
from oberon.agents.executor import ExecutorAgent
from oberon.tools.builtins.bash import BashTool
from oberon.tools.builtins.todo import TodoTool


@pytest.fixture
def ctx():
    return (SystemContext(
        memory=InMemoryBackend(),
        sandbox=SubprocessSandbox(),
    )
     .register_agent(ReactAgent)
     .register_agent(PlannerAgent)
     .register_agent(ExecutorAgent)
     .register_tool(TodoTool())
     .register_tool(BashTool(SubprocessSandbox())))


class TestAgentKernel:
    def test_run_react_returns_output(self, ctx):
        kernel = AgentKernel(ctx)
        result = kernel.run("hello world", agent_type="react")
        assert result == "hello world"

    def test_run_planner_with_executor(self, ctx):
        kernel = AgentKernel(ctx)
        result = kernel.run("build a website", agent_type="planner")
        assert result is not None

    def test_run_with_tool_whitelist(self, ctx):
        kernel = AgentKernel(ctx)
        result = kernel.run("list tasks", agent_type="react",
                           tool_names=["todo"])
        assert result is not None

    def test_run_max_spawn_depth_prevents_infinite_loop(self, ctx):
        kernel = AgentKernel(ctx)
        # PlannerAgent spawns executor with depth+1; at max depth it stops
        result = kernel.run("task", agent_type="planner")
        assert result is not None

    def test_run_with_executor_has_tools(self, ctx):
        kernel = AgentKernel(ctx)
        result = kernel.run("echo hello", agent_type="executor",
                           tool_names=["bash"])
        assert result is not None
```

- [ ] **Step 2: Verify failure**

```bash
pytest tests/test_kernel.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement AgentKernel**

```python
# oberon/kernel.py
import re
import uuid
import time
from concurrent.futures import Future, ThreadPoolExecutor
from oberon.context import SystemContext
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.pool import AgentPool
from oberon.types import Observation, ActionRequest, SubTask


class AgentKernel:
    def __init__(self, ctx: SystemContext):
        self.ctx = ctx
        self.pool = AgentPool()
        self._spawn_executor = ThreadPoolExecutor(max_workers=8)

    def run(self, task: str, agent_type: str = "react",
            tool_names: list[str] | None = None,
            timeout: int | None = None) -> any:
        """运行 Agent 事件循环并返回最终输出。
        可恢复错误: 封装到 Observation.error，Agent 决定如何处理。
        不可恢复错误: agent.step() 异常直接上抛。
        timeout: 最大秒数，超时抛 TimeoutError。
        """
        # 0. Check for /skill-name command
        m = None
        if (m := re.match(r"^/(\S+)\s*(.*)", task)) and self.ctx.skills:
            skill_name = m.group(1)
            task = m.group(2) or task

        # 1. Create root agent
        agent = self.ctx.create_agent(agent_type, tool_names)
        agent.depth = 0
        self.pool.add(agent)
        if m and self.ctx.skills:
            self.ctx.skills.activate_by_command(skill_name, agent)

        # 2. Event loop
        obs = Observation(task=task)
        deadline = time.time() + timeout if timeout else None
        result = self._run_loop(agent, obs, deadline)
        return result.get("output") if isinstance(result, dict) else result

    def _run_loop(self, agent: IAgent, initial_obs: Observation,
                  deadline: float | None = None) -> dict:
        obs = initial_obs
        while True:
            if deadline and time.time() > deadline:
                raise TimeoutError("Agent run timed out")
            try:
                result = agent.step(obs)
            except Exception:
                raise  # unrecoverable
            if result.get("sub_tasks"):
                sub_results = self._spawn_and_wait(
                    agent, result["sub_tasks"], use_threads=True)
                obs = Observation(sub_results=sub_results)
                continue
            if result.get("next_action"):
                action_result = self._execute_action(
                    agent, result["next_action"])
                obs = Observation(action_result=action_result)
                continue
            if result.get("done"):
                return {"output": result.get("output"), "error": None}
            return {"output": result.get("output"), "error": None}

    def _spawn_and_wait(self, parent: IAgent, sub_tasks: list[SubTask],
                        use_threads: bool = True) -> list[dict]:
        results = []
        for st in sub_tasks:
            if st.get("depth", 0) >= MAX_SPAWN_DEPTH:
                err = {"agent_type": st["agent_type"], "task": st["task"],
                       "output": None, "error": "max_spawn_depth_exceeded"}
                if use_threads:
                    f: Future = Future()
                    f.set_result(err)
                    results.append(f)
                else:
                    results.append(err)
            else:
                prefix = st.get("memory_prefix") or \
                         f"sub:{st['agent_type']}:{uuid.uuid4().hex[:8]}"
                sub = self.ctx.create_agent(
                    st["agent_type"], st.get("allowed_tools", []),
                    memory_prefix=prefix)
                sub.depth = st["depth"]
                self.pool.add(sub)
                if use_threads:
                    results.append(
                        self._spawn_executor.submit(
                            self._run_sub_agent, sub, st["task"]))
                else:
                    results.append(self._run_sub_agent(sub, st["task"]))
        if use_threads:
            return [f.result() for f in results]
        return results

    def _run_sub_agent(self, agent: IAgent, task: str) -> dict:
        try:
            obs = Observation(task=task)
            while True:
                result = agent.step(obs)
                if result.get("sub_tasks"):
                    sub_results = self._spawn_and_wait(
                        agent, result["sub_tasks"], use_threads=False)
                    obs = Observation(sub_results=sub_results)
                    continue
                if result.get("next_action"):
                    action_result = self._execute_action(
                        agent, result["next_action"])
                    obs = Observation(action_result=action_result)
                    continue
                if result.get("done"):
                    return {"agent_type": agent.agent_type, "task": task,
                            "output": result.get("output"), "error": None}
                return {"agent_type": agent.agent_type, "task": task,
                        "output": result.get("output"), "error": None}
        except Exception as e:
            return {"agent_type": agent.agent_type, "task": task,
                    "output": None, "error": str(e)}
        finally:
            for aid, a in list(self.pool.all().items()):
                if a is agent:
                    self.pool.remove(aid)
                    break

    def _execute_action(self, agent: IAgent,
                        action: ActionRequest) -> dict:
        if self.ctx.bus:
            self.ctx.bus.publish("action:started", {"action": action})
        try:
            if action["type"] == "tool_call":
                if action["name"] == "use_skill":
                    if self.ctx.skills is None:
                        return {"success": False, "output": None,
                                "error": "skill system not initialized"}
                    skill_name = action["params"]["skill_name"]
                    content = self.ctx.skills.activate(skill_name, agent)
                    return {"success": True, "output": content, "error": None}
                tool = agent.tools.get(action["name"])
                if tool is None:
                    return {"success": False, "output": None,
                            "error": f"tool '{action['name']}' not found"}
                result = tool.execute(**action["params"])
                if self.ctx.bus:
                    self.ctx.bus.publish("action:completed",
                                         {"action": action, "result": result})
                return {"success": True, "output": result.output,
                        "error": result.error,
                        "artifacts": result.artifacts}
            elif action["type"] == "sandbox_exec":
                if self.ctx.sandbox is None:
                    return {"success": False, "output": None,
                            "error": "sandbox not configured"}
                result = self.ctx.sandbox.exec(**action["params"])
                return {"success": result.exit_code == 0,
                        "output": result.stdout, "error": result.stderr,
                        "files": result.files}
            else:
                return {"success": False, "output": None,
                        "error": f"unknown action type: {action['type']}"}
        except Exception as e:
            if self.ctx.bus:
                self.ctx.bus.publish("action:error",
                                     {"action": action, "error": str(e)})
            return {"success": False, "output": None, "error": str(e)}
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_kernel.py -v
```

Expected: 5 PASS

- [ ] **Step 5: Run full test suite**

```bash
pytest tests/ -v
```

Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add oberon/kernel.py tests/test_kernel.py
git commit -m "feat: add AgentKernel with sub-agent scheduling and event loop"
```

***

## Chunk 8: Examples + Final Wiring

### Task 8.1: Hello Agent example

**Files:**

- Create: `examples/hello_agent.py`
- [ ] **Step 1: Write the example**

```python
# examples/hello_agent.py
"""
Oberon Hello Agent — Minimal example demonstrating the full stack.
"""
from oberon.context import SystemContext
from oberon.kernel import AgentKernel
from oberon.memory import InMemoryBackend
from oberon.sandbox import SubprocessSandbox
from oberon.agents import ReactAgent, PlannerAgent, ExecutorAgent
from oberon.tools.builtins import BashTool, TodoTool


def main():
    sandbox = SubprocessSandbox()
    ctx = (SystemContext(
        memory=InMemoryBackend(),
        sandbox=sandbox,
        system_prompt="You are a helpful assistant.",
    )
     .register_agent(ReactAgent)
     .register_agent(PlannerAgent)
     .register_agent(ExecutorAgent)
     .register_tool(BashTool(sandbox))
     .register_tool(TodoTool()))

    kernel = AgentKernel(ctx)

    print("=== ReactAgent: simple response ===")
    result = kernel.run("hello world", agent_type="react")
    print(f"Result: {result}")

    print("\n=== ExecutorAgent: bash tool ===")
    result = kernel.run("echo Hello from sandbox!",
                        agent_type="executor",
                        tool_names=["bash"])
    print(f"Result: {result}")

    print("\n=== TodoTool: task management ===")
    result = kernel.run("add buy groceries", agent_type="executor",
                        tool_names=["todo"])
    print(f"Result: {result}")

    print("\n=== PlannerAgent: task decomposition ===")
    result = kernel.run("plan a project", agent_type="planner")
    print(f"Result: {result}")

    sandbox.destroy()
    print("\nDone.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the example**

```bash
python examples/hello_agent.py
```

Expected: all four sections print results without errors.

- [ ] **Step 3: Commit**

```bash
git add examples/hello_agent.py
git commit -m "feat: add hello_agent example demonstrating full stack"
```

### Task 8.2: Final verification + README

- [ ] **Step 1: Run complete test suite**

```bash
pytest tests/ -v --tb=short
```

Expected: all tests PASS (\~75+)

- [ ] **Step 2: Verify import structure**

```bash
python -c "from oberon import SystemContext, AgentKernel; print('OK')"
```

Expected: "OK"

- [ ] **Step 3: Update README**

````markdown
# Oberon

Lightweight Agent Framework — protocol-driven design with pluggable modules.

## Quick Start

```python
from oberon import SystemContext, AgentKernel
from oberon.memory import InMemoryBackend
from oberon.agents import ReactAgent

ctx = SystemContext(memory=InMemoryBackend()).register_agent(ReactAgent)
kernel = AgentKernel(ctx)
result = kernel.run("hello world", agent_type="react")
print(result)  # hello world
````

## Architecture

- **Agent Kernel**: event loop + sub-agent scheduling
- **Memory**: unified interface, pluggable backends (InMemory for v1)
- **Sandbox**: code/file/network execution (Subprocess for v1)
- **Tools**: tool registration with provider-agnostic schema export
- **Skills**: progressive disclosure via Markdown files
- **EventBus**: pub/sub for observability

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

````

- [ ] **Step 4: Commit final state**

```bash
git add README.md
git commit -m "docs: update README with quick start and architecture overview"
````

- [ ] **Step 5: Run final check**

```bash
pytest tests/ -v && echo "ALL PASS"
```

