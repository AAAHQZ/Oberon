# tests/test_types.py
from oberon.types import (
    Observation,
    ActionResult,
    ActionRequest,
    SubTask,
    AgentResult,
    SandboxResult,
    ToolResult,
    MemorySearchResult,
)


def test_observation_defaults():
    obs = Observation()
    assert obs.get("task") is None
    assert obs.get("sub_results") is None
    assert obs.get("action_result") is None
    assert obs.get("events") is None
    assert obs.get("error") is None


def test_observation_with_task():
    obs = Observation(task="hello")
    assert obs["task"] == "hello"


def test_action_request():
    ar = ActionRequest(type="tool_call", name="bash", params={"command": "ls"})
    assert ar["type"] == "tool_call"
    assert ar["name"] == "bash"


def test_sub_task():
    st = SubTask(
        agent_type="executor", task="run tests", allowed_tools=["bash"], depth=1
    )
    assert st["depth"] == 1


def test_agent_result_done():
    r = AgentResult(
        done=True, output="ok", thought=None, next_action=None, sub_tasks=None
    )
    assert r["done"] is True
    assert r["output"] == "ok"


def test_agent_result_with_sub_tasks():
    st = SubTask(agent_type="executor", task="do", allowed_tools=[], depth=1)
    r = AgentResult(
        done=False, output=None, thought="planning", next_action=None, sub_tasks=[st]
    )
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
    ar = ActionResult(success=True, output="ok", artifacts={b"file.txt": b"content"})
    assert ar["artifacts"][b"file.txt"] == b"content"
