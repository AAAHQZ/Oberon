# tests/test_agents.py
import pytest
import threading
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
        class BadAgent:
            agent_type = ""
        with pytest.raises(ValueError):
            pool.add(BadAgent())

    def test_remove_calls_reset(self):
        from oberon.agents.react import ReactAgent
        pool = AgentPool()
        agent = ReactAgent()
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
        obs2 = Observation(sub_results=[
            {"agent_type": "executor", "task": "build", "output": "built", "error": None}
        ])
        result2 = agent.step(obs2)
        assert result2["done"] is True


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