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
    sandbox = SubprocessSandbox()
    return (SystemContext(
        memory=InMemoryBackend(),
        sandbox=sandbox,
    )
     .register_agent(ReactAgent)
     .register_agent(PlannerAgent)
     .register_agent(ExecutorAgent)
     .register_tool(TodoTool())
     .register_tool(BashTool(sandbox)))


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

    def test_run_executor_has_tools(self, ctx):
        kernel = AgentKernel(ctx)
        result = kernel.run("echo hello", agent_type="executor",
                           tool_names=["bash"])
        assert result is not None