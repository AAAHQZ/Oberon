# tests/test_context.py
import pytest
import os
from oberon.context import SystemContext
from oberon.memory.in_memory import InMemoryBackend
from oberon.memory.namespace import MemoryNamespaceView
from oberon.sandbox.subprocess import SubprocessSandbox
from oberon.agents.react import ReactAgent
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
        sandbox = SubprocessSandbox()
        ctx = SystemContext(memory=InMemoryBackend())
        ctx.register_agent(ReactAgent)
        ctx.register_tool(TodoTool())
        ctx.register_tool(BashTool(sandbox))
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
        sandbox = SubprocessSandbox()
        ctx = SystemContext(memory=InMemoryBackend(), sandbox=sandbox,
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