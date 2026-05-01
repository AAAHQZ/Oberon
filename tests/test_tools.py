# tests/test_tools.py
import pytest
import os
from oberon.tools.protocol import ITool, ToolResult
from oberon.tools.registry import ToolRegistry

class EchoTool(ITool):
    name = "echo"
    description = "Echoes input"
    parameters = {"type": "object", "properties": {"msg": {"type": "string"}},
                  "required": ["msg"]}

    def execute(self, msg: str = "") -> ToolResult:
        return ToolResult(output=f"echo: {msg}")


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
        reg.unregister("nonexistent")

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
        assert result.error is not None


class TestTodoTool:
    def test_add_and_list(self, temp_dir):
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="add", task="Buy milk")
        assert "Added" in result.output
        result = tool.execute(action="list")
        assert "Buy milk" in result.output

    def test_complete(self, temp_dir):
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        tool.execute(action="add", task="Write tests")
        result = tool.execute(action="complete", task="Write tests")
        assert "Completed" in result.output

    def test_complete_nonexistent(self, temp_dir):
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="complete", task="Does not exist")
        assert result.error is not None

    def test_empty_list(self, temp_dir):
        path = os.path.join(temp_dir, "todos.json")
        tool = TodoTool(path)
        result = tool.execute(action="list")
        assert "(empty)" in result.output
