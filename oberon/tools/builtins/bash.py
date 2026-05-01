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
