import json
import os
from typing import Optional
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

    def _read(self):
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
