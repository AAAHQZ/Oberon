from typing import List, Dict, Optional
from oberon.tools.protocol import ITool


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, ITool] = {}

    def register(self, tool: ITool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[ITool]:
        return self._tools.get(name)

    def list(self) -> List[ITool]:
        return list(self._tools.values())

    def to_openai_schema(self) -> List[dict]:
        return [{"type": "function", "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }} for t in self._tools.values()]

    def to_anthropic_schema(self) -> List[dict]:
        return [{"name": t.name, "description": t.description,
                 "input_schema": t.parameters} for t in self._tools.values()]
