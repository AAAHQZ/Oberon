from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Dict


@dataclass
class ToolResult:
    output: Any = None
    error: Optional[str] = None
    artifacts: Optional[Dict[str, bytes]] = None


class ITool(ABC):
    name: str
    description: str
    parameters: dict

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult: ...
