# oberon/agents/protocol.py
from abc import ABC, abstractmethod
from typing import Any
from oberon.types import Observation, AgentResult

MAX_SPAWN_DEPTH = 4


class IAgent(ABC):
    agent_type: str = ""
    memory = None
    tools = None
    sandbox = None
    context = None
    depth: int = 0
    active_skills: list = []
    system_prompt_extra: str = ""
    auto_approved_tools: set = set()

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