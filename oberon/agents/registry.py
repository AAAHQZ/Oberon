# oberon/agents/registry.py
from typing import Type, Dict, List, Optional
from oberon.agents.protocol import IAgent


class AgentRegistry:
    def __init__(self):
        self._agents: Dict[str, Type[IAgent]] = {}

    def register(self, agent_cls: Type[IAgent]) -> None:
        self._agents[agent_cls.agent_type] = agent_cls

    def get(self, agent_type: str) -> Optional[Type[IAgent]]:
        return self._agents.get(agent_type)

    def list_types(self) -> List[str]:
        return list(self._agents.keys())