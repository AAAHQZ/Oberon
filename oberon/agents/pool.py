# oberon/agents/pool.py
import uuid
import threading
from typing import Dict, Optional
from oberon.agents.protocol import IAgent


class AgentPool:
    def __init__(self):
        self._agents: Dict[str, IAgent] = {}
        self._lock = threading.Lock()

    def add(self, agent: IAgent) -> str:
        if not getattr(agent, "agent_type", None):
            raise ValueError("Agent must have a non-empty agent_type")
        agent_id = f"{agent.agent_type}:{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._agents[agent_id] = agent
        return agent_id

    def get(self, agent_id: str) -> Optional[IAgent]:
        with self._lock:
            return self._agents.get(agent_id)

    def remove(self, agent_id: str) -> None:
        with self._lock:
            agent = self._agents.pop(agent_id, None)
        if agent:
            agent.reset()

    def list_by_type(self, agent_type: str) -> list:
        with self._lock:
            return [aid for aid, a in self._agents.items()
                    if a.agent_type == agent_type]

    def all(self) -> Dict[str, IAgent]:
        with self._lock:
            return dict(self._agents)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._agents)