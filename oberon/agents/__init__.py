# oberon/agents/__init__.py
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.registry import AgentRegistry
from oberon.agents.pool import AgentPool

__all__ = ["IAgent", "MAX_SPAWN_DEPTH", "AgentRegistry", "AgentPool"]