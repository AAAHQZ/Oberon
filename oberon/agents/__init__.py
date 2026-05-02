# oberon/agents/__init__.py
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.registry import AgentRegistry
from oberon.agents.pool import AgentPool
from oberon.agents.react import ReactAgent
from oberon.agents.planner import PlannerAgent
from oberon.agents.executor import ExecutorAgent

__all__ = ["IAgent", "MAX_SPAWN_DEPTH", "AgentRegistry", "AgentPool",
           "ReactAgent", "PlannerAgent", "ExecutorAgent"]