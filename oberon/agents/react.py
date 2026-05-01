# oberon/agents/react.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult


class ReactAgent(IAgent):
    agent_type = "react"

    def __init__(self):
        self.was_reset = False

    def step(self, obs: Observation) -> AgentResult:
        return AgentResult(done=True, output=obs.get("task", ""))

    def reset(self) -> None:
        self.was_reset = True