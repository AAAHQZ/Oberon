# oberon/agents/planner.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult, SubTask


class PlannerAgent(IAgent):
    agent_type = "planner"

    def __init__(self):
        self.was_reset = False
        self._submitted = False

    def step(self, obs: Observation) -> AgentResult:
        if obs.get("sub_results"):
            outputs = [r.get("output") or "" for r in obs["sub_results"]]
            return AgentResult(done=True, output="\n".join(outputs))
        if not self._submitted:
            self._submitted = True
            sub = SubTask(agent_type="executor", task=obs.get("task", ""),
                          allowed_tools=[], depth=self.depth + 1)
            return AgentResult(done=False, output=None, thought=None,
                               sub_tasks=[sub])
        return AgentResult(done=True, output="nothing to do")

    def reset(self) -> None:
        self.was_reset = True
        self._submitted = False