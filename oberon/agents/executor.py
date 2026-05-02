# oberon/agents/executor.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult


class ExecutorAgent(IAgent):
    agent_type = "executor"

    def __init__(self):
        self.was_reset = False

    def step(self, obs: Observation) -> AgentResult:
        if obs.get("action_result"):
            return AgentResult(done=True, output=obs["action_result"].get("output", ""))

        tools = self.tools.list()
        if not tools:
            return AgentResult(done=True, output="no tools available")

        tool = tools[0]
        task = obs.get("task", "")
        params = {"command": task} if hasattr(tool, "name") and tool.name == "bash" else {}
        result = tool.execute(**params)
        return AgentResult(done=True, output=result.output)

    def reset(self) -> None:
        self.was_reset = True