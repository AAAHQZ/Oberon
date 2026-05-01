# oberon/agents/executor.py
from oberon.agents.protocol import IAgent
from oberon.types import Observation, AgentResult, ActionRequest


class ExecutorAgent(IAgent):
    agent_type = "executor"

    def __init__(self):
        self.was_reset = False

    def step(self, obs: Observation) -> AgentResult:
        # If we received an action result from a previous tool call, return it
        if obs.get("action_result"):
            return AgentResult(done=True, output=obs["action_result"].get("output", ""))

        # Get available tools
        tools = self.tools.list()
        if not tools:
            return AgentResult(done=True, output="no tools available")

        # Execute the first tool and return the result
        tool = tools[0]
        result = tool.execute()
        return AgentResult(done=True, output=result.output)

    def reset(self) -> None:
        self.was_reset = True