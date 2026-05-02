# examples/hello_agent.py
"""
Oberon Hello Agent — Minimal example demonstrating the full stack.
"""
from oberon.context import SystemContext
from oberon.kernel import AgentKernel
from oberon.memory import InMemoryBackend
from oberon.sandbox import SubprocessSandbox
from oberon.agents import ReactAgent, PlannerAgent, ExecutorAgent
from oberon.tools.builtins import BashTool, TodoTool


def main():
    sandbox = SubprocessSandbox()
    ctx = (SystemContext(
        memory=InMemoryBackend(),
        sandbox=sandbox,
        system_prompt="You are a helpful assistant.",
    )
     .register_agent(ReactAgent)
     .register_agent(PlannerAgent)
     .register_agent(ExecutorAgent)
     .register_tool(BashTool(sandbox))
     .register_tool(TodoTool()))

    kernel = AgentKernel(ctx)

    print("=== ReactAgent: simple response ===")
    result = kernel.run("hello world", agent_type="react")
    print(f"Result: {result}")

    print("\n=== ExecutorAgent: bash tool ===")
    result = kernel.run("echo Hello from sandbox!",
                        agent_type="executor",
                        tool_names=["bash"])
    print(f"Result: {result}")

    print("\n=== TodoTool: list tasks ===")
    todo = TodoTool()
    result = todo.execute(action="list")
    print(f"Result: {result.output}")

    print("\n=== PlannerAgent: task decomposition ===")
    result = kernel.run("analyze requirements", agent_type="planner")
    print(f"Result: {result}")

    sandbox.destroy()
    print("\nDone.")


if __name__ == "__main__":
    main()