from typing import Optional
import re
import uuid
import time
from concurrent.futures import Future, ThreadPoolExecutor
from oberon.context import SystemContext
from oberon.agents.protocol import IAgent, MAX_SPAWN_DEPTH
from oberon.agents.pool import AgentPool
from oberon.types import Observation, ActionRequest, SubTask


class AgentKernel:
    def __init__(self, ctx: SystemContext):
        self.ctx = ctx
        self.pool = AgentPool()
        self._spawn_executor = ThreadPoolExecutor(max_workers=8)

    def run(self, task: str, agent_type: str = "react",
            tool_names=None, timeout: Optional[int] = None):
        """运行 Agent 事件循环并返回最终输出。
        可恢复错误: 封装到 Observation.error，Agent 决定如何处理。
        不可恢复错误: agent.step() 异常直接上抛。
        timeout: 最大秒数，超时抛 TimeoutError。
        """
        m = None
        if (m := re.match(r"^/(\S+)\s*(.*)", task)) and self.ctx.skills:
            skill_name = m.group(1)
            task = m.group(2) or task

        agent = self.ctx.create_agent(agent_type, tool_names)
        agent.depth = 0
        self.pool.add(agent)
        if m and self.ctx.skills:
            self.ctx.skills.activate_by_command(skill_name, agent)

        obs = Observation(task=task)
        deadline = time.time() + timeout if timeout else None
        result = self._run_loop(agent, obs, deadline)
        return result.get("output") if isinstance(result, dict) else result

    def _run_loop(self, agent: IAgent, initial_obs: Observation,
                  deadline: Optional[float] = None):
        obs = initial_obs
        while True:
            if deadline and time.time() > deadline:
                raise TimeoutError("Agent run timed out")
            try:
                result = agent.step(obs)
            except Exception:
                raise
            if result.get("sub_tasks"):
                sub_results = self._spawn_and_wait(
                    agent, result["sub_tasks"], use_threads=True)
                obs = Observation(sub_results=sub_results)
                continue
            if result.get("next_action"):
                action_result = self._execute_action(
                    agent, result["next_action"])
                obs = Observation(action_result=action_result)
                continue
            if result.get("done"):
                return {"output": result.get("output"), "error": None}
            return {"output": result.get("output"), "error": None}

    def _spawn_and_wait(self, parent: IAgent, sub_tasks: list,
                        use_threads: bool = True) -> list:
        results = []
        for st in sub_tasks:
            if st.get("depth", 0) >= MAX_SPAWN_DEPTH:
                err = {"agent_type": st["agent_type"], "task": st["task"],
                       "output": None, "error": "max_spawn_depth_exceeded"}
                if use_threads:
                    f = Future()
                    f.set_result(err)
                    results.append(f)
                else:
                    results.append(err)
            else:
                prefix = st.get("memory_prefix") or \
                         f"sub:{st['agent_type']}:{uuid.uuid4().hex[:8]}"
                sub = self.ctx.create_agent(
                    st["agent_type"], st.get("allowed_tools", []),
                    memory_prefix=prefix)
                sub.depth = st["depth"]
                self.pool.add(sub)
                if use_threads:
                    results.append(
                        self._spawn_executor.submit(
                            self._run_sub_agent, sub, st["task"]))
                else:
                    results.append(self._run_sub_agent(sub, st["task"]))
        if use_threads:
            return [f.result() for f in results]
        return results

    def _run_sub_agent(self, agent: IAgent, task: str) -> dict:
        try:
            obs = Observation(task=task)
            while True:
                result = agent.step(obs)
                if result.get("sub_tasks"):
                    sub_results = self._spawn_and_wait(
                        agent, result["sub_tasks"], use_threads=False)
                    obs = Observation(sub_results=sub_results)
                    continue
                if result.get("next_action"):
                    action_result = self._execute_action(
                        agent, result["next_action"])
                    obs = Observation(action_result=action_result)
                    continue
                if result.get("done"):
                    return {"agent_type": agent.agent_type, "task": task,
                            "output": result.get("output"), "error": None}
                return {"agent_type": agent.agent_type, "task": task,
                        "output": result.get("output"), "error": None}
        except Exception as e:
            return {"agent_type": agent.agent_type, "task": task,
                    "output": None, "error": str(e)}
        finally:
            for aid, a in list(self.pool.all().items()):
                if a is agent:
                    self.pool.remove(aid)
                    break

    def _execute_action(self, agent: IAgent, action: ActionRequest) -> dict:
        if self.ctx.bus:
            self.ctx.bus.publish("action:started", {"action": action})
        try:
            if action["type"] == "tool_call":
                if action["name"] == "use_skill":
                    if self.ctx.skills is None:
                        return {"success": False, "output": None,
                                "error": "skill system not initialized"}
                    skill_name = action["params"]["skill_name"]
                    content = self.ctx.skills.activate(skill_name, agent)
                    return {"success": True, "output": content, "error": None}
                tool = agent.tools.get(action["name"])
                if tool is None:
                    return {"success": False, "output": None,
                            "error": f"tool '{action['name']}' not found"}
                result = tool.execute(**action["params"])
                if self.ctx.bus:
                    self.ctx.bus.publish("action:completed",
                                         {"action": action, "result": result})
                return {"success": True, "output": result.output,
                        "error": result.error,
                        "artifacts": result.artifacts}
            elif action["type"] == "sandbox_exec":
                if self.ctx.sandbox is None:
                    return {"success": False, "output": None,
                            "error": "sandbox not configured"}
                result = self.ctx.sandbox.exec(**action["params"])
                return {"success": result.exit_code == 0,
                        "output": result.stdout, "error": result.stderr,
                        "files": result.files}
            else:
                return {"success": False, "output": None,
                        "error": f"unknown action type: {action['type']}"}
        except Exception as e:
            if self.ctx.bus:
                self.ctx.bus.publish("action:error",
                                     {"action": action, "error": str(e)})
            return {"success": False, "output": None, "error": str(e)}