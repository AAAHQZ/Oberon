import threading
from oberon.skills.protocol import ISkillLoader
from oberon.agents.protocol import IAgent


class SkillRegistry:
    """Skill 注册表。activate/deactivate 修改 agent 属性时假定
    同一 agent 只被单线程操作（由 Kernel 的每 Agent 单线程事件循环保证）。
    多 Agent 并发激活各自 skill 是安全的（_lock 保护内部共享状态）。"""
    def __init__(self, loader: ISkillLoader, search_paths: list):
        self.loader = loader
        self.search_paths = search_paths
        self.catalog: dict = {}
        self.active: dict = {}
        self._lock = threading.Lock()

    def discover(self) -> None:
        for meta in self.loader.scan(self.search_paths):
            self.catalog[meta.name] = meta

    def to_llm_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "use_skill",
                "description": "Activate a skill for specialized instructions",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "enum": list(self.catalog.keys()),
                            "description": "Name of the skill to activate"
                        }
                    },
                    "required": ["skill_name"]
                }
            }
        }

    def activate(self, name: str, agent: IAgent) -> str:
        with self._lock:
            if name not in self.catalog:
                raise KeyError(f"Skill not found: {name}")
            if name in self.active:
                return self.active[name]
            content = self.loader.load(name)
            self.active[name] = content
            agent.active_skills.append(name)
            self._rebuild_prompt(agent)
            self._rebuild_approved_tools(agent)
            return content

    def activate_by_command(self, name: str, agent: IAgent) -> str:
        result = self.activate(name, agent)
        if agent.context and agent.context.bus:
            agent.context.bus.publish("skill:activated_by_user", {"skill": name})
        return result

    def deactivate(self, name: str, agent: IAgent) -> None:
        with self._lock:
            self.active.pop(name, None)
            if name in agent.active_skills:
                agent.active_skills.remove(name)
            self._rebuild_prompt(agent)
            self._rebuild_approved_tools(agent)

    def _rebuild_prompt(self, agent: IAgent) -> None:
        parts = [self.active[n] for n in agent.active_skills
                 if n in self.active]
        agent.system_prompt_extra = "\n\n".join(parts)

    def _rebuild_approved_tools(self, agent: IAgent) -> None:
        tools = set()
        for name in agent.active_skills:
            meta = self.catalog.get(name)
            if meta and meta.auto_approve:
                tools.update(meta.tools)
        agent.auto_approved_tools = tools