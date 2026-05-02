from typing import Optional, Dict, List
from oberon.memory.protocol import IMemory
from oberon.memory.namespace import MemoryNamespaceView
from oberon.sandbox.protocol import ISandbox
from oberon.tools.protocol import ITool
from oberon.tools.registry import ToolRegistry
from oberon.agents.protocol import IAgent
from oberon.bus import EventBus
from oberon.skills.loader import FileSkillLoader
from oberon.skills.registry import SkillRegistry


class SystemContext:
    def __init__(self, memory: IMemory,
                 sandbox: Optional[ISandbox] = None,
                 tools: Optional[Dict[str, ITool]] = None,
                 agents: Optional[Dict[str, type]] = None,
                 skills: Optional[SkillRegistry] = None,
                 skill_search_paths: Optional[List[str]] = None,
                 system_prompt: str = "",
                 config: Optional[Dict] = None,
                 bus: Optional[EventBus] = None):
        self.memory = memory
        self.sandbox = sandbox
        self.tools = tools or {}
        self.agents = agents or {}
        self.skills = skills
        self.skill_search_paths = skill_search_paths or [".oberon/skills/", "~/.oberon/skills/"]
        self.system_prompt = system_prompt
        self.config = config or {}
        self.bus = bus

    def register_agent(self, agent_cls: type) -> "SystemContext":
        self.agents[agent_cls.agent_type] = agent_cls
        return self

    def register_tool(self, tool: ITool) -> "SystemContext":
        self.tools[tool.name] = tool
        return self

    def init_skills(self) -> "SystemContext":
        self.skills = SkillRegistry(FileSkillLoader(), self.skill_search_paths)
        self.skills.discover()
        return self

    def inject_agent(self, agent: IAgent,
                     tool_names: Optional[List[str]] = None,
                     memory_prefix: Optional[str] = None) -> IAgent:
        if memory_prefix is None:
            memory_prefix = f"agent:{agent.agent_type}:"
        agent.memory = MemoryNamespaceView(self.memory, prefix=memory_prefix)
        agent.sandbox = self.sandbox
        agent.context = self
        agent.depth = 0
        names = tool_names or list(self.tools.keys())
        agent.tools = ToolRegistry()
        for name in names:
            if name in self.tools:
                agent.tools.register(self.tools[name])
        if self.skills:
            use_skill_tool = _UseSkillTool(self.skills, agent)
            agent.tools.register(use_skill_tool)
        return agent

    def create_agent(self, agent_type: str,
                     tool_names: Optional[List[str]] = None,
                     memory_prefix: Optional[str] = None) -> IAgent:
        cls = self.agents.get(agent_type)
        if cls is None:
            raise KeyError(f"Unknown agent type: {agent_type}")
        agent = cls()
        return self.inject_agent(agent, tool_names, memory_prefix)


class _UseSkillTool:
    name = "use_skill"
    description = "Activate a skill to get specialized instructions"
    parameters = {
        "type": "object",
        "properties": {
            "skill_name": {"type": "string", "description": "Skill name"}
        },
        "required": ["skill_name"]
    }

    def __init__(self, skill_registry, agent):
        self._reg = skill_registry
        self._agent = agent

    def execute(self, skill_name: str = "") -> None:
        from oberon.tools.protocol import ToolResult
        content = self._reg.activate(skill_name, self._agent)
        return ToolResult(output=content)