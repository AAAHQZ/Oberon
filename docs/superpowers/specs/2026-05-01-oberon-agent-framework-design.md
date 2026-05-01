# Oberon Agent Framework — Design Spec

## 1. 概述

Oberon 是一个轻量级通用 Agent 框架，核心设计目标：

- **轻量内核**：内核只做调度和路由，不承载业务逻辑
- **松耦合**：协议（ABC）+ 事件总线，模块独立开发、独立替换
- **可替换**：每个协议提供最简实现，用户可自定义替换
- **可扩展**：SystemContext IOC 注入 + Skill 渐进式加载，新能力接入只需实现协议并注册

编程语言：Python。目标场景：通用 Agent 开发框架。

## 2. 架构总览

```
                        SystemContext (IoC 容器)
                        ┌──────────────────────────┐
                        │  memory    sandbox        │
                        │  tools     agents         │
                        │  skills    bus    config  │
                        └──────────┬───────────────┘
                                   │ inject_agent()
                          ┌────────┴────────────┐
                     AgentKernel           create_agent()
                     (调度循环)    ←──────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
     Agent             Agent             Agent
  (planner)          (executor)         (react)
     │                   │                  │
     └─ tools: [todo]    └─ tools: [bash]   └─ tools: [bash, todo]
        memory: 隔离        memory: 隔离       memory: 隔离


        Skill 渐进式加载：

        启动时                              激活时
        ┌──────────────┐                 ┌──────────────────┐
        │ 扫描 SKILL.md  │                 │ 通道1: LLM 匹配    │
        │ 只读元数据     │                 │  use_skill(name)  │
        │ ~100 tokens   │                 │                   │
        └──────┬───────┘                 │ 通道2: 用户调用    │
               │                          │  /skill-name       │
               ▼                          └────────┬───────────┘
        SkillRegistry.catalog                      │
        (元数据索引)                         SkillRegistry.activate()
                                            ├── 加载完整 Markdown
                                            ├── 注入 agent 上下文
                                            └── 预授权声明的工具
```

## 3. 模块设计

### 3.1 核心数据类型

所有模块共享的基础数据类型。

```python
# ---- 动作执行结果：Kernel → Agent ----
class ActionResult(TypedDict, total=False):
    """Kernel 执行 Agent 请求的 next_action 后返回的结果"""
    success: bool
    output: Any
    error: str | None
    artifacts: dict[str, bytes] | None  # 来自 ToolResult
    files: dict[str, bytes] | None      # 来自 SandboxResult

# ---- 观察：Kernel → Agent ----
class Observation(TypedDict, total=False):
    """每次 step() 时 Kernel 传递给 Agent 的输入"""
    task: str | None                    # 初始任务描述（首次 step）
    sub_results: list[dict] | None      # SubAgent 返回的结果列表
    action_result: ActionResult | None  # 上次 next_action 的执行结果
    events: list[dict] | None           # 自上次 step 以来订阅到的事件
    error: str | None                   # 上一步发生的错误（如果有）

# ---- 动作：Agent → Kernel ----
class ActionRequest(TypedDict):
    """Agent 要求 Kernel 执行的下一步动作"""
    type: str                           # "tool_call" | "sandbox_exec"
    name: str                           # 工具名 / sandbox 操作名
    params: dict                        # 动作参数

# ---- Agent 返回：Agent.step() → Kernel ----
class SubTask(TypedDict, total=False):
    agent_type: str
    task: str
    allowed_tools: list[str]
    depth: int                          # 父 agent 的 depth + 1（根 Agent depth=0）
    memory_prefix: str | None           # 指定 SubAgent 的 memory 前缀；None 时 Kernel 自动生成

class AgentResult(TypedDict):
    """Agent.step() 的返回值。sub_tasks / next_action / done 三者互斥：
    当 done=True 时忽略其他字段；否则 sub_tasks 和 next_action 只能有一个非 None。"""
    done: bool
    output: Any
    thought: str | None
    next_action: ActionRequest | None
    sub_tasks: list[SubTask] | None

# ---- 沙箱执行结果 ----
@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int
    files: dict[str, bytes]             # 执行产生的文件 {filename: content}

# ---- 工具执行结果 ----
@dataclass
class ToolResult:
    output: Any
    error: str | None
    artifacts: dict[str, bytes] | None  # 工具产生的文件/图片

# ---- 记忆检索结果 ----
class MemorySearchResult(TypedDict):
    key: str
    value: Any
    score: float                        # 0.0~1.0 相关度
```

### 3.2 Agent 协议 (`agents/protocol.py`)

Agent 是框架的核心抽象。Planner、Executor、ReAct 都是 Agent 的不同实现。

```python
from abc import ABC, abstractmethod

MAX_SPAWN_DEPTH = 4                     # 最大子 Agent 嵌套深度

class IAgent(ABC):
    agent_type: str
    memory: IMemory
    tools: ToolRegistry
    sandbox: ISandbox | None
    context: SystemContext | None
    depth: int                           # 嵌套深度，根=0，由 Kernel 设置
    active_skills: list[str]             # 已激活的 skill 名列表（SkillRegistry 维护）
    system_prompt_extra: str            # 所有激活 skill 拼接后的指令
    auto_approved_tools: set[str]       # 预授权工具并集 — 工具名在此集合中时，Kernel
                                        # 跳过用户确认步骤直接执行（交互模式版本的功能）

    @abstractmethod
    def step(self, obs: Observation) -> AgentResult: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    def system_prompt(self) -> str:
        """组合系统提示词：SystemContext.system_prompt + 所有激活 skill 的指令"""
        base = self.context.system_prompt if self.context else ""
        extra = self.system_prompt_extra
        if base and extra:
            return f"{base}\n\n{extra}"
        return base or extra
```

**IAgent 初始化契约：** `SystemContext.inject_agent()` 通过直接属性赋值设置 `memory`、`tools`、`sandbox`、`context`、`depth`。Agent 子类应在 `__init__` 中只初始化自身状态（如对话历史、规划缓存），不要初始化协议属性。`inject_agent()` 在 `create_agent()` 内部调用，后者先调用 `AgentCls()` 无参构造，再注入。

**Agent 类型的行为描述：**

| Agent | agent_type | step() 行为 | 典型使用场景 |
|-------|------------|-------------|-------------|
| ReactAgent | `"react"` | Thought→Action→Observation 循环。接收 obs → 内部调用 LLM 推理 → 决定下一步调用哪个工具或结束 | 通用交互式任务 |
| PlannerAgent | `"planner"` | 收到 task → 内部调用 LLM 拆解为步骤列表 → 每个步骤作为 SubTask 返回，由 Kernel 分发给 ExecutorAgent 执行 → 收集结果后判断是否完成 | 需要规划的复杂多步任务 |
| ExecutorAgent | `"executor"` | 收到 task → 直接调用指定工具执行 → 返回执行结果。不做推理规划，纯粹的工具调用执行器 | 被 Planner 派发的单一执行步骤 |

**SubAgent 调度与约束：**

- Agent.step() 返回 `sub_tasks` → Kernel spawn 子 Agent → 并发生成 → 收集结果后组装为 `Observation.sub_results` → 回送父 Agent 的下一步 step
- SubAgent 的 memory 默认隔离（独立命名空间 `sub:<agent_type>:<uuid>`）
- **循环防护**：SubTask 携带 `depth` 字段，Kernel spawn 时检查 `depth >= MAX_SPAWN_DEPTH` 则拒绝并返回错误
- SubAgent 结果格式：`[{"agent_type": str, "task": str, "output": Any, "error": str | None}]`

**并发模型：** v1 使用 `concurrent.futures.ThreadPoolExecutor`。Memory 后端需保证 `save/get/forget` 的线程安全（InMemoryBackend 使用 `threading.Lock`）。Agent.step() 在 Kernel 主线程串行执行，仅 SubAgent 并行执行。

### 3.3 SystemContext (`context.py`)

IoC 容器，持有所有可注入的能力组件。Kernel 初始化时配置一次，创建 Agent 时按需注入。

```python
@dataclass
class SystemContext:
    memory: IMemory
    sandbox: ISandbox | None = None
    tools: dict[str, ITool] = field(default_factory=dict)
    agents: dict[str, type[IAgent]] = field(default_factory=dict)
    skills: SkillRegistry | None = None
    skill_search_paths: list[str] = field(default_factory=lambda: [
        ".oberon/skills/",
        "~/.oberon/skills/",
    ])
    system_prompt: str = ""                     # 全局系统提示词（所有 Agent 共享前缀）
    config: dict = field(default_factory=dict)  # 自由扩展配置（日志级别、LLM key 等）
    bus: EventBus | None = None

    def register_agent(self, agent_cls: type[IAgent]) -> "SystemContext":
        """注册 Agent 类型。返回 self 支持链式调用。"""
        self.agents[agent_cls.agent_type] = agent_cls
        return self

    def register_tool(self, tool: ITool) -> "SystemContext":
        """注册工具到全局工具池。返回 self 支持链式调用。"""
        self.tools[tool.name] = tool
        return self

    def inject_agent(self, agent, tool_names=None, memory_prefix=None) -> IAgent:
        """注入 memory/tools/sandbox/context，初始化 depth=0"""
        ...

    def create_agent(self, agent_type, tool_names=None, memory_prefix=None) -> IAgent:
        """AgentCls() + inject_agent()，返回可用的 Agent 实例"""
        ...
    def init_skills(self) -> "SystemContext": ...
```

注入规则：
- memory：默认创建隔离命名空间 `agent:{type}:`
- tools：白名单注入（`tool_names=None` 时注入全局全部工具）
- sandbox：引用注入（共享实例）
- skills：启动时扫描目录，按需激活注入
- system_prompt_extra：由 Skill 激活时注入，IAgent.system_prompt property 负责拼接

### 3.4 记忆模块 (`memory/`)

**协议：**

```python
class IMemory(ABC):
    @abstractmethod
    def save(self, key: str, value: Any, ttl: int | None = None) -> None: ...
    @abstractmethod
    def get(self, key: str) -> Any | None: ...
    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[MemorySearchResult]: ...
    @abstractmethod
    def forget(self, key: str) -> bool: ...
    @abstractmethod
    def clear(self) -> None: ...
```

**设计原则：** 统一接口，Agent 不感知后端差异。底层可插拔：内存、Redis、向量库。

**最简实现：** `InMemoryBackend` — dict 存储 + 简单关键词子串匹配搜索（score=1.0 匹配，0.0 不匹配）。TTL 通过 lazy 检查实现（get 时发现过期则删除并返回 None）。线程安全通过 `threading.Lock` 保护。

**隔离模型：** `MemoryNamespaceView(memory, prefix)` — 实现 `IMemory` 协议的装饰器/代理。底层同一后端、通过 key 前缀做逻辑隔离，零拷贝。构造时接收 `memory: IMemory` 和 `prefix: str`。所有方法（`save/get/search/forget/clear`）自动在 key 上添加/剥离前缀，`search` 返回的 key 已剥离前缀。内存后端（InMemoryBackend）天然支持，无需额外锁。

### 3.5 沙箱模块 (`sandbox/`)

**协议：**

```python
class ISandbox(ABC):
    @abstractmethod
    def exec(self, code: str, language: str = "python",
             timeout: int = 30, env: dict[str, str] | None = None) -> SandboxResult: ...
    @abstractmethod
    def read_file(self, path: str) -> bytes: ...
    @abstractmethod
    def write_file(self, path: str, content: bytes) -> None: ...
    @abstractmethod
    def list_files(self, path: str = ".") -> list[str]: ...
    @abstractmethod
    def delete_file(self, path: str) -> bool: ...

    @abstractmethod
    def http_get(self, url: str, headers: dict[str, str] | None = None,
                 timeout: int = 10) -> dict: ...    # {"status": int, "body": str, "headers": dict}
    @abstractmethod
    def http_post(self, url: str, body: Any,
                  headers: dict[str, str] | None = None,
                  timeout: int = 10) -> dict: ...   # {"status": int, "body": str, "headers": dict}

    @abstractmethod
    def destroy(self) -> None: ...
```

**最简实现：** `SubprocessSandbox` — 不隔离，直接 bash 执行。文件操作基于临时工作目录 `tempfile.mkdtemp()`。HTTP 方法用 `requests` 库实现。`destroy()` 用 `shutil.rmtree()` 清理临时目录。

### 3.6 工具模块 (`tools/`)

**协议：**

```python
class ITool(ABC):
    name: str
    description: str
    parameters: dict              # JSON Schema
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult: ...
```

**注册表：** `ToolRegistry` — 挂在每个 Agent 实例上。

```python
class ToolRegistry:
    def register(self, tool: ITool) -> None: ...
    def unregister(self, name: str) -> None: ...
    def get(self, name: str) -> ITool | None: ...
    def list(self) -> list[ITool]: ...
    def to_openai_schema(self) -> list[dict]: ...
    def to_anthropic_schema(self) -> list[dict]: ...
```

**工具归属：** 每个 Agent 持有独立的 ToolRegistry。通过 SystemContext.inject_agent 时白名单注入。

**内置工具：**

| 工具 | 用途 | 依赖 |
|------|------|------|
| `bash` | 通过沙箱执行 bash 命令 | ISandbox |
| `todo` | 管理任务列表 (add/list/complete) | 本地 JSON 文件 |

### 3.7 事件总线 (`bus.py`)

```python
Event = str    # "agent:started" | "tool:called" | "skill:activated" | "sandbox:exec" | ...

class EventBus:
    def subscribe(self, event: Event, handler: Callable[[dict], None]) -> None: ...
    def publish(self, event: Event, payload: dict) -> None: ...
    def unsubscribe(self, event: Event, handler: Callable) -> None: ...
```

极简同步实现。事件命名约定：`"模块:动作"`。支持 `"*"` 通配订阅。v1 用途：观测/日志钩子（无持久化、无重试）。推迟到 v2 扩展为异步/Redis pub-sub。

### 3.8 Skill 模块 (`skills/`)

**核心理念：** 渐进式披露 + 动态上下文加载。启动时只读元数据（~100 tokens），激活时才注入完整指令。

**Skill 文件格式（子目录 + SKILL.md）：**

```markdown
---
name: code-reviewer
description: Review code changes against project standards and best practices
tools: [bash, read_file, grep]
auto_approve: true
---

# Code Reviewer

## System Prompt Injection
You are a code reviewer. When activated:
1. Read the diff or changed files using `read_file`
2. Run linters and tests using `bash`
3. Check against the rules in `rules.txt`
4. Output a structured review: Severity, File, Line, Issue, Suggestion

## Constraints
- Do NOT modify any files — review only
- Maximum 3 review rounds per session
```

**协议：**

```python
@dataclass
class SkillMetadata:
    """启动时加载的轻量元数据，~100 tokens"""
    name: str
    description: str
    tools: list[str]
    auto_approve: bool = False
    path: str = ""                  # SKILL.md 文件路径
    resource_dir: str = ""          # Skill 子目录

class ISkillLoader(ABC):
    @abstractmethod
    def scan(self, search_paths: list[str]) -> list[SkillMetadata]: ...
    @abstractmethod
    def load(self, name: str) -> str: ...
```

**最简实现：** `FileSkillLoader` — 递归扫描目录查找 `SKILL.md`，用 `re` + `yaml.safe_load` 解析 YAML frontmatter。`load()` 返回文件全文。

**SkillRegistry：**

```python
class SkillRegistry:
    catalog: dict[str, SkillMetadata]              # 已发现的 skill 元数据
    active: dict[str, str]                          # 已激活 skill {name: full_content}
    _lock: threading.Lock                           # 保护 active/catalog 等内部状态的并发访问

    def __init__(self, loader: ISkillLoader, search_paths: list[str]): ...

    def discover(self) -> None: ...                 # 启动时扫描，缓存元数据
    def to_llm_schema(self) -> dict: ...            # 导出 use_skill 工具给 LLM
    def activate(self, name: str, agent: IAgent) -> str:
        """LLM 通过 use_skill 工具触发。加载 → 注入 → 返回完整指令内容。"""
        ...

    def activate_by_command(self, name: str, agent: IAgent) -> str:
        """用户显式 /skill-name 触发。与 activate() 行为相同，额外发布
        bus 事件 'skill:activated_by_user' 供观测/审计。"""
        ...
    def deactivate(self, name: str, agent: IAgent) -> None: ...
```

**激活时：**
1. 若 skill 已在 `active` dict 中，直接返回（幂等）
2. 加载完整 SKILL.md 内容 → 存入 `active` dict
3. 将 skill 名加入 `agent.active_skills`
4. 重建 `agent.system_prompt_extra`：将 `active` dict 中所有 skill 的完整内容按激活顺序拼接
5. 若 `auto_approve: true`，将 `skill.tools` 加入 `agent.auto_approved_tools`（并集）

> **线程安全约定：** activate/deactivate 方法修改 agent 属性（active_skills、system_prompt_extra、auto_approved_tools）时假设同一 agent 只被单线程操作。此约束由 Kernel 的每 Agent 单线程事件循环保证。多 Agent 并发激活各自 skill 是安全的（SkillRegistry 内部用 `_lock` 保护共享状态）。

**停用时：**
1. 从 `active` dict 移除该 skill 的内容
2. 从 `agent.active_skills` 移除该 skill 名
3. 重建 `agent.system_prompt_extra`：拼接剩余 active skill 的内容（若全部停用则置空）
4. 重建 `agent.auto_approved_tools`：遍历剩余 active skill，收集所有 `auto_approve: true` 的 skill 声明的工具，取并集

**错误处理：** `activate()` 时如果 skill 不存在 → `KeyError`。SKILL.md 格式无效 → `ValueError` 并附原文件路径，不中断 Agent 运行。

**use_skill 工具注入：** `SystemContext.inject_agent()` 在注入 tools 后，检查 `context.skills` 是否存在。若存在，则自动在 Agent 的 ToolRegistry 中注册一个虚拟的 `use_skill` 工具（由 `SkillRegistry.to_llm_schema()` 生成 schema），Kernel 的 `_execute_action` 拦截名为 `use_skill` 的 tool_call 并路由到 `SkillRegistry.activate()`。

**目录结构：**

```
skills/
├── code-reviewer/
│   ├── SKILL.md
│   └── rules.txt
└── pdf-processor/
    ├── SKILL.md
    └── templates/
        └── report.html
```

### 3.9 AgentPool (`agents/pool.py`)

管理运行中的 Agent 实例及其生命周期。

```python
class AgentPool:
    """Agent 实例池。线程安全（内部用 threading.Lock 保护）。"""
    def __init__(self):
        self._agents: dict[str, IAgent] = {}
        self._lock = threading.Lock()

    def add(self, agent: IAgent) -> str:
        """分配唯一 ID，加入池。若 agent 无 agent_type → ValueError。"""
        if not getattr(agent, "agent_type", None):
            raise ValueError("Agent must have a non-empty agent_type")
        agent_id = f"{agent.agent_type}:{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._agents[agent_id] = agent
        return agent_id

    def get(self, agent_id: str) -> IAgent | None:
        with self._lock:
            return self._agents.get(agent_id)

    def remove(self, agent_id: str) -> None:
        """移除 Agent，调用 agent.reset() 清理资源"""
        with self._lock:
            agent = self._agents.pop(agent_id, None)
        if agent:
            agent.reset()
    def list_by_type(self, agent_type: str) -> list[str]: ...
    def all(self) -> dict[str, IAgent]: ...
    @property
    def count(self) -> int: ...
```

### 3.10 AgentKernel (`kernel.py`)

只做三件事：状态管理、事件路由、Agent 生命周期。

```python
class AgentKernel:
    def __init__(self, ctx: SystemContext):
        self.ctx = ctx
        self.pool = AgentPool()
        self._spawn_executor = ThreadPoolExecutor(max_workers=8)

    def run(self, task: str, agent_type: str = "react",
            tool_names: list[str] | None = None,
            timeout: int | None = None) -> Any:
        """运行 Agent 事件循环并返回最终输出。

        返回: AgentResult.output 的值（类型由 Agent 实现决定）。

        异常策略:
        - 可恢复错误（工具失败、沙箱超时等）: 封装到 Observation.error，
          Agent 通过 step() 决定如何处理，循环继续。
        - 不可恢复错误（agent.step() 抛异常、SystemContext 未初始化）:
          直接上抛，终止循环。

        timeout: 整个事件循环的最大执行秒数（None = 无限制）。
                 超时时抛出 TimeoutError。
        """
        # 0. 检测 /skill-name 命令 → SkillRegistry.activate_by_command
        # 1. create_agent → pool.add → 设置 depth=0（根 Agent）
        # 2. 事件循环（step → sub_tasks → spawn → collect → step...）
```

**事件循环流程：**

```
obs = Observation(task=task)
deadline = time.time() + timeout if timeout else None

while True:
    if deadline and time.time() > deadline:
        raise TimeoutError(f"Agent '{agent_type}' exceeded timeout of {timeout}s")

    try:
        result = agent.step(obs)       # Agent 产生下一步
    except Exception:
        raise  # agent.step() 异常属于不可恢复错误

    if result.get("sub_tasks"):
        sub_results = self._spawn_and_wait(agent, result["sub_tasks"],
                                           use_threads=True)
        obs = Observation(sub_results=sub_results)
        continue

    if result.get("next_action"):
        action_result = self._execute_action(agent, result["next_action"])
        obs = Observation(action_result=action_result)
        continue

    if result.get("done"):
        return result["output"]

    # sub_tasks / next_action / done 互斥，三者都不满足时视为 done
    return result.get("output")
```

**SubAgent 并发生成逻辑：**

```python
def _spawn_and_wait(self, parent: IAgent, sub_tasks: list[SubTask],
                    use_threads: bool = True) -> list[dict]:
    """并发生成子 Agent 并等待全部完成。
    顶层的 run() 使用线程池并行；嵌套的 _run_sub_agent 使用串行以避免死锁。"""
    results = []
    for st in sub_tasks:
        if st.get("depth", 0) >= MAX_SPAWN_DEPTH:
            err = {"agent_type": st["agent_type"], "task": st["task"],
                   "output": None, "error": "max_spawn_depth_exceeded"}
            if use_threads:
                f: Future = Future()
                f.set_result(err)
                results.append(f)
            else:
                results.append(err)
        else:
            prefix = st.get("memory_prefix") or f"sub:{st['agent_type']}:{uuid.uuid4().hex[:8]}"
            sub = self.ctx.create_agent(st["agent_type"], st.get("allowed_tools", []),
                                        memory_prefix=prefix)
            sub.depth = st["depth"]
            self.pool.add(sub)
            if use_threads:
                results.append(
                    self._spawn_executor.submit(self._run_sub_agent, sub, st["task"])
                )
            else:
                results.append(self._run_sub_agent(sub, st["task"]))
    if use_threads:
        return [f.result() for f in results]
    return results

def _run_sub_agent(self, agent: IAgent, task: str) -> dict:
    """在独立线程中运行子 Agent。嵌套 sub-sub-agent 使用串行生成避免死锁。"""
    agent_id = None  # 需要从 pool 中查找
    try:
        obs = Observation(task=task)
        while True:
            result = agent.step(obs)
            if result.sub_tasks:
                # 嵌套生成使用串行（use_threads=False）避免死锁
                sub_results = self._spawn_and_wait(agent, result.sub_tasks,
                                                   use_threads=False)
                obs = Observation(sub_results=sub_results)
                continue
            if result.next_action:
                action_result = self._execute_action(agent, result.next_action)
                obs = Observation(action_result=action_result)
                continue
            if result.done:
                return {"agent_type": agent.agent_type, "task": task,
                        "output": result.output, "error": None}
            return {"agent_type": agent.agent_type, "task": task,
                    "output": result.output, "error": None}
    except Exception as e:
        return {"agent_type": agent.agent_type, "task": task,
                "output": None, "error": str(e)}
    finally:
        # 清理：从池中移除此子 Agent
        for aid, a in list(self.pool.all().items()):
            if a is agent:
                self.pool.remove(aid)
                break
```

**动作执行逻辑：**

```python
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
                self.ctx.bus.publish("action:completed", {"action": action, "result": result})
            return {"success": True, "output": result.output, "error": result.error,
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
            self.ctx.bus.publish("action:error", {"action": action, "error": str(e)})
        return {"success": False, "output": None, "error": str(e)}
```

## 4. LLM 集成预留

LLM 集成不属于本 spec 范围，将在独立的设计文档中定义。本 spec 仅预留接口：

| 预留点 | 位置 | 用途 |
|--------|------|------|
| `ToolRegistry.to_openai_schema()` | tools/registry.py | 导出 OpenAI function calling 格式的工具列表 |
| `ToolRegistry.to_anthropic_schema()` | tools/registry.py | 导出 Anthropic tool use 格式的工具列表 |
| `SkillRegistry.to_llm_schema()` | skills/registry.py | 导出 `use_skill` 工具供 LLM 匹配 skill |
| `IAgent.system_prompt` | agents/protocol.py | 完整系统提示词（含 skill 注入） |
| `SystemContext.config` | context.py | LLM API key、model 名称等配置 |
| `IAgent.step(obs) → AgentResult` | agents/protocol.py | Agent 内部需解析 LLM 响应为结构化 AgentResult |

Agent 实现（ReactAgent / PlannerAgent / ExecutorAgent）在 v1 中只做简单的 stub 实现：
- **ReactAgent.step()** 首个迭代返回 `AgentResult(done=True, output=obs["task"])`
- **PlannerAgent.step()** 直接拆解 task 为 1 个 SubTask，交给 Executor
- **ExecutorAgent.step()** 直接调用第一个可用 tool 执行

LLM 集成 spec 将替换这些 stub 为完整的 LLM 调用逻辑。

## 5. 错误处理

**通用策略：** Kernel 不吞异常。每个模块的异常分两类处理。

| 异常类型 | 处理方式 | 示例 |
|---------|---------|------|
| 可恢复 | Kernel 捕获，封装为 `Observation.error`，继续事件循环，让 Agent 决定如何处理 | 工具超时、沙箱执行失败、SubAgent spawn 被拒 |
| 不可恢复 | 向上抛出，终止事件循环 | `agent.step()` 本身抛异常（Agent 内部逻辑错误）、SystemContext 未初始化 |

**各模块错误约定：**

| 模块 | 方法 | 错误条件 | 行为 |
|------|------|---------|------|
| IMemory | `get(key)` | key 不存在 | 返回 `None`（不抛异常） |
| IMemory | `save(key)` | key 已存在 | 覆盖（不抛异常） |
| ISandbox | `exec()` | 超时 | 返回 `SandboxResult(exit_code=-1, stderr="timeout")` |
| ISandbox | `exec()` | 语言不支持 | `ValueError` |
| ISandbox | `read_file(path)` | 文件不存在 | `FileNotFoundError` |
| ITool | `execute()` | 参数错误/执行失败 | 返回 `ToolResult(error=msg)`（工具自己决定不抛） |
| SkillLoader | `load(name)` | skill 不存在 | `KeyError` |
| SkillLoader | `scan()` | SKILL.md 格式无效 | 跳过该文件，发 `skill:parse_error` 事件，继续扫描 |
| AgentPool | `add(agent)` | agent 无 agent_type | `ValueError` |
| Kernel | `_spawn_and_wait()` | 深度超限 | 返回 `{"error": "max_spawn_depth_exceeded"}`，不 spawn |
| Kernel | `_spawn_and_wait()` | 子 Agent 运行异常 | 异常信息封装在 sub_result 的 `error` 字段中 |

## 6. 目录结构

```
oberon/
├── oberon/
│   ├── kernel.py
│   ├── bus.py
│   ├── context.py
│   ├── agents/
│   │   ├── protocol.py
│   │   ├── react.py
│   │   ├── planner.py
│   │   ├── executor.py
│   │   ├── registry.py
│   │   └── pool.py
│   ├── memory/
│   │   ├── protocol.py
│   │   ├── in_memory.py
│   │   └── namespace.py
│   ├── sandbox/
│   │   ├── protocol.py
│   │   └── subprocess.py
│   ├── tools/
│   │   ├── protocol.py
│   │   ├── registry.py
│   │   └── builtins/
│   │       ├── bash.py
│   │       └── todo.py
│   └── skills/
│       ├── protocol.py
│       ├── loader.py
│       └── registry.py
├── skills/                          # 项目级 skill 存放
├── tests/
├── examples/
│   └── hello_agent.py
├── pyproject.toml
└── README.md
```

## 7. 使用示例

```python
from oberon import SystemContext, AgentKernel
from oberon.memory import InMemoryBackend
from oberon.sandbox import SubprocessSandbox
from oberon.agents import ReactAgent, PlannerAgent, ExecutorAgent
from oberon.tools.builtins import BashTool, TodoTool

# 1. 配置系统上下文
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
 .register_tool(TodoTool())
 .init_skills())

# 2. 创建内核
kernel = AgentKernel(ctx)

# 3. 运行：LLM 自动匹配或 /skill 触发
result = kernel.run("创建一个 Python 项目骨架",
                     agent_type="planner",
                     tool_names=["todo", "bash"])

# 用户显式调用 skill
result = kernel.run("/code-reviewer 审查最近的改动",
                     agent_type="react",
                     tool_names=["bash"])
```

## 8. 设计原则

1. **协议定义边界**：ABC 定义模块契约，实现不感知调用方
2. **最简实现先行**：每个模块用最简实现跑通流程，后续替换不改协议
3. **内核只做调度**：Kernel 不参与决策逻辑，只做事件循环和 Agent 生命周期管理
4. **工具归属 Agent**：每个 Agent 持有独立工具集，白名单注入
5. **Memory 默认隔离**：SubAgent 默认拥有独立命名空间
6. **Skill 渐进式加载**：启动时只读元数据，激活时才注入完整指令
7. **错误不吞噬**：可恢复错误通过 Observation.error 回传给 Agent 决策；不可恢复错误直接上抛
