# Oberon

Lightweight Agent Framework — protocol-driven design with pluggable modules.

## Quick Start

```python
from oberon import SystemContext, AgentKernel
from oberon.memory import InMemoryBackend
from oberon.agents import ReactAgent

ctx = SystemContext(memory=InMemoryBackend()).register_agent(ReactAgent)
kernel = AgentKernel(ctx)
result = kernel.run("hello world", agent_type="react")
print(result)  # hello world
```

## Architecture

- **Agent Kernel**: event loop + sub-agent scheduling
- **Memory**: unified interface, pluggable backends (InMemory for v1)
- **Sandbox**: code/file/network execution (Subprocess for v1)
- **Tools**: tool registration with provider-agnostic schema export
- **Skills**: progressive disclosure via Markdown files
- **EventBus**: pub/sub for observability

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```