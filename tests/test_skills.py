# tests/test_skills.py
import pytest
import os
from oberon.skills.protocol import ISkillLoader, SkillMetadata
from oberon.skills.loader import FileSkillLoader
from oberon.skills.registry import SkillRegistry
from oberon.agents.react import ReactAgent
from oberon.memory.in_memory import InMemoryBackend
from oberon.tools.registry import ToolRegistry


@pytest.fixture
def skill_dir():
    return os.path.join(os.path.dirname(__file__), "fixtures", "skills")


class TestFileSkillLoader:
    def test_scan_discovers_skill(self, skill_dir):
        loader = FileSkillLoader()
        skills = loader.scan([skill_dir])
        names = [s.name for s in skills]
        assert "code-reviewer" in names

    def test_scan_parses_metadata(self, skill_dir):
        loader = FileSkillLoader()
        skills = loader.scan([skill_dir])
        cr = next(s for s in skills if s.name == "code-reviewer")
        assert cr.description == "Review code changes against project standards and best practices"
        assert cr.tools == ["bash", "read_file"]
        assert cr.auto_approve is True

    def test_load_returns_full_content(self, skill_dir):
        loader = FileSkillLoader()
        loader.scan([skill_dir])
        content = loader.load("code-reviewer")
        assert "# Code Reviewer" in content
        assert "## Instructions" in content

    def test_load_nonexistent_raises_keyerror(self, skill_dir):
        loader = FileSkillLoader()
        loader.scan([skill_dir])
        with pytest.raises(KeyError):
            loader.load("nonexistent")


class TestSkillRegistry:
    def test_discover(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        assert "code-reviewer" in reg.catalog

    def test_activate(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.active_skills = []
        agent.system_prompt_extra = ""
        agent.auto_approved_tools = set()
        content = reg.activate("code-reviewer", agent)
        assert "# Code Reviewer" in content
        assert "code-reviewer" in agent.active_skills
        assert "code-reviewer" in reg.active
        assert agent.system_prompt_extra != ""
        assert "bash" in agent.auto_approved_tools

    def test_deactivate(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.active_skills = []
        agent.system_prompt_extra = ""
        agent.auto_approved_tools = set()
        reg.activate("code-reviewer", agent)
        reg.deactivate("code-reviewer", agent)
        assert "code-reviewer" not in agent.active_skills
        assert agent.system_prompt_extra == ""

    def test_activate_nonexistent_raises_keyerror(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        with pytest.raises(KeyError):
            reg.activate("nonexistent", agent)

    def test_activate_idempotent(self, skill_dir):
        loader = FileSkillLoader()
        reg = SkillRegistry(loader, [skill_dir])
        reg.discover()
        agent = ReactAgent()
        agent.memory = InMemoryBackend()
        agent.tools = ToolRegistry()
        agent.active_skills = []
        agent.system_prompt_extra = ""
        agent.auto_approved_tools = set()
        c1 = reg.activate("code-reviewer", agent)
        c2 = reg.activate("code-reviewer", agent)
        assert c1 == c2  # same content