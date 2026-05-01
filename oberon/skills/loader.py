import os
import re
import json as json_mod
from typing import Optional, Dict, List, Any
from oberon.skills.protocol import SkillMetadata, ISkillLoader


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Parse simple YAML key-value pairs (no nesting)."""
    result = {}
    for line in text.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if ':' in line:
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip()
            # Boolean
            if value.lower() == 'true':
                result[key] = True
            elif value.lower() == 'false':
                result[key] = False
            # Number
            elif value.isdigit():
                result[key] = int(value)
            # List: [item1, item2]
            elif value.startswith('[') and value.endswith(']'):
                items = value[1:-1].split(',')
                result[key] = [s.strip() for s in items]
            # Quoted string
            elif (value.startswith('"') and value.endswith('"')) or \
                 (value.startswith("'") and value.endswith("'")):
                result[key] = value[1:-1]
            # Plain string
            else:
                result[key] = value
    return result


def _parse_frontmatter(text: str) -> Optional[Dict]:
    """Parse YAML-like frontmatter. Falls back to JSON if YAML not available."""
    m = re.match(r"^---\s*\n(.*?)\n---", text, re.DOTALL)
    if not m:
        return None
    raw = m.group(1)
    # Try JSON first (simpler, no external dep)
    stripped = raw.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json_mod.loads(stripped)
        except Exception:
            pass
    # Try PyYAML if available
    try:
        import yaml
        return yaml.safe_load(raw)
    except ImportError:
        pass
    # Fall back to simple YAML parser for basic key-value format
    return _parse_simple_yaml(raw)


class FileSkillLoader(ISkillLoader):
    def __init__(self):
        self._skills: dict = {}
        self._content: dict = {}

    def scan(self, search_paths: list) -> list:
        for base in search_paths:
            base = os.path.expanduser(base)
            if not os.path.isdir(base):
                continue
            for root, dirs, files in os.walk(base):
                if "SKILL.md" in files:
                    path = os.path.join(root, "SKILL.md")
                    try:
                        meta = _parse_frontmatter_from_file(path)
                        if meta and "name" in meta and "description" in meta:
                            sm = SkillMetadata(
                                name=meta["name"],
                                description=meta["description"],
                                tools=meta.get("tools", []),
                                auto_approve=meta.get("auto_approve", False),
                                path=path,
                                resource_dir=root,
                            )
                            self._skills[sm.name] = sm
                    except Exception:
                        pass  # skip malformed skills
                    dirs.clear()  # don't recurse into subdirs
        return list(self._skills.values())

    def load(self, name: str) -> str:
        if name in self._content:
            return self._content[name]
        skill = self._skills.get(name)
        if not skill:
            raise KeyError(f"Skill not found: {name}")
        with open(skill.path, encoding="utf-8") as f:
            content = f.read()
        self._content[name] = content
        return content


def _parse_frontmatter_from_file(path: str) -> Optional[Dict]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return _parse_frontmatter(text)