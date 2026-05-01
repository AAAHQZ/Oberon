from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SkillMetadata:
    name: str
    description: str
    tools: list = field(default_factory=list)
    auto_approve: bool = False
    path: str = ""
    resource_dir: str = ""


class ISkillLoader(ABC):
    @abstractmethod
    def scan(self, search_paths: list) -> list: ...
    @abstractmethod
    def load(self, name: str) -> str: ...