from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, List, Dict, Union
import time


@dataclass
class MemoryEntry:
    key: str
    value: Any
    timestamp: float = field(default_factory=time.time)
    ttl: Optional[int] = None


class IMemory(ABC):
    @abstractmethod
    def save(self, key: str, value: Any, ttl: Optional[int] = None) -> None: ...
    @abstractmethod
    def get(self, key: str) -> Optional[Any]: ...
    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> List[Dict]: ...
    @abstractmethod
    def forget(self, key: str) -> bool: ...
    @abstractmethod
    def clear(self) -> None: ...