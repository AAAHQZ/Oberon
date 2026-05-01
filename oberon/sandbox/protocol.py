from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int
    files: Dict[str, bytes] = field(default_factory=dict)


class ISandbox(ABC):
    @abstractmethod
    def exec(self, code: str, language: str = "python",
             timeout: int = 30,
             env: Optional[Dict[str, str]] = None) -> SandboxResult: ...

    @abstractmethod
    def read_file(self, path: str) -> bytes: ...

    @abstractmethod
    def write_file(self, path: str, content: bytes) -> None: ...

    @abstractmethod
    def list_files(self, path: str = ".") -> List[str]: ...

    @abstractmethod
    def delete_file(self, path: str) -> bool: ...

    @abstractmethod
    def http_get(self, url: str, headers: Optional[Dict[str, str]] = None,
                 timeout: int = 10) -> Dict: ...

    @abstractmethod
    def http_post(self, url: str, body: Any,
                  headers: Optional[Dict[str, str]] = None,
                  timeout: int = 10) -> Dict: ...

    @abstractmethod
    def destroy(self) -> None: ...