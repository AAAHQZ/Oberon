from typing import Any, Optional, List, Dict
from oberon.memory.protocol import IMemory


class MemoryNamespaceView(IMemory):
    def __init__(self, memory: IMemory, prefix: str):
        self._memory = memory
        self._prefix = prefix

    def _make_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def _strip_key(self, key: str) -> str:
        if key.startswith(self._prefix):
            return key[len(self._prefix):]
        return key

    def save(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        self._memory.save(self._make_key(key), value, ttl=ttl)

    def get(self, key: str) -> Optional[Any]:
        return self._memory.get(self._make_key(key))

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        raw_results = self._memory.search(query, top_k=top_k * 2)
        filtered = []
        for r in raw_results:
            if r["key"].startswith(self._prefix):
                filtered.append({"key": self._strip_key(r["key"]),
                                 "value": r["value"], "score": r["score"]})
        return filtered[:top_k]

    def forget(self, key: str) -> bool:
        return self._memory.forget(self._make_key(key))

    def clear(self) -> None:
        # InMemoryBackend has _store dict; other backends need prefix-match via search
        if hasattr(self._memory, "_store"):
            # Direct access to InMemoryBackend's dict (thread-safe iteration)
            with self._memory._lock:
                keys_to_delete = [k for k in self._memory._store if k.startswith(self._prefix)]
                for k in keys_to_delete:
                    del self._memory._store[k]
        else:
            raw_results = self._memory.search("", top_k=9999)
            for r in raw_results:
                if r["key"].startswith(self._prefix):
                    self._memory.forget(r["key"])