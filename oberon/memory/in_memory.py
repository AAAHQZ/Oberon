import time
import threading
from typing import Dict, Optional, List
from oberon.memory.protocol import IMemory, MemoryEntry


class InMemoryBackend(IMemory):
    def __init__(self):
        self._store: Dict[str, MemoryEntry] = {}
        self._lock = threading.Lock()

    def save(self, key: str, value: any, ttl: Optional[int] = None) -> None:
        with self._lock:
            self._store[key] = MemoryEntry(key=key, value=value, ttl=ttl)

    def get(self, key: str) -> Optional[any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if entry.ttl is not None and time.time() - entry.timestamp > entry.ttl:
                del self._store[key]
                return None
            return entry.value

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        with self._lock:
            results = []
            q = query.lower()
            for entry in self._store.values():
                if entry.ttl is not None and time.time() - entry.timestamp > entry.ttl:
                    continue
                if q in str(entry.value).lower():
                    results.append({"key": entry.key, "value": entry.value, "score": 1.0})
            return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    def forget(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._store.clear()