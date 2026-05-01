# tests/test_memory.py
import pytest
import time
from oberon.memory.protocol import IMemory, MemoryEntry
from oberon.memory.in_memory import InMemoryBackend

class TestInMemoryBackend:
    def test_save_and_get(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        assert mem.get("k1") == "v1"

    def test_get_nonexistent_returns_none(self):
        mem = InMemoryBackend()
        assert mem.get("missing") is None

    def test_save_overwrites(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        mem.save("k1", "v2")
        assert mem.get("k1") == "v2"

    def test_forget(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        assert mem.forget("k1") is True
        assert mem.get("k1") is None

    def test_forget_nonexistent(self):
        mem = InMemoryBackend()
        assert mem.forget("missing") is False

    def test_clear(self):
        mem = InMemoryBackend()
        mem.save("a", 1)
        mem.save("b", 2)
        mem.clear()
        assert mem.get("a") is None
        assert mem.get("b") is None

    def test_search_keyword_match(self):
        mem = InMemoryBackend()
        mem.save("a", "hello world")
        mem.save("b", "goodbye")
        results = mem.search("hello", top_k=5)
        assert len(results) == 1
        assert results[0]["key"] == "a"

    def test_search_no_match(self):
        mem = InMemoryBackend()
        mem.save("a", "hello")
        results = mem.search("xyz", top_k=5)
        assert len(results) == 0

    def test_search_result_format(self):
        mem = InMemoryBackend()
        mem.save("a", "hello world")
        results = mem.search("hello", top_k=5)
        assert "key" in results[0]
        assert "value" in results[0]
        assert "score" in results[0]
        assert results[0]["score"] == 1.0

    def test_ttl_expired(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1", ttl=0)
        time.sleep(0.01)
        assert mem.get("k1") is None

    def test_ttl_not_expired(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1", ttl=3600)
        assert mem.get("k1") == "v1"

    def test_ttl_default_no_expiry(self):
        mem = InMemoryBackend()
        mem.save("k1", "v1")
        time.sleep(0.01)
        assert mem.get("k1") == "v1"

    def test_thread_safety_save_and_get(self):
        import threading
        mem = InMemoryBackend()
        errors = []

        def worker(n):
            try:
                for i in range(100):
                    mem.save(f"k{n}-{i}", f"v{n}-{i}")
                    mem.get(f"k{n}-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(j,)) for j in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


from oberon.memory.namespace import MemoryNamespaceView

class TestMemoryNamespaceView:
    def test_save_and_get_prefixed(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("k1", "v1")
        assert base.get("agent:A:k1") == "v1"
        assert view.get("k1") == "v1"

    def test_get_nonexistent(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        assert view.get("missing") is None

    def test_namespace_isolation(self):
        base = InMemoryBackend()
        view_a = MemoryNamespaceView(base, prefix="agent:A:")
        view_b = MemoryNamespaceView(base, prefix="agent:B:")
        view_a.save("x", "a-x")
        view_b.save("x", "b-x")
        assert view_a.get("x") == "a-x"
        assert view_b.get("x") == "b-x"

    def test_search_returns_stripped_keys(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("key1", "hello world")
        results = view.search("hello")
        assert len(results) == 1
        assert results[0]["key"] == "key1"

    def test_forget(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("k", "v")
        assert view.forget("k") is True
        assert view.get("k") is None

    def test_clear(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="agent:A:")
        view.save("a", 1)
        view.save("b", 2)
        view.clear()
        assert view.get("a") is None
        assert view.get("b") is None

    def test_delegates_to_base(self):
        base = InMemoryBackend()
        view = MemoryNamespaceView(base, prefix="ns:")
        assert isinstance(view, IMemory)