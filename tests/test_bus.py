# tests/test_bus.py
import pytest
from oberon.bus import EventBus


def test_subscribe_and_publish():
    bus = EventBus()
    received = []
    bus.subscribe("agent:started", lambda p: received.append(p))
    bus.publish("agent:started", {"name": "test"})
    assert len(received) == 1
    assert received[0]["name"] == "test"


def test_multiple_handlers_same_event():
    bus = EventBus()
    calls = []
    bus.subscribe("x", lambda p: calls.append(1))
    bus.subscribe("x", lambda p: calls.append(2))
    bus.publish("x", {})
    assert calls == [1, 2]


def test_unsubscribe():
    bus = EventBus()
    calls = []
    h = lambda p: calls.append(1)
    bus.subscribe("y", h)
    bus.publish("y", {})
    bus.unsubscribe("y", h)
    bus.publish("y", {})
    assert len(calls) == 1


def test_unrelated_event_not_delivered():
    bus = EventBus()
    calls = []
    bus.subscribe("a", lambda p: calls.append(1))
    bus.publish("b", {})
    assert len(calls) == 0


def test_wildcard_subscription():
    bus = EventBus()
    calls = []
    bus.subscribe("*", lambda p: calls.append(p["event"]))
    bus.publish("x", {"event": "x"})
    bus.publish("y", {"event": "y"})
    assert calls == ["x", "y"]


def test_publish_no_subscribers_does_not_crash():
    bus = EventBus()
    bus.publish("nonexistent", {})  # should not raise


def test_subscribe_returns_nothing():
    bus = EventBus()
    result = bus.subscribe("test", lambda p: None)
    assert result is None
