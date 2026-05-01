# oberon/bus.py
from collections import defaultdict
from typing import Callable

Event = str


class EventBus:
    def __init__(self):
        self._handlers: dict[Event, list[Callable[[dict], None]]] = defaultdict(list)

    def subscribe(self, event: Event, handler: Callable[[dict], None]) -> None:
        self._handlers[event].append(handler)

    def publish(self, event: Event, payload: dict) -> None:
        for h in self._handlers.get(event, []):
            h(payload)
        for h in self._handlers.get("*", []):
            h(payload)

    def unsubscribe(self, event: Event, handler: Callable[[dict], None]) -> None:
        handlers = self._handlers.get(event)
        if handlers and handler in handlers:
            handlers.remove(handler)
