"""Bounded process-local cache for immutable model outputs."""

from collections import OrderedDict
from threading import Lock
from time import monotonic


class TTLCache:
    def __init__(self, ttl_seconds=300, max_entries=512):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.store = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            entry = self.store.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if monotonic() >= expires_at:
                del self.store[key]
                return None
            self.store.move_to_end(key)
            return value

    def set(self, key, value):
        with self._lock:
            self.store[key] = (value, monotonic() + self.ttl_seconds)
            self.store.move_to_end(key)
            if len(self.store) > self.max_entries:
                self.store.popitem(last=False)
