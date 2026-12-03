"""Process-wide request pacing for model calls.

Phase 2 finding: with a free-tier quota of N requests/minute, every run backing
off on its own (2,4,8,16s) gave up before the 60s quota window reset, and
parallel eval runs kept colliding. A single limiter shared by every run in the
process paces calls *before* they hit the quota instead of reacting after.
"""

from __future__ import annotations

import threading
import time
from collections import deque

WINDOW_S = 60.0


class RateLimiter:
    """Sliding-window limiter: at most `rpm` acquisitions in any 60s window."""

    def __init__(self, rpm: int, clock=time.monotonic, sleep=time.sleep):
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a slot is free. Returns seconds waited."""
        if self.rpm <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= WINDOW_S:
                    self._stamps.popleft()
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return waited
                delay = WINDOW_S - (now - self._stamps[0]) + 0.05
            self._sleep(delay)
            waited += delay


_registry: dict[tuple[str, str], RateLimiter] = {}
_registry_lock = threading.Lock()


def shared_limiter(provider: str, model: str, rpm: int) -> RateLimiter:
    """One limiter per (provider, model) for the whole process, so parallel runs share the quota."""
    key = (provider, model)
    with _registry_lock:
        lim = _registry.get(key)
        if lim is None or lim.rpm != rpm:
            lim = _registry[key] = RateLimiter(rpm)
        return lim
