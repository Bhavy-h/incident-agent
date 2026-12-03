"""Append-only JSONL run log. One file per run, one JSON object per line.

Every event carries: seq (order), ts (UTC wall clock), t_ms (ms since run start),
event (type). Writes are serialised with a lock because tool calls from one
model turn run in parallel threads and each logs its own event.

What is logged is exactly what the model saw (already redacted). Secrets (API
keys, redaction salt, the pseudonym map) are never passed in here.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


class RunLog:
    def __init__(self, runs_dir: Path, run_id: str):
        runs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.path = runs_dir / f"{run_id}.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._seq = 0
        self._t0 = time.perf_counter()

    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000)

    def event(self, kind: str, **data) -> None:
        with self._lock:
            self._seq += 1
            rec = {"seq": self._seq, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                   "t_ms": self.elapsed_ms(), "run_id": self.run_id, "event": kind, **data}
            self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
