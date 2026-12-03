"""Load log files into an in-memory, redacted, time-indexed store.

Files are parsed concurrently (one task per file). Each task only touches its
own file and its own output list, so there is no shared mutable state apart
from the Redactor, which is thread-safe.
"""

from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from .logparse import LEVEL_RANK, TsFormat, detect_format, extract_level, match_ts
from .redact import Redactor

MAX_LINES_PER_FILE = 2_000_000
_SKIP_SUFFIXES = {".gz", ".zip", ".tar", ".png", ".jpg", ".pdf", ".csv", ".json", ".md"}


@dataclass(frozen=True)
class LogLine:
    file: str
    line: int              # 1-based line number in the original file
    ts: Optional[datetime]
    level: Optional[str]
    text: str              # redacted full line
    msg: str               # redacted text after the timestamp
    continuation: bool     # True if this line had no timestamp of its own
    level_inferred: bool = False  # level guessed from wording because the format has no levels


@dataclass
class FileInfo:
    name: str
    path: str
    format: Optional[str]
    format_has_year: bool
    n_lines: int
    first_ts: Optional[datetime] = None
    last_ts: Optional[datetime] = None
    level_counts: dict = field(default_factory=dict)
    untimed_lines: int = 0
    truncated: bool = False
    levels_inferred: bool = False


_MASKS = [
    (re.compile(r"<(IP|EMAIL|MAC|HOST|USER)_[0-9a-f]{8}>"), r"<\1>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<ID>"),
    (re.compile(r"\bblk_-?\d+"), "blk_<N>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{12,}\b"), "<ID>"),
    (re.compile(r"\d+"), "<N>"),
    (re.compile(r"\s+"), " "),
]


def template_of(msg: str) -> str:
    """Collapse variable parts so lines with the same shape group together."""
    t = msg.strip()
    for rx, rep in _MASKS:
        t = rx.sub(rep, t)
    return t[:300]


def _discover(paths: list[str]) -> list[tuple[str, Path]]:
    """Return (display_name, path) for every candidate log file under the inputs."""
    found: list[tuple[str, Path]] = []
    for p in paths:
        root = Path(p).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"log path does not exist: {p}")
        if root.is_file():
            found.append((root.name, root))
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file() and not f.name.startswith(".") and f.suffix.lower() not in _SKIP_SUFFIXES:
                found.append((str(f.relative_to(root)), f))
    # Make display names unique if two inputs contain the same relative name.
    seen: Counter = Counter(n for n, _ in found)
    out = []
    for name, f in found:
        out.append((str(f) if seen[name] > 1 else name, f))
    return out


def _looks_binary(path: Path) -> bool:
    with open(path, "rb") as fh:
        return b"\x00" in fh.read(4096)


def _load_file(name: str, path: Path, assume_year: int, redactor: Redactor) -> tuple[FileInfo, list[LogLine]]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw_lines = []
        truncated = False
        for i, ln in enumerate(fh):
            if i >= MAX_LINES_PER_FILE:
                truncated = True
                break
            raw_lines.append(ln.rstrip("\n").rstrip("\r"))

    fmt: Optional[TsFormat] = detect_format(raw_lines, assume_year)
    info = FileInfo(name=name, path=str(path), format=fmt.name if fmt else None,
                    format_has_year=bool(fmt and fmt.has_year), n_lines=len(raw_lines), truncated=truncated)
    levels: Counter = Counter()
    records: list[LogLine] = []
    prev_ts: Optional[datetime] = None
    prev_level: Optional[str] = None

    for idx, raw in enumerate(raw_lines, start=1):
        text = redactor.redact(raw)
        m = match_ts(fmt, text, assume_year) if fmt else None
        if m:
            ts, msg, cont = m.ts, text[m.end:], False
            level = extract_level(text)
            prev_ts, prev_level = ts, level
        else:
            # Continuation line (stack trace, wrapped message): inherit the
            # timestamp and level of the entry it belongs to.
            ts, msg, cont, level = prev_ts, text, True, prev_level
            info.untimed_lines += 1
        if level:
            levels[level] += 1
        records.append(LogLine(name, idx, ts, level, text, msg, cont))

    if not levels and records:
        # Formats like sshd/syslog, Proxifier, HPC carry no level field, so every line ranked
        # equal and errors were buried among routine lines. Infer a coarse severity from wording.
        records = [_with_inferred_level(r) for r in records]
        levels = Counter(r.level for r in records if r.level)
        info.levels_inferred = True

    timed = [r.ts for r in records if r.ts is not None]
    if timed:
        info.first_ts, info.last_ts = min(timed), max(timed)
    info.level_counts = dict(levels)
    return info, records


_FATAL_WORDS = re.compile(r"\b(panic|fatal|segfault|kernel bug|out of memory|oom-killer)\b", re.I)
_ERROR_WORDS = re.compile(
    r"\b(error|fail(?:ed|ure|s)?|denied|refused|invalid|cannot|can't|could not|unable|exception|"
    r"timed? ?out|unreachable|break-in|unavailable|abort(?:ed)?|severed|corrupt(?:ed)?|"
    r"rejected|lost|disconnect(?:ed)?)\b", re.I)


def _with_inferred_level(r: LogLine) -> LogLine:
    if _FATAL_WORDS.search(r.msg):
        lvl = "FATAL"
    elif _ERROR_WORDS.search(r.msg):
        lvl = "ERROR"
    else:
        lvl = "INFO"
    return LogLine(r.file, r.line, r.ts, lvl, r.text, r.msg, r.continuation, level_inferred=True)


class LogIndex:
    def __init__(self, files: dict[str, FileInfo], lines: dict[str, list[LogLine]]):
        self.files = files
        self.lines = lines
        self._templates: dict[tuple[str, int], str] = {}

    @classmethod
    def build(cls, paths: list[str], assume_year: int, redactor: Redactor, max_workers: int = 8) -> "LogIndex":
        targets = [(n, p) for n, p in _discover(paths) if not _looks_binary(p)]
        if not targets:
            raise FileNotFoundError(f"no readable log files found under {paths}")
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(targets)))) as pool:
            results = list(pool.map(lambda t: _load_file(t[0], t[1], assume_year, redactor), targets))
        files = {info.name: info for info, _ in results}
        lines = {info.name: recs for info, recs in results}
        return cls(files, lines)

    # -- lookups --------------------------------------------------------------

    def resolve_file(self, name: Optional[str]) -> Optional[str]:
        """Accept an exact display name or a unique basename."""
        if name is None:
            return None
        if name in self.files:
            return name
        matches = [n for n in self.files if Path(n).name == Path(name).name]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"unknown file {name!r}; known files: {sorted(self.files)}")

    def get(self, file: str, line: int) -> Optional[LogLine]:
        recs = self.lines.get(file)
        if recs is None or line < 1 or line > len(recs):
            return None
        return recs[line - 1]

    def template(self, rec: LogLine) -> str:
        key = (rec.file, rec.line)
        t = self._templates.get(key)
        if t is None:
            t = template_of(rec.msg)
            self._templates[key] = t
        return t

    def iter_lines(self, file: Optional[str] = None, start: Optional[datetime] = None,
                   end: Optional[datetime] = None, min_level: Optional[str] = None) -> Iterator[LogLine]:
        names = [file] if file else sorted(self.files)
        min_rank = LEVEL_RANK.get(min_level, -1) if min_level else -1
        for n in names:
            for r in self.lines[n]:
                if start is not None and (r.ts is None or r.ts < start):
                    continue
                if end is not None and (r.ts is None or r.ts > end):
                    continue
                if min_rank >= 0 and LEVEL_RANK.get(r.level or "", -1) < min_rank:
                    continue
                yield r
