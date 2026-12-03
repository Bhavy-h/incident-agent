"""Timestamp and level extraction for heterogeneous log formats.

Each file is assigned ONE timestamp format, chosen by sampling its first lines.
Using a single format per file avoids a line in the message body (e.g. a date
inside a stack trace) being mis-read as the line's own timestamp.

All timestamps are naive datetimes "as written in the log". We do not convert
time zones: the incident window the user gives is interpreted in the same
clock the logs were written in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

SAMPLE_LINES = 200


@dataclass(frozen=True)
class TsMatch:
    ts: datetime
    end: int  # index in the line where the timestamp text ends


@dataclass(frozen=True)
class TsFormat:
    name: str
    regex: re.Pattern
    build: Callable[[re.Match, int], datetime]  # (match, assume_year) -> datetime
    has_year: bool
    search: bool = False  # True: search within the line head instead of anchoring at col 0


def _frac_to_us(frac: Optional[str]) -> int:
    if not frac:
        return 0
    return int((frac + "000000")[:6])


def _iso(m: re.Match, _y: int) -> datetime:
    y, mo, d, h, mi, s, frac = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), _frac_to_us(frac))


def _bgl(m: re.Match, _y: int) -> datetime:
    y, mo, d, h, mi, s, frac = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), _frac_to_us(frac))


def _hdfs(m: re.Match, _y: int) -> datetime:
    yy, mo, d, h, mi, s = m.groups()
    return datetime(2000 + int(yy), int(mo), int(d), int(h), int(mi), int(s))


def _slash_yy(m: re.Match, _y: int) -> datetime:
    yy, mo, d, h, mi, s = m.groups()
    return datetime(2000 + int(yy), int(mo), int(d), int(h), int(mi), int(s))


def _apache(m: re.Match, _y: int) -> datetime:
    mon, d, h, mi, s, y = m.groups()
    return datetime(int(y), MONTHS[mon], int(d), int(h), int(mi), int(s))


def _healthapp(m: re.Match, _y: int) -> datetime:
    y, mo, d, h, mi, s, ms = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), int(ms) * 1000)


def _thunderbird(m: re.Match, _y: int) -> datetime:
    y, mo, d, h, mi, s = m.groups()
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))


def _epoch(m: re.Match, _y: int) -> datetime:
    return datetime.fromtimestamp(int(m.group(1)), tz=timezone.utc).replace(tzinfo=None)


def _syslog(m: re.Match, y: int) -> datetime:
    mon, d, h, mi, s = m.groups()
    return datetime(y, MONTHS[mon], int(d), int(h), int(mi), int(s))


def _android(m: re.Match, y: int) -> datetime:
    mo, d, h, mi, s, ms = m.groups()
    return datetime(y, int(mo), int(d), int(h), int(mi), int(s), int(ms) * 1000)


def _proxifier(m: re.Match, y: int) -> datetime:
    mo, d, h, mi, s = m.groups()
    return datetime(y, int(mo), int(d), int(h), int(mi), int(s))


_MON = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"

# Order matters only for ties in detection; more specific formats first.
FORMATS: list[TsFormat] = [
    TsFormat("bgl", re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})\.(\d{2})\.(\d{2})\.(\d{1,6})"), _bgl, True, search=True),
    TsFormat("thunderbird", re.compile(r"^- \d+ (\d{4})\.(\d{2})\.(\d{2}) \S+ \w{3}\s+\d{1,2} (\d{2}):(\d{2}):(\d{2})"), _thunderbird, True),
    TsFormat("iso", re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:[,.](\d{1,6}))?"), _iso, True, search=True),
    TsFormat("apache", re.compile(r"^\[\w{3} " + _MON + r" (\d{1,2}) (\d{2}):(\d{2}):(\d{2}) (\d{4})\]"), _apache, True),
    TsFormat("healthapp", re.compile(r"^(\d{4})(\d{2})(\d{2})-(\d{1,2}):(\d{1,2}):(\d{1,2}):(\d{1,3})\|"), _healthapp, True),
    TsFormat("hdfs", re.compile(r"^(\d{2})(\d{2})(\d{2}) (\d{2})(\d{2})(\d{2}) "), _hdfs, True),
    TsFormat("slash_yy", re.compile(r"^(\d{2})/(\d{2})/(\d{2}) (\d{2}):(\d{2}):(\d{2})"), _slash_yy, True),
    TsFormat("hpc_epoch", re.compile(r"^\d+ \S+ \S+ \S+ (\d{9,10}) "), _epoch, True),
    TsFormat("syslog", re.compile(r"^" + _MON + r"\s+(\d{1,2}) (\d{2}):(\d{2}):(\d{2})"), _syslog, False),
    TsFormat("android", re.compile(r"^(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d{3})"), _android, False),
    TsFormat("proxifier", re.compile(r"^\[(\d{2})\.(\d{2}) (\d{2}):(\d{2}):(\d{2})\]"), _proxifier, False),
]

HEAD = 160  # how far into a line a "search" format may look


def match_ts(fmt: TsFormat, line: str, assume_year: int) -> Optional[TsMatch]:
    m = fmt.regex.search(line[:HEAD]) if fmt.search else fmt.regex.match(line)
    if not m:
        return None
    try:
        return TsMatch(fmt.build(m, assume_year), m.end())
    except (ValueError, KeyError, OverflowError, OSError):
        return None


def detect_format(sample: list[str], assume_year: int) -> Optional[TsFormat]:
    """Pick the format that parses the most sample lines (ties -> list order)."""
    best, best_hits = None, 0
    for fmt in FORMATS:
        hits = sum(1 for ln in sample[:SAMPLE_LINES] if match_ts(fmt, ln, assume_year))
        if hits > best_hits:
            best, best_hits = fmt, hits
    return best


# ---- levels -----------------------------------------------------------------

_LEVEL_WORDS = re.compile(
    r"(?<![A-Za-z])(FATAL|CRITICAL|SEVERE|ERROR|ERR|WARNING|WARN|NOTICE|INFO|DEBUG|TRACE|"
    r"Fatal|Critical|Error|Warning|Warn|Notice|Info|Debug|"
    r"\[error\]|\[warn\]|\[notice\]|\[info\]|\[crit\]|\[alert\]|\[emerg\]|\[debug\])(?![A-Za-z])"
)
_ANDROID_LEVEL = re.compile(r"^\d{2}-\d{2} [\d:.]+\s+\d+\s+\d+ ([VDIWEF]) ")
_NORMALIZE = {
    "FATAL": "FATAL", "CRITICAL": "FATAL", "SEVERE": "FATAL", "CRIT": "FATAL", "ALERT": "FATAL", "EMERG": "FATAL",
    "ERROR": "ERROR", "ERR": "ERROR",
    "WARNING": "WARN", "WARN": "WARN",
    "NOTICE": "INFO", "INFO": "INFO",
    "DEBUG": "DEBUG", "TRACE": "DEBUG",
}
_ANDROID_MAP = {"V": "DEBUG", "D": "DEBUG", "I": "INFO", "W": "WARN", "E": "ERROR", "F": "FATAL"}

LEVEL_RANK = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3, "FATAL": 4}


def extract_level(line: str) -> Optional[str]:
    m = _ANDROID_LEVEL.match(line)
    if m:
        return _ANDROID_MAP[m.group(1)]
    m = _LEVEL_WORDS.search(line[:HEAD])
    if not m:
        return None
    word = m.group(1).strip("[]").upper()
    return _NORMALIZE.get(word)


def parse_when(value: str) -> datetime:
    """Parse user/model supplied times: 'YYYY-MM-DD HH:MM[:SS[.ffffff]]' or ISO 'T' form."""
    value = value.strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognised time {value!r}; use 'YYYY-MM-DD HH:MM[:SS]'")
