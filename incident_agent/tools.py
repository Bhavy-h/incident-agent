"""The retrieval tools the model can call, plus their JSON schemas.

All tools are read-only over an immutable LogIndex, which is what makes it safe
to run several tool calls from one model turn in parallel.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

from .index import LogIndex, LogLine
from .logparse import LEVEL_RANK, parse_when

LEVELS = ["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
MAX_LINE_CHARS = 400
MAX_REGEX_LEN = 200
_NESTED_QUANTIFIER = re.compile(r"\([^()]*[+*][^()]*\)\s*[+*{]")

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_sources",
        "description": "List every log file: detected timestamp format, line count, first/last timestamp, "
                       "level counts, and how many lines fall inside the incident window. Call this first.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "summarize_window",
        "description": "Group log lines in a time range into message templates (numbers and IDs masked). "
                       "Returns counts per file and level, and the top templates with count, level, first/last "
                       "occurrence (file, line, time) and whether the template is new_in_window (never seen "
                       "earlier in that file). Use it to find anomalies without reading every line.",
        "parameters": {
            "type": "object",
            "properties": {
                "start": {"type": "string", "description": "Range start, 'YYYY-MM-DD HH:MM:SS'."},
                "end": {"type": "string", "description": "Range end, 'YYYY-MM-DD HH:MM:SS'."},
                "file": {"type": "string", "description": "Optional: restrict to one file."},
                "min_level": {"type": "string", "enum": LEVELS, "description": "Optional minimum level."},
                "top": {"type": "integer", "description": "Max templates to return (default 15, max 40)."},
            },
            "required": ["start", "end"],
        },
    },
    {
        "name": "search_logs",
        "description": "Find log lines containing a text (case-insensitive) or matching a regex, ordered by "
                       "time. Optional filters: file, time range, minimum level. query may be omitted to list "
                       "every line that matches the filters (at least one filter is then required). Returns "
                       "file, line number, time, level and the exact line text.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Substring, or a regex if regex=true. Optional."},
                "regex": {"type": "boolean", "description": "Treat query as a Python regex (default false)."},
                "file": {"type": "string"},
                "start": {"type": "string", "description": "Optional range start 'YYYY-MM-DD HH:MM:SS'."},
                "end": {"type": "string", "description": "Optional range end 'YYYY-MM-DD HH:MM:SS'."},
                "min_level": {"type": "string", "enum": LEVELS},
                "limit": {"type": "integer", "description": "Max lines to return (default 30, max 100)."},
            },
            "required": [],
        },
    },
    {
        "name": "read_context",
        "description": "Read the lines around one line of one file, to see what happened just before and after it.",
        "parameters": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "line": {"type": "integer", "description": "1-based line number."},
                "before": {"type": "integer", "description": "Lines before (default 5, max 50)."},
                "after": {"type": "integer", "description": "Lines after (default 5, max 50)."},
            },
            "required": ["file", "line"],
        },
    },
    {
        "name": "submit_report",
        "description": "Submit the final incident report. Call exactly once, when you are done. Every evidence "
                       "quote must be copied verbatim from the cited line.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["root_cause_found", "no_incident_found"]},
                "root_cause": {"type": "string", "description": "One sentence naming the root cause."},
                "category": {"type": "string", "enum": [
                    "hardware", "network", "security", "configuration", "resource_exhaustion",
                    "software_error", "dependency_failure", "unknown"]},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "evidence": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "enum": ["root_cause", "symptom", "context"]},
                            "file": {"type": "string"},
                            "line": {"type": "integer"},
                            "quote": {"type": "string", "description": "Exact substring of that line."},
                        },
                        "required": ["role", "file", "line", "quote"],
                    },
                },
                "timeline": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"time": {"type": "string"}, "event": {"type": "string"}},
                        "required": ["time", "event"],
                    },
                },
                "open_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "root_cause", "category", "confidence", "evidence"],
        },
    },
]

TERMINAL_TOOL = "submit_report"


class ToolError(Exception):
    """An error the model caused and can fix (bad argument, unknown file...)."""


def _fmt_ts(ts: Optional[datetime]) -> Optional[str]:
    return ts.isoformat(sep=" ", timespec="milliseconds") if ts else None


def _line_view(r: LogLine) -> dict:
    text = r.text if len(r.text) <= MAX_LINE_CHARS else r.text[:MAX_LINE_CHARS] + " …[truncated]"
    view = {"file": r.file, "line": r.line, "time": _fmt_ts(r.ts), "level": r.level, "text": text}
    if r.level_inferred:
        view["level_inferred"] = True
    return view


def _int(args: dict, key: str, default: int, lo: int, hi: int) -> int:
    v = args.get(key, default)
    if v is None:
        return default
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ToolError(f"{key} must be an integer")
    return max(lo, min(hi, v))


def _time(args: dict, key: str) -> Optional[datetime]:
    v = args.get(key)
    if v in (None, ""):
        return None
    try:
        return parse_when(str(v))
    except ValueError as e:
        raise ToolError(str(e))


def _level(args: dict) -> Optional[str]:
    v = args.get("min_level")
    if v in (None, ""):
        return None
    v = str(v).upper()
    if v not in LEVEL_RANK:
        raise ToolError(f"min_level must be one of {LEVELS}")
    return v


class ToolBox:
    def __init__(self, index: LogIndex, window_start: datetime, window_end: datetime, max_output_chars: int = 12000):
        self.index = index
        self.window_start = window_start
        self.window_end = window_end
        self.max_output_chars = max_output_chars

    # -- dispatch -------------------------------------------------------------

    def call(self, name: str, args: dict) -> tuple[bool, str]:
        """Run a tool. Returns (ok, content-for-the-model). Never raises for model mistakes."""
        fn = getattr(self, f"t_{name}", None)
        if fn is None or name == TERMINAL_TOOL:
            valid = [t["name"] for t in TOOL_SPECS]
            return False, json.dumps({"error": f"unknown tool {name!r}; available tools: {valid}"})
        if not isinstance(args, dict) or "__invalid_json__" in args:
            return False, json.dumps({"error": "tool arguments were not a valid JSON object"})
        try:
            payload = fn(args)
            return True, self._serialise(payload)
        except ToolError as e:
            return False, json.dumps({"error": str(e)})
        except KeyError as e:
            return False, json.dumps({"error": str(e.args[0]) if e.args else "not found"})

    def _serialise(self, payload: dict) -> str:
        """Keep tool output under the cap by trimming the largest list, and say so."""
        text = json.dumps(payload, ensure_ascii=False, default=str)
        list_key = next((k for k in ("results", "lines", "templates") if isinstance(payload.get(k), list)), None)
        while len(text) > self.max_output_chars and list_key and len(payload[list_key]) > 1:
            payload[list_key] = payload[list_key][: max(1, len(payload[list_key]) // 2)]
            payload["output_truncated"] = f"{list_key} cut to {len(payload[list_key])} to fit size limit"
            text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > self.max_output_chars:
            text = text[: self.max_output_chars] + "…"
        return text

    # -- tools ----------------------------------------------------------------

    def t_list_sources(self, args: dict) -> dict:
        out = []
        for name in sorted(self.index.files):
            fi = self.index.files[name]
            in_window = sum(1 for _ in self.index.iter_lines(name, self.window_start, self.window_end))
            out.append({
                "file": name, "format": fi.format, "lines": fi.n_lines,
                "first_time": _fmt_ts(fi.first_ts), "last_time": _fmt_ts(fi.last_ts),
                "level_counts": fi.level_counts, "levels_inferred_from_wording": fi.levels_inferred,
                "lines_in_window": in_window,
                "year_assumed": bool(fi.format) and not fi.format_has_year,
                "untimed_lines": fi.untimed_lines,
            })
        return {"window": {"start": _fmt_ts(self.window_start), "end": _fmt_ts(self.window_end)}, "sources": out}

    def t_summarize_window(self, args: dict) -> dict:
        start, end = _time(args, "start"), _time(args, "end")
        if start is None or end is None:
            raise ToolError("start and end are required")
        if start > end:
            raise ToolError("start must be before end")
        file = self.index.resolve_file(args.get("file"))
        min_level = _level(args)
        top = _int(args, "top", 15, 1, 40)

        per_file: dict[str, int] = defaultdict(int)
        per_level: dict[str, int] = defaultdict(int)
        groups: dict[tuple[str, str], dict] = {}
        for r in self.index.iter_lines(file, start, end, min_level):
            per_file[r.file] += 1
            per_level[r.level or "NONE"] += 1
            key = (r.file, self.index.template(r))
            g = groups.get(key)
            if g is None:
                groups[key] = g = {"file": r.file, "template": key[1], "count": 0, "level": r.level,
                                   "first": r, "last": r}
            g["count"] += 1
            # Files are not guaranteed to be time-ordered (sampled/merged logs), so compare times.
            if r.ts < g["first"].ts:
                g["first"] = r
            if r.ts >= g["last"].ts:
                g["last"] = r

        # A template is "new" if it never appears earlier in the same file.
        earlier: dict[str, set] = defaultdict(set)
        for (fname, tmpl) in groups:
            earlier.setdefault(fname, set())
        for fname in earlier:
            for r in self.index.lines[fname]:
                if r.ts is not None and r.ts < start:
                    earlier[fname].add(self.index.template(r))

        rows = []
        for (fname, tmpl), g in groups.items():
            rows.append({
                "file": fname, "template": tmpl, "count": g["count"], "level": g["level"],
                "new_in_window": tmpl not in earlier[fname],
                "first": {"line": g["first"].line, "time": _fmt_ts(g["first"].ts)},
                "last": {"line": g["last"].line, "time": _fmt_ts(g["last"].ts)},
                "first_example": g["first"].text[:300],
                "last_example": g["last"].text[:300],
            })
        rows.sort(key=lambda x: (-LEVEL_RANK.get(x["level"] or "", -1), not x["new_in_window"], -x["count"]))
        return {
            "range": {"start": _fmt_ts(start), "end": _fmt_ts(end)},
            "total_lines": sum(per_file.values()),
            "lines_per_file": dict(per_file),
            "lines_per_level": dict(per_level),
            "distinct_templates": len(rows),
            "templates": rows[:top],
        }

    def t_search_logs(self, args: dict) -> dict:
        query = args.get("query")
        if query is not None and not isinstance(query, str):
            raise ToolError("query must be a string")
        if not query:
            if not any(args.get(k) for k in ("file", "start", "end", "min_level")):
                raise ToolError("give a query, or at least one filter (file, start, end, min_level)")
            query = ""
        use_regex = bool(args.get("regex", False)) and bool(query)
        if not query:
            match = lambda t: True  # noqa: E731
        elif use_regex:
            if len(query) > MAX_REGEX_LEN:
                raise ToolError(f"regex longer than {MAX_REGEX_LEN} characters")
            if _NESTED_QUANTIFIER.search(query):
                # e.g. (a+)+ or (\w*)* can take exponential time on a long line (ReDoS).
                raise ToolError("regex has a nested quantifier like (x+)+; simplify it")
            try:
                rx = re.compile(query, re.IGNORECASE)
            except re.error as e:
                raise ToolError(f"invalid regex: {e}")
            match = lambda t: rx.search(t) is not None  # noqa: E731
        else:
            q = query.lower()
            match = lambda t: q in t.lower()  # noqa: E731
        file = self.index.resolve_file(args.get("file"))
        start, end = _time(args, "start"), _time(args, "end")
        limit = _int(args, "limit", 30, 1, 100)

        hits = [r for r in self.index.iter_lines(file, start, end, _level(args)) if match(r.text)]
        hits.sort(key=lambda r: (r.ts or datetime.min, r.file, r.line))
        return {"query": query or None, "total_matches": len(hits), "returned": min(limit, len(hits)),
                "results": [_line_view(r) for r in hits[:limit]]}

    def t_read_context(self, args: dict) -> dict:
        file = self.index.resolve_file(args.get("file"))
        if file is None:
            raise ToolError("file is required")
        line = _int(args, "line", 0, -10**9, 10**9)
        n = len(self.index.lines[file])
        if not 1 <= line <= n:
            raise ToolError(f"line {line} out of range for {file} (1..{n})")
        before = _int(args, "before", 5, 0, 50)
        after = _int(args, "after", 5, 0, 50)
        lo, hi = max(1, line - before), min(n, line + after)
        return {"file": file, "center": line,
                "lines": [_line_view(self.index.lines[file][i - 1]) for i in range(lo, hi + 1)]}


def validate_report(args: dict) -> list[str]:
    """Structural checks on submit_report arguments. Returns a list of problems."""
    problems = []
    if not isinstance(args, dict):
        return ["report must be an object"]
    status = args.get("status")
    if status not in ("root_cause_found", "no_incident_found"):
        problems.append("status must be root_cause_found or no_incident_found")
    if not isinstance(args.get("root_cause"), str) or not args.get("root_cause", "").strip():
        problems.append("root_cause must be a non-empty string")
    ev = args.get("evidence")
    if not isinstance(ev, list):
        problems.append("evidence must be a list")
        ev = []
    for i, e in enumerate(ev):
        if not isinstance(e, dict) or not all(k in e for k in ("role", "file", "line", "quote")):
            problems.append(f"evidence[{i}] needs role, file, line, quote")
    if status == "root_cause_found" and not any(isinstance(e, dict) and e.get("role") == "root_cause" for e in ev):
        problems.append("status root_cause_found needs at least one evidence item with role 'root_cause'")
    return problems
