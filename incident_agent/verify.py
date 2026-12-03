"""Deterministic check of the report's evidence against the logs.

This is what makes the agent's outcome checkable: every cited (file, line) must
exist and its quote must appear verbatim in that line. When a quote is not on
the cited line we also look for where it *does* appear, which tells a debugger
whether the model mis-numbered a line or invented text.
"""

from __future__ import annotations

import re
from datetime import datetime

from .index import LogIndex

MIN_QUOTE_CHARS = 12
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip()


def verify_report(report: dict, index: LogIndex, start: datetime, end: datetime) -> dict:
    results = []
    for i, ev in enumerate(report.get("evidence") or []):
        item = {"index": i, "role": ev.get("role"), "file": ev.get("file"), "line": ev.get("line")}
        quote = _norm(str(ev.get("quote", "")))
        try:
            fname = index.resolve_file(ev.get("file"))
        except KeyError:
            fname = None
        try:
            line_no = int(ev.get("line"))
        except (TypeError, ValueError):
            line_no = None

        if fname is None:
            item["status"] = "unknown_file"
        elif line_no is None or index.get(fname, line_no) is None:
            item["status"] = "line_out_of_range"
        elif len(quote) < MIN_QUOTE_CHARS:
            item["status"] = "quote_too_short"
        else:
            rec = index.get(fname, line_no)
            if quote in _norm(rec.text):
                item["status"] = "verified"
                item["time"] = rec.ts.isoformat(sep=" ") if rec.ts else None
                item["in_window"] = bool(rec.ts and start <= rec.ts <= end)
            else:
                item["status"] = "quote_not_on_line"
                elsewhere = [r.line for r in index.lines[fname] if quote in _norm(r.text)][:5]
                if elsewhere:
                    item["quote_found_at_lines"] = elsewhere
        results.append(item)

    verified = sum(1 for r in results if r["status"] == "verified")
    rc = [r for r in results if r["role"] == "root_cause"]
    return {
        "citations": results,
        "total": len(results),
        "verified": verified,
        "all_verified": verified == len(results),
        "root_cause_verified": bool(rc) and all(r["status"] == "verified" for r in rc),
    }
