"""Human-readable terminal output for a finished run."""

from __future__ import annotations

from typing import Optional

from .agent import RunResult

_MARK = {"verified": "OK ", "quote_not_on_line": "BAD", "line_out_of_range": "BAD",
         "unknown_file": "BAD", "quote_too_short": "BAD"}


def render(result: RunResult, reveal: bool = False) -> str:
    show = (lambda s: result.redactor.reveal(s)) if (reveal and result.redactor) else (lambda s: s)
    t = result.totals
    out = [f"Run {result.run_id}  status={result.status}  "
           f"time={result.wall_ms / 1000:.1f}s  llm_calls={t.llm_calls}  tool_calls={t.tool_calls}  "
           f"tokens in={t.input_tokens} out={t.output_tokens}"
           + (f" thinking={t.thinking_tokens}" if t.thinking_tokens else ""),
           f"Log: {result.log_path}"]
    if result.error:
        out.append(f"ERROR: {result.error}")
    r: Optional[dict] = result.report
    if not r:
        return "\n".join(out)
    out += ["", f"ROOT CAUSE ({r.get('status')}, {r.get('category')}, confidence {r.get('confidence')}):",
            "  " + show(r.get("root_cause", ""))]
    v = result.verification or {}
    checks = {c["index"]: c for c in v.get("citations", [])}
    if r.get("evidence"):
        out.append("\nEVIDENCE:")
        for i, e in enumerate(r["evidence"]):
            c = checks.get(i, {})
            mark = _MARK.get(c.get("status"), "?  ")
            hint = f"  ({c['status']}" + (f", found at {c['quote_found_at_lines']}" if c.get("quote_found_at_lines") else "") + ")" \
                if c.get("status") != "verified" else ""
            out.append(f"  [{mark}] {e.get('role'):<10} {e.get('file')}:{e.get('line')}  \"{show(str(e.get('quote')))}\"{hint}")
    if r.get("timeline"):
        out.append("\nTIMELINE:")
        for item in r["timeline"]:
            out.append(f"  {item.get('time')}  {show(str(item.get('event')))}")
    if r.get("open_questions"):
        out.append("\nOPEN QUESTIONS:")
        out += [f"  - {show(q)}" for q in r["open_questions"]]
    if v:
        out.append(f"\nCITATIONS VERIFIED: {v['verified']}/{v['total']}"
                   f"  root_cause_verified={v['root_cause_verified']}")
    if reveal:
        out.append("(pseudonyms revealed locally for display only; logs keep pseudonyms)")
    return "\n".join(out)
