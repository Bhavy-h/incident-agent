"""Read run logs back: `show` one run as a narrative, `stats` across many runs.

These exist for Phase 2: they turn a directory of JSONL logs into the evidence
(costliest step, repeated retrievals, failing inputs, bad citations) that
drives what to fix next.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _short(s, n=220) -> str:
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, default=str)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n] + "…"


def show(path: Path, full: bool = False) -> str:
    n = None if full else 220
    cut = (lambda s: _short(s, 10**9)) if full else (lambda s: _short(s, n))
    out = []
    for e in load(path):
        t = f"{e['t_ms'] / 1000:7.2f}s"
        k = e["event"]
        if k == "run_start":
            out.append(f"{t}  START  input={cut(e['input'])}  config={cut(e['config'])}")
        elif k == "index_built":
            out.append(f"{t}  INDEX  {len(e['files'])} files in {e['latency_ms']}ms  redactions={e['redactions']}")
            for f in e["files"]:
                out.append(f"           - {f['file']}  format={f['format']}  lines={f['lines']}  {f['first']} .. {f['last']}")
        elif k == "plan":
            out.append(f"{t}  PLAN   {cut(e['text'])}")
        elif k == "llm_call":
            u = e["usage"]
            calls = ", ".join(c["name"] for c in e["tool_calls"]) or "-"
            out.append(f"{t}  LLM    step={e['step']} {e['purpose']}  {e['latency_ms']}ms  "
                       f"in={u['input_tokens']} out={u['output_tokens']}  stop={e['stop_reason']}  calls=[{calls}]")
            if e.get("text"):
                out.append(f"           text: {cut(e['text'])}")
        elif k == "tool_call":
            out.append(f"{t}  TOOL   step={e['step']} {e['name']}({cut(e['args'])})  ok={e['ok']}  "
                       f"{e['latency_ms']}ms  {e['output_chars']} chars")
            out.append(f"           -> {cut(e['output'])}")
        elif k == "report_submitted":
            out.append(f"{t}  REPORT valid={e['valid']} {e['problems'] or ''}  {cut(e['report'])}")
        elif k == "verification":
            out.append(f"{t}  VERIFY {e['verified']}/{e['total']} citations verified")
            for c in e["citations"]:
                if c["status"] != "verified":
                    out.append(f"           ! evidence[{c['index']}] {c['file']}:{c['line']} -> {c['status']}"
                               + (f" (quote is at lines {c['quote_found_at_lines']})" if c.get("quote_found_at_lines") else ""))
        elif k == "run_end":
            tt = e["totals"]
            out.append(f"{t}  END    status={e['status']}  llm_calls={tt['llm_calls']}  tool_calls={tt['tool_calls']}  "
                       f"tokens in={tt['input_tokens']} out={tt['output_tokens']}  llm={tt['llm_ms']}ms tool={tt['tool_ms']}ms")
        elif k == "citation_guard":
            out.append(f"{t}  GUARD  round={e['round']} rejected report: " + "; ".join(
                f"evidence[{f['index']}] {f['file']}:{f['line']} {f['status']}" for f in e["failures"]))
        elif k in ("llm_error", "llm_retry", "run_error", "tool_exception", "nudge", "budget_exhausted",
                   "stopped_without_report", "rate_limit_wait", "history_compacted", "window_empty"):
            rest = {x: y for x, y in e.items() if x not in ("seq", "ts", "t_ms", "run_id", "event", "traceback")}
            out.append(f"{t}  {k.upper():<6} {cut(rest)}")
    return "\n".join(out)


def stats(runs_dir: Path) -> str:
    files = sorted(p for p in runs_dir.glob("*.jsonl"))
    if not files:
        return f"no run logs in {runs_dir}"
    status = Counter()
    wall, tin, tout, steps = [], [], [], []
    tool_count, tool_ms, tool_fail = Counter(), defaultdict(list), Counter()
    dup_runs, dup_total = 0, 0
    cite_total = cite_ok = 0
    cite_fail_kinds = Counter()
    llm_ms_total = tool_ms_total = 0
    step_tokens = defaultdict(list)  # purpose -> input tokens
    errors = Counter()
    guard_runs = guard_rounds = guard_fixed = 0
    retry_runs = 0
    wait_ms = 0
    compacted = 0

    for p in files:
        ev = load(p)
        end = next((e for e in ev if e["event"] == "run_end"), None)
        if not end:
            status["unfinished"] += 1
            continue
        status[end["status"]] += 1
        wall.append(end["wall_ms"])
        tt = end["totals"]
        tin.append(tt["input_tokens"])
        tout.append(tt["output_tokens"])
        llm_ms_total += tt["llm_ms"]
        wait_ms += tt.get("rate_limit_wait_ms", 0)
        compacted += tt.get("compacted_chars", 0)
        if tt.get("retries"):
            retry_runs += 1
        rounds = tt.get("citation_fix_rounds", 0)
        if rounds:
            guard_runs += 1
            guard_rounds += rounds
            v = next((e for e in ev if e["event"] == "verification"), None)
            if v and v["all_verified"]:
                guard_fixed += 1
        tool_ms_total += tt["tool_ms"]
        seen = Counter()
        for e in ev:
            if e["event"] == "llm_call":
                step_tokens[e["purpose"]].append(e["usage"]["input_tokens"])
            elif e["event"] == "tool_call":
                tool_count[e["name"]] += 1
                tool_ms[e["name"]].append(e["latency_ms"])
                if not e["ok"]:
                    tool_fail[e["name"]] += 1
                seen[(e["name"], json.dumps(e["args"], sort_keys=True))] += 1
            elif e["event"] == "verification":
                cite_total += e["total"]
                cite_ok += e["verified"]
                for c in e["citations"]:
                    if c["status"] != "verified":
                        cite_fail_kinds[c["status"]] += 1
            elif e["event"] == "run_error":
                errors[e["error"].split(":")[0]] += 1
        steps.append(sum(1 for e in ev if e["event"] == "llm_call"))
        dups = sum(c - 1 for c in seen.values() if c > 1)
        if dups:
            dup_runs += 1
            dup_total += dups

    lines = [f"runs: {len(files)}   status: {dict(status)}"]
    if wall:
        lines.append(f"wall time  s: mean {mean(wall) / 1000:.1f}  median {median(wall) / 1000:.1f}  max {max(wall) / 1000:.1f}")
        lines.append(f"tokens in    : mean {mean(tin):.0f}  max {max(tin)}    out: mean {mean(tout):.0f}")
        lines.append(f"llm calls/run: mean {mean(steps):.1f}  max {max(steps)}")
        tot = llm_ms_total + tool_ms_total or 1
        lines.append(f"time split   : model {100 * llm_ms_total / tot:.0f}%  tools {100 * tool_ms_total / tot:.0f}%")
    lines.append("input tokens per call by purpose: " + ", ".join(
        f"{k}: mean {mean(v):.0f}" for k, v in step_tokens.items()))
    lines.append("tools (count, failures, mean ms):")
    for name, c in tool_count.most_common():
        lines.append(f"   {name:<18} {c:>4}  fail {tool_fail[name]:>3}  {mean(tool_ms[name]):.0f}ms")
    lines.append(f"duplicate tool calls (same name+args within a run): {dup_total} in {dup_runs} runs")
    if cite_total:
        lines.append(f"citations verified: {cite_ok}/{cite_total} ({100 * cite_ok / cite_total:.0f}%)  "
                     f"failures: {dict(cite_fail_kinds)}")
    if compacted:
        lines.append(f"history compaction removed {compacted} characters of old tool output")
    lines.append(f"runs that needed retries: {retry_runs}   client-side rate-limit wait: {wait_ms / 1000:.0f}s total")
    if guard_runs:
        lines.append(f"citation guard: fired in {guard_runs} runs ({guard_rounds} rounds), "
                     f"all citations verified afterwards in {guard_fixed}")
    if errors:
        lines.append(f"run errors: {dict(errors)}")
    return "\n".join(lines)
