"""The agent loop: plan -> (model turn -> parallel tool calls)* -> report -> verify.

Sequential by necessity: each model turn depends on the previous tool results.
Parallel where safe: the tool calls inside ONE model turn are independent reads
of an immutable index, so they run concurrently.
"""

from __future__ import annotations

import json
import random
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import prompts
from .index import LogIndex
from .providers import DEFAULT_MODELS, Provider, ToolCall, ToolResult, Turn, make_provider
from .ratelimit import shared_limiter
from .redact import Redactor, load_salt
from .runlog import RunLog, new_run_id
from .tools import TERMINAL_TOOL, TOOL_SPECS, ToolBox, validate_report
from .verify import verify_report

MAX_ERROR_CHARS = 4000
MAX_BACKOFF_S = 65.0


@dataclass
class IncidentInput:
    paths: list[str]
    start: datetime
    end: datetime
    symptom: Optional[str] = None


@dataclass
class AgentConfig:
    provider: str = "gemini"
    model: Optional[str] = None
    max_steps: int = 12
    max_nudges: int = 2
    max_retries: int = 6          # backoff 2,4,8,16,32,60s -> outlasts a 60s per-minute quota window
    rpm: int = 0                  # requests/minute shared by all runs in this process (0 = unlimited)
    citation_guard: bool = True   # verify citations inside the loop and ask the model to fix failures
    max_citation_fixes: int = 2
    compact_history: bool = False  # shorten tool outputs older than the last 2 tool turns
    compact_keep_last: int = 2
    compact_max_chars: int = 1200
    tool_output_chars: int = 12000
    runs_dir: Path = Path("runs")
    salt_path: Path = Path(".secrets/redaction_salt")


@dataclass
class Totals:
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0
    llm_ms: int = 0
    tool_ms: int = 0
    retries: int = 0
    rate_limit_wait_ms: int = 0
    citation_fix_rounds: int = 0
    compacted_chars: int = 0


@dataclass
class RunResult:
    run_id: str
    status: str                      # completed | no_report | error
    log_path: str
    report: Optional[dict] = None
    verification: Optional[dict] = None
    error: Optional[str] = None
    totals: Totals = field(default_factory=Totals)
    wall_ms: int = 0
    redactor: Optional[Redactor] = None  # in-memory only, for local --reveal


ProviderFactory = Callable[[str, Optional[str], str, list], Provider]


def _fmt(ts: datetime) -> str:
    return ts.isoformat(sep=" ", timespec="seconds")


class IncidentAgent:
    def __init__(self, cfg: AgentConfig, provider_factory: ProviderFactory = make_provider):
        self.cfg = cfg
        self.provider_factory = provider_factory

    # -- helpers --------------------------------------------------------------

    def _llm(self, log: RunLog, provider: Provider, totals: Totals, step: int, purpose: str,
             use_tools: bool = True) -> Turn:
        attempt = 0
        limiter = shared_limiter(self.cfg.provider, provider.model, self.cfg.rpm)
        while True:
            waited = limiter.acquire()
            if waited > 0.5:
                totals.rate_limit_wait_ms += int(waited * 1000)
                log.event("rate_limit_wait", step=step, purpose=purpose, waited_s=round(waited, 2), rpm=self.cfg.rpm)
            t0 = time.perf_counter()
            try:
                turn = provider.generate(use_tools=use_tools)
            except Exception as exc:  # classify, maybe retry, otherwise propagate
                ms = int((time.perf_counter() - t0) * 1000)
                retryable = provider.is_retryable(exc)
                hint = provider.retry_after(exc)
                log.event("llm_error", step=step, purpose=purpose, attempt=attempt, latency_ms=ms,
                          error_type=type(exc).__name__, error=str(exc)[:MAX_ERROR_CHARS],
                          retryable=retryable, server_retry_after_s=hint)
                if not retryable or attempt >= self.cfg.max_retries:
                    raise
                if hint is not None:
                    delay = min(MAX_BACKOFF_S, hint + 1.0) + random.uniform(0, 1)
                else:
                    delay = min(MAX_BACKOFF_S, 2.0 * 2 ** attempt) + random.uniform(0, 1)
                log.event("llm_retry", step=step, attempt=attempt + 1, sleep_s=round(delay, 2),
                          basis="server_hint" if hint is not None else "exponential")
                totals.retries += 1
                attempt += 1
                time.sleep(delay)
                continue
            ms = int((time.perf_counter() - t0) * 1000)
            totals.llm_calls += 1
            totals.llm_ms += ms
            totals.input_tokens += turn.usage.input_tokens
            totals.output_tokens += turn.usage.output_tokens
            totals.cached_input_tokens += turn.usage.cached_input_tokens
            totals.thinking_tokens += turn.usage.thinking_tokens
            log.event("llm_call", step=step, purpose=purpose, model=turn.model, latency_ms=ms,
                      stop_reason=turn.stop_reason, usage=asdict(turn.usage), text=turn.text,
                      tool_calls=[{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls],
                      **({"extra": turn.extra} if turn.extra else {}))
            return turn

    def _run_tool(self, log: RunLog, box: ToolBox, step: int, call: ToolCall) -> tuple[ToolResult, int]:
        t0 = time.perf_counter()
        try:
            ok, content = box.call(call.name, call.args)
        except Exception as exc:  # a bug in our tool code: report it to the model and the log
            ok, content = False, f'{{"error": "internal tool error: {type(exc).__name__}"}}'
            log.event("tool_exception", step=step, call_id=call.id, name=call.name,
                      traceback=traceback.format_exc(limit=5))
        ms = int((time.perf_counter() - t0) * 1000)
        log.event("tool_call", step=step, call_id=call.id, name=call.name, args=call.args, ok=ok,
                  latency_ms=ms, output_chars=len(content), output=content)
        return ToolResult(call=call, content=content, is_error=not ok), ms

    def _maybe_compact(self, log: RunLog, provider: Provider, totals: Totals, step: int) -> None:
        if not self.cfg.compact_history:
            return
        removed = provider.compact(self.cfg.compact_keep_last, self.cfg.compact_max_chars)
        if removed:
            totals.compacted_chars += removed
            log.event("history_compacted", step=step, chars_removed=removed, keep_last=self.cfg.compact_keep_last)

    @staticmethod
    def _citation_feedback(index: LogIndex, report: dict, failures: list[dict]) -> str:
        """Tell the model exactly which citations failed and what the cited line really says."""
        items = []
        for f in failures:
            item = {"evidence_index": f["index"], "file": f.get("file"), "line": f.get("line"), "problem": f["status"]}
            try:
                fname = index.resolve_file(f.get("file"))
                rec = index.get(fname, int(f.get("line"))) if fname else None
            except (KeyError, TypeError, ValueError):
                rec = None
            if rec is not None:
                item["actual_line_text"] = rec.text[:400]
            if f.get("quote_found_at_lines"):
                item["quote_found_at_lines"] = f["quote_found_at_lines"]
            items.append(item)
        return json.dumps({
            "error": f"report rejected: {len(failures)} evidence quote(s) are not verbatim on the cited line",
            "failures": items,
            "instruction": "Fix the line number or the quote (copy text exactly from a tool result), or drop "
                           "the item, then call submit_report again. Do not reconstruct text you have not seen.",
        }, ensure_ascii=False)

    # -- main -----------------------------------------------------------------

    def run(self, inp: IncidentInput) -> RunResult:
        run_id = new_run_id()
        log = RunLog(self.cfg.runs_dir, run_id)
        totals = Totals()
        result = RunResult(run_id=run_id, status="error", log_path=str(log.path), totals=totals)
        try:
            log.event("run_start", input={"paths": inp.paths, "start": _fmt(inp.start), "end": _fmt(inp.end),
                                          "symptom": inp.symptom},
                      config={"provider": self.cfg.provider,
                              "model": self.cfg.model or DEFAULT_MODELS.get(self.cfg.provider),
                              "max_steps": self.cfg.max_steps, "tool_output_chars": self.cfg.tool_output_chars,
                              "rpm": self.cfg.rpm, "citation_guard": self.cfg.citation_guard,
                              "compact_history": self.cfg.compact_history},
                      system_prompt=prompts.SYSTEM_PROMPT, tools=[t["name"] for t in TOOL_SPECS])
            if inp.start >= inp.end:
                raise ValueError("incident window start must be before end")

            # Create the model client first so a missing API key fails before any work.
            provider = self.provider_factory(self.cfg.provider, self.cfg.model, prompts.SYSTEM_PROMPT, TOOL_SPECS)

            # 1. Retrieval setup: parse + redact all files (in parallel, per file).
            t0 = time.perf_counter()
            redactor = Redactor(load_salt(self.cfg.salt_path))
            result.redactor = redactor
            index = LogIndex.build(inp.paths, assume_year=inp.start.year, redactor=redactor)
            log.event("index_built", latency_ms=int((time.perf_counter() - t0) * 1000),
                      files=[{"file": f.name, "format": f.format, "lines": f.n_lines,
                              "first": f.first_ts, "last": f.last_ts, "untimed_lines": f.untimed_lines}
                             for f in index.files.values()],
                      redactions=dict(redactor.counts))
            box = ToolBox(index, inp.start, inp.end, self.cfg.tool_output_chars)

            year_assumed = [f.name for f in index.files.values() if f.format and not f.format_has_year]
            in_window = sum(1 for _ in index.iter_lines(None, inp.start, inp.end))
            coverage = None
            if in_window == 0:
                # Phase 2 re-run: on an empty window the model spent 7 calls / 46k tokens searching for
                # nothing. State the fact up front, with the data range that does exist.
                firsts = [f.first_ts for f in index.files.values() if f.first_ts]
                lasts = [f.last_ts for f in index.files.values() if f.last_ts]
                coverage = (min(firsts), max(lasts)) if firsts else None
                log.event("window_empty", data_range=coverage)
            task = prompts.task_message(_fmt(inp.start), _fmt(inp.end), inp.symptom, sorted(index.files), year_assumed,
                                        lines_in_window=in_window,
                                        data_range=(_fmt(coverage[0]), _fmt(coverage[1])) if coverage else None)
            provider.add_user(task)
            log.event("task_message", text=task)

            # 2. Plan (no tools available, so the plan is always an explicit logged step).
            plan = self._llm(log, provider, totals, step=0, purpose="plan", use_tools=False)
            log.event("plan", text=plan.text)
            provider.add_user(prompts.EXECUTE_MESSAGE)

            # 3. Tool loop.
            report: Optional[dict] = None
            nudges = 0
            fix_rounds = 0
            step = 0
            budget_warned = False
            while report is None:
                step += 1
                if step > self.cfg.max_steps + 1:
                    break
                if step == self.cfg.max_steps + 1 and not budget_warned:
                    provider.add_user(prompts.BUDGET_MESSAGE)
                    log.event("budget_exhausted", step=step)
                    budget_warned = True
                turn = self._llm(log, provider, totals, step=step, purpose="investigate")

                if not turn.tool_calls:
                    if turn.stop_reason == "refusal" or nudges >= self.cfg.max_nudges:
                        log.event("stopped_without_report", step=step, reason=turn.stop_reason)
                        break
                    nudges += 1
                    provider.add_user(prompts.NUDGE_MESSAGE)
                    log.event("nudge", step=step, count=nudges)
                    continue

                submits = [c for c in turn.tool_calls if c.name == TERMINAL_TOOL]
                others = [c for c in turn.tool_calls if c.name != TERMINAL_TOOL]

                results: list[ToolResult] = []
                if others:
                    t0 = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=min(4, len(others))) as pool:
                        outs = list(pool.map(lambda c: self._run_tool(log, box, step, c), others))
                    totals.tool_calls += len(others)
                    totals.tool_ms += int((time.perf_counter() - t0) * 1000)
                    results.extend(r for r, _ in outs)

                if submits:
                    call = submits[-1]
                    problems = validate_report(call.args)
                    log.event("report_submitted", step=step, call_id=call.id, report=call.args,
                              valid=not problems, problems=problems)
                    if not problems and self.cfg.citation_guard and fix_rounds < self.cfg.max_citation_fixes:
                        check = verify_report(call.args, index, inp.start, inp.end)
                        failures = [c for c in check["citations"] if c["status"] != "verified"]
                        if failures:
                            fix_rounds += 1
                            totals.citation_fix_rounds += 1
                            feedback = self._citation_feedback(index, call.args, failures)
                            log.event("citation_guard", step=step, round=fix_rounds, failures=failures,
                                      feedback=feedback)
                            problems = ["citation check failed"]
                            results.append(ToolResult(call=call, is_error=True, content=feedback))
                            for extra in submits[:-1]:
                                results.append(ToolResult(call=extra, is_error=True,
                                                          content='{"error": "only one submit_report per turn"}'))
                            provider.add_tool_results(results)
                            self._maybe_compact(log, provider, totals, step)
                            continue
                    if not problems:
                        report = call.args
                        break
                    results.append(ToolResult(call=call, is_error=True,
                                              content='{"error": "report rejected: ' + "; ".join(problems) + '"}'))
                    for extra in submits[:-1]:
                        results.append(ToolResult(call=extra, is_error=True,
                                                  content='{"error": "only one submit_report per turn"}'))
                provider.add_tool_results(results)
                self._maybe_compact(log, provider, totals, step)

            # 4. Verify citations deterministically.
            if report is not None:
                verification = verify_report(report, index, inp.start, inp.end)
                log.event("verification", **verification)
                result.report, result.verification, result.status = report, verification, "completed"
            else:
                result.status = "no_report"
        except Exception as exc:
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"
            log.event("run_error", error=result.error, traceback=traceback.format_exc(limit=8))
        finally:
            result.wall_ms = log.elapsed_ms()
            log.event("run_end", status=result.status, wall_ms=result.wall_ms, totals=asdict(totals),
                      final_output=result.report, verification_summary=(
                          {k: result.verification[k] for k in ("total", "verified", "all_verified",
                                                               "root_cause_verified")}
                          if result.verification else None))
            log.close()
        return result
