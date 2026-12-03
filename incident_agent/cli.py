"""Command line entry point: python -m incident_agent <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import AgentConfig, IncidentAgent, IncidentInput
from .analysis import show, stats
from .evaluate import run_cases
from .logparse import parse_when
from .providers import DEFAULT_RPM
from .render import render


def _cfg(a: argparse.Namespace) -> AgentConfig:
    rpm = a.rpm if a.rpm is not None else DEFAULT_RPM.get(a.provider, 0)
    return AgentConfig(provider=a.provider, model=a.model, max_steps=a.max_steps, runs_dir=Path(a.runs_dir),
                       rpm=rpm, citation_guard=not a.no_citation_guard, compact_history=a.compact_history)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    import os

    p = argparse.ArgumentParser(prog="incident_agent",
                                description="Find the root cause of an incident in log files, with verified citations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--provider", default=os.environ.get("LLM_PROVIDER", "gemini"),
                        choices=["gemini", "anthropic", "groq", "ollama", "openai"])
        sp.add_argument("--model", default=os.environ.get("LLM_MODEL") or None)
        sp.add_argument("--max-steps", type=int, default=12)
        sp.add_argument("--runs-dir", default="runs")
        sp.add_argument("--rpm", type=int, default=int(os.environ["LLM_RPM"]) if os.environ.get("LLM_RPM") else None,
                        help="max model requests per minute, shared by all runs (default: provider free-tier limit)")
        sp.add_argument("--compact-history", action="store_true",
                        help="shorten tool outputs older than the last 2 tool turns to cut input tokens")
        sp.add_argument("--no-citation-guard", action="store_true",
                        help="disable in-loop citation checking (to reproduce Phase 1 behaviour)")

    inv = sub.add_parser("investigate", help="investigate one incident")
    inv.add_argument("--logs", nargs="+", required=True, help="log files or directories")
    inv.add_argument("--start", required=True, help="window start 'YYYY-MM-DD HH:MM[:SS]'")
    inv.add_argument("--end", required=True, help="window end 'YYYY-MM-DD HH:MM[:SS]'")
    inv.add_argument("--symptom", help="what was observed, in plain words")
    inv.add_argument("--reveal", action="store_true", help="show original values for pseudonyms in THIS terminal only")
    inv.add_argument("--json", action="store_true", help="print the report as JSON")
    common(inv)

    ev = sub.add_parser("eval", help="run a batch of cases")
    ev.add_argument("--cases", default="eval/cases.json")
    ev.add_argument("--parallel", type=int, default=1)
    ev.add_argument("--only", nargs="*", help="case ids to run")
    common(ev)

    sh = sub.add_parser("show", help="pretty-print one run log")
    sh.add_argument("log", help="path to runs/<id>.jsonl, or 'latest'")
    sh.add_argument("--runs-dir", default="runs")
    sh.add_argument("--full", action="store_true", help="do not shorten long fields")

    st = sub.add_parser("stats", help="aggregate statistics over all run logs")
    st.add_argument("--runs-dir", default="runs")

    a = p.parse_args(argv)

    if a.cmd == "investigate":
        try:
            inp = IncidentInput(paths=a.logs, start=parse_when(a.start), end=parse_when(a.end), symptom=a.symptom)
        except ValueError as e:
            p.error(str(e))
        res = IncidentAgent(_cfg(a)).run(inp)
        if a.json:
            print(json.dumps({"run_id": res.run_id, "status": res.status, "report": res.report,
                              "verification": res.verification, "error": res.error, "log": res.log_path},
                             indent=2, default=str))
        else:
            print(render(res, reveal=a.reveal))
        return 0 if res.status == "completed" else 1

    if a.cmd == "eval":
        print(run_cases(Path(a.cases), _cfg(a), parallel=a.parallel, only=a.only))
        return 0

    if a.cmd == "show":
        path = Path(a.log)
        if a.log == "latest":
            logs = sorted(Path(a.runs_dir).glob("*.jsonl"))
            if not logs:
                p.error(f"no run logs in {a.runs_dir}")
            path = logs[-1]
        print(show(path, full=a.full))
        return 0

    if a.cmd == "stats":
        print(stats(Path(a.runs_dir)))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
