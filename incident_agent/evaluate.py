"""Run the agent over a batch of incident cases and summarise.

Cases run concurrently, bounded by --parallel, because each run is fully
independent: its own provider client, its own index, its own log file. Keep
parallelism low on free tiers; the per-run retry/backoff absorbs 429s.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .agent import AgentConfig, IncidentAgent, IncidentInput, RunResult
from .logparse import parse_when


def _grade(case: dict, res: RunResult) -> dict:
    """Light automatic grading. Keyword hits are a hint for a human reader, not ground truth."""
    exp = case.get("expect", {})
    g: dict = {}
    rep = res.report or {}
    if "status" in exp:
        g["status_ok"] = rep.get("status") == exp["status"]
    if exp.get("keywords_any"):
        hay = (rep.get("root_cause", "") + " " + " ".join(str(e.get("quote", "")) for e in rep.get("evidence", []))).lower()
        g["keyword_hit"] = any(k.lower() in hay for k in exp["keywords_any"])
    if res.verification:
        g["citations"] = f"{res.verification['verified']}/{res.verification['total']}"
    return g


def run_cases(cases_path: Path, cfg: AgentConfig, parallel: int = 1, only: list[str] | None = None) -> str:
    cases = json.loads(cases_path.read_text())
    if only:
        cases = [c for c in cases if c["id"] in only]

    def one(case: dict) -> dict:
        agent = IncidentAgent(cfg)
        try:
            inp = IncidentInput(paths=case["logs"], start=parse_when(case["start"]), end=parse_when(case["end"]),
                                symptom=case.get("symptom"))
        except ValueError as e:
            return {"id": case["id"], "status": "bad_case", "error": str(e)}
        res = agent.run(inp)
        return {"id": case["id"], "run_id": res.run_id, "status": res.status, "error": res.error,
                "root_cause": (res.report or {}).get("root_cause"), "grade": _grade(case, res),
                "wall_s": round(res.wall_ms / 1000, 1), "totals": asdict(res.totals), "log": res.log_path}

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        rows = list(pool.map(one, cases))

    out_path = cfg.runs_dir / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2, default=str))

    lines = [f"{'case':<28} {'status':<10} {'cites':<6} {'kw':<5} {'steps':>5} {'tok_in':>7} {'secs':>6}  root cause"]
    for r in rows:
        g = r.get("grade", {})
        t = r.get("totals", {})
        lines.append(f"{r['id']:<28} {r['status']:<10} {g.get('citations', '-'):<6} "
                     f"{str(g.get('keyword_hit', '-')):<5} {t.get('llm_calls', 0):>5} {t.get('input_tokens', 0):>7} "
                     f"{r.get('wall_s', 0):>6}  {(r.get('root_cause') or r.get('error') or '')[:70]}")
    lines.append(f"\nsummary written to {out_path}")
    return "\n".join(lines)
