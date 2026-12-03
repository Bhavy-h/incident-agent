"""End-to-end agent loop tests with a scripted model (no network)."""

import json
from pathlib import Path

import pytest

from incident_agent import agent as agent_mod
from incident_agent.agent import AgentConfig, IncidentAgent, IncidentInput
from incident_agent.logparse import parse_when
from incident_agent.providers.fake import FakeProvider, calls, text

FX = Path(__file__).parent / "fixtures"

GOOD_REPORT = {
    "status": "root_cause_found", "root_cause": "DB connection pool exhausted", "category": "resource_exhaustion",
    "confidence": "high",
    "evidence": [{"role": "root_cause", "file": "app.log", "line": 4, "quote": "Could not acquire connection: pool exhausted"}],
}


def run(tmp_path, script, **cfg):
    fake = FakeProvider(script)
    c = AgentConfig(provider="fake", runs_dir=tmp_path / "runs", salt_path=tmp_path / "salt", **cfg)
    res = IncidentAgent(c, provider_factory=lambda *a: fake).run(
        IncidentInput(paths=[str(FX)], start=parse_when("2024-03-01 10:00:30"), end=parse_when("2024-03-01 10:01:30"),
                      symptom="requests timing out"))
    events = [json.loads(l) for l in Path(res.log_path).read_text().splitlines()]
    return res, events, fake


def kinds(events):
    return [e["event"] for e in events]


def test_happy_path_logs_everything(tmp_path):
    res, ev, fake = run(tmp_path, [
        text("1. list sources 2. summarise 3. submit"),
        calls(("list_sources", {}), ("summarize_window", {"start": "2024-03-01 10:00:30", "end": "2024-03-01 10:01:30"})),
        calls(("submit_report", GOOD_REPORT)),
    ])
    assert res.status == "completed"
    assert res.verification["root_cause_verified"]
    k = kinds(ev)
    for needed in ["run_start", "index_built", "task_message", "plan", "llm_call", "tool_call", "report_submitted",
                   "verification", "run_end"]:
        assert needed in k
    assert k.count("tool_call") == 2
    end = ev[-1]
    assert end["totals"]["llm_calls"] == 3 and end["totals"]["input_tokens"] > 0
    # Nothing un-redacted reaches the log.
    raw = Path(res.log_path).read_text()
    assert "alice" not in raw and "192.168.1.20" not in raw and "203.0.113.9" not in raw


def test_invalid_report_is_rejected_then_fixed(tmp_path):
    bad = dict(GOOD_REPORT, evidence=[])
    res, ev, fake = run(tmp_path, [text("plan"), calls(("submit_report", bad)), calls(("submit_report", GOOD_REPORT))])
    assert res.status == "completed"
    subs = [e for e in ev if e["event"] == "report_submitted"]
    assert [s["valid"] for s in subs] == [False, True]


def test_text_only_turns_are_nudged_then_stop(tmp_path):
    res, ev, _ = run(tmp_path, [text("plan"), text("hmm"), text("still thinking"), text("done?")], max_nudges=2)
    assert res.status == "no_report"
    assert kinds(ev).count("nudge") == 2


def test_tool_error_goes_back_to_model(tmp_path):
    res, ev, fake = run(tmp_path, [text("plan"), calls(("read_context", {"file": "nope.log", "line": 1})),
                                   calls(("submit_report", GOOD_REPORT))])
    tc = [e for e in ev if e["event"] == "tool_call"][0]
    assert tc["ok"] is False and "unknown file" in tc["output"]
    assert res.status == "completed"


class Http429(Exception):
    status_code = 429


class Http400(Exception):
    status_code = 400


def test_retryable_error_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod.time, "sleep", lambda s: None)
    res, ev, _ = run(tmp_path, [text("plan"), Http429("slow down"), calls(("submit_report", GOOD_REPORT))])
    assert res.status == "completed" and res.totals.retries == 1
    assert "llm_retry" in kinds(ev)


def test_non_retryable_error_fails_run(tmp_path):
    res, ev, _ = run(tmp_path, [text("plan"), Http400("bad request")])
    assert res.status == "error" and "Http400" in res.error
    assert kinds(ev)[-1] == "run_end"


def test_step_budget(tmp_path):
    script = [text("plan")] + [calls(("list_sources", {}))] * 3 + [calls(("submit_report", GOOD_REPORT))]
    res, ev, _ = run(tmp_path, script, max_steps=3)
    assert "budget_exhausted" in kinds(ev) and res.status == "completed"


def test_bad_window_is_an_error(tmp_path):
    fake = FakeProvider([])
    c = AgentConfig(provider="fake", runs_dir=tmp_path / "runs", salt_path=tmp_path / "salt")
    res = IncidentAgent(c, provider_factory=lambda *a: fake).run(
        IncidentInput(paths=[str(FX)], start=parse_when("2024-03-02"), end=parse_when("2024-03-01")))
    assert res.status == "error" and "before end" in res.error
