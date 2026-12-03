"""Tests for the Phase 2 changes: rate limiting / retries, citation guard, tool fixes."""

import json
from pathlib import Path

import pytest

from incident_agent import agent as agent_mod
from incident_agent.agent import AgentConfig, IncidentAgent, IncidentInput
from incident_agent.index import LogIndex
from incident_agent.logparse import parse_when
from incident_agent.providers.base import Provider
from incident_agent.providers.fake import FakeProvider, calls, text
from incident_agent.ratelimit import RateLimiter
from incident_agent.redact import Redactor
from incident_agent.tools import ToolBox

FX = Path(__file__).parent / "fixtures"

GEMINI_429_MINUTE = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for metric: "
                     "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 15. "
                     "Please retry in 37.4s.', 'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
                     "'retryDelay': '37s'}]}}")
GEMINI_429_DAY = "429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"


class Err429(Exception):
    code = 429


# ---- rate limiting / retries --------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_rate_limiter_paces_to_rpm():
    c = FakeClock()
    lim = RateLimiter(3, clock=c.now, sleep=c.sleep)
    waits = [lim.acquire() for _ in range(4)]
    assert waits[:3] == [0.0, 0.0, 0.0]
    assert waits[3] >= 59.9  # 4th call must wait for the 60s window to slide


def test_rate_limiter_disabled():
    assert RateLimiter(0).acquire() == 0.0


def test_retry_hint_and_daily_quota():
    assert Provider.retry_after(Err429(GEMINI_429_MINUTE)) == 37.4
    assert Provider.is_retryable(Err429(GEMINI_429_MINUTE))
    assert not Provider.is_retryable(Err429(GEMINI_429_DAY))


GOOD = {"status": "root_cause_found", "root_cause": "DB pool exhausted", "category": "resource_exhaustion",
        "confidence": "high",
        "evidence": [{"role": "root_cause", "file": "app.log", "line": 4,
                      "quote": "Could not acquire connection: pool exhausted"}]}


def run(tmp_path, script, **cfg):
    fake = FakeProvider(script)
    c = AgentConfig(provider="fake", runs_dir=tmp_path / "runs", salt_path=tmp_path / "salt", **cfg)
    res = IncidentAgent(c, provider_factory=lambda *a: fake).run(
        IncidentInput(paths=[str(FX)], start=parse_when("2024-03-01 10:00:30"), end=parse_when("2024-03-01 10:01:30")))
    ev = [json.loads(l) for l in Path(res.log_path).read_text().splitlines()]
    return res, ev, fake


def test_server_hint_drives_backoff_and_long_waits_survive(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(agent_mod.time, "sleep", lambda s: slept.append(s))
    # Five 429s in a row: the old policy (4 retries, max 16s) would have given up.
    script = [text("plan")] + [Err429(GEMINI_429_MINUTE)] * 5 + [calls(("submit_report", GOOD))]
    res, ev, _ = run(tmp_path, script)
    assert res.status == "completed" and res.totals.retries == 5
    retries = [e for e in ev if e["event"] == "llm_retry"]
    assert all(r["basis"] == "server_hint" for r in retries)
    assert all(38 <= s <= 39.5 for s in slept)
    err = next(e for e in ev if e["event"] == "llm_error")
    assert "retryDelay" in err["error"]  # full error kept, not cut at 500 chars


def test_daily_quota_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod.time, "sleep", lambda s: None)
    res, ev, _ = run(tmp_path, [text("plan"), Err429(GEMINI_429_DAY)])
    assert res.status == "error" and res.totals.retries == 0


# ---- citation guard ----------------------------------------------------------

BAD = dict(GOOD, evidence=[{"role": "root_cause", "file": "app.log", "line": 3,  # right text, wrong line
                            "quote": "Could not acquire connection: pool exhausted"}])


def test_guard_rejects_bad_citation_and_model_fixes_it(tmp_path):
    res, ev, fake = run(tmp_path, [text("plan"), calls(("submit_report", BAD)), calls(("submit_report", GOOD))])
    assert res.status == "completed" and res.verification["all_verified"]
    g = [e for e in ev if e["event"] == "citation_guard"]
    assert len(g) == 1 and g[0]["failures"][0]["status"] == "quote_not_on_line"
    fb = json.loads(g[0]["feedback"])
    assert fb["failures"][0]["quote_found_at_lines"] == [4]
    assert "Connection pool usage" in fb["failures"][0]["actual_line_text"]
    assert res.totals.citation_fix_rounds == 1


def test_guard_gives_up_after_max_rounds(tmp_path):
    res, ev, _ = run(tmp_path, [text("plan")] + [calls(("submit_report", BAD))] * 3, max_citation_fixes=2)
    assert res.status == "completed" and not res.verification["all_verified"]
    assert [e["event"] for e in ev].count("citation_guard") == 2


def test_guard_can_be_disabled(tmp_path):
    res, ev, _ = run(tmp_path, [text("plan"), calls(("submit_report", BAD))], citation_guard=False)
    assert res.status == "completed" and "citation_guard" not in [e["event"] for e in ev]


# ---- tool fixes --------------------------------------------------------------

@pytest.fixture
def box():
    idx = LogIndex.build([str(FX)], assume_year=2024, redactor=Redactor(b"k" * 32))
    return ToolBox(idx, parse_when("2024-03-01 10:00:30"), parse_when("2024-03-01 10:01:30"))


def test_search_without_query_lists_filtered_lines(box):
    ok, out = box.call("search_logs", {"file": "app.log", "min_level": "ERROR"})
    out = json.loads(out)
    assert ok and out["total_matches"] == 4  # 2 ERROR lines + 2 continuation lines
    ok, out = box.call("search_logs", {})
    assert not ok and "at least one filter" in out


def test_unknown_tool_lists_valid_names(box):
    ok, out = box.call("search_log", {"query": "x"})
    assert not ok and "search_logs" in out


def test_levelless_format_gets_inferred_levels(box):
    fi = box.index.files["auth.log"]
    assert fi.levels_inferred and not box.index.files["app.log"].levels_inferred
    rec = box.index.get("auth.log", 1)  # "Failed password for ..."
    assert rec.level == "ERROR" and rec.level_inferred
    ok, out = box.call("search_logs", {"file": "auth.log", "min_level": "ERROR"})
    res = json.loads(out)["results"]
    assert [r["line"] for r in res] == [1] and res[0]["level_inferred"] is True


def test_summarize_shows_last_example(box):
    ok, out = box.call("summarize_window", {"start": "2024-03-01 09:00", "end": "2024-03-01 11:00"})
    t = json.loads(out)["templates"][0]
    assert "first_example" in t and "last_example" in t


# ---- transport errors (Phase 2 re-run: RemoteProtocolError killed the hdfs-block-serving run) ----

def test_transport_errors_are_retryable():
    httpx = pytest.importorskip("httpx2") if not _has("httpx") else __import__("httpx")
    assert Provider.is_retryable(httpx.RemoteProtocolError("Server disconnected without sending a response."))
    assert Provider.is_retryable(httpx.ReadTimeout("timed out"))
    wrapped = RuntimeError("sdk wrapper")
    wrapped.__cause__ = httpx.RemoteProtocolError("Server disconnected")
    assert Provider.is_retryable(wrapped)
    assert not Provider.is_retryable(ValueError("bad argument"))


def test_disconnect_mid_run_is_retried(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx2") if not _has("httpx") else __import__("httpx")
    monkeypatch.setattr(agent_mod.time, "sleep", lambda s: None)
    res, ev, _ = run(tmp_path, [text("plan"), httpx.RemoteProtocolError("Server disconnected"),
                                calls(("submit_report", GOOD))])
    assert res.status == "completed" and res.totals.retries == 1


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


# ---- improvements from the second eval --------------------------------------------------------

from incident_agent.providers.base import ToolCall, ToolResult  # noqa: E402


def _results(n, size):
    return [ToolResult(call=ToolCall(id=f"c{i}", name="search_logs", args={}), content="x" * size) for i in range(n)]


def test_gemini_compaction_shortens_only_old_tool_outputs(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    from incident_agent.providers.gemini import GeminiProvider
    from google.genai import types
    g = GeminiProvider("m", "sys", [])
    g.add_user("task")
    for _ in range(3):
        g.contents.append(types.Content(role="model", parts=[types.Part(text="thinking")]))
        g.add_tool_results(_results(1, 5000))
    removed = g.compact(keep_last=2, max_chars=1200)
    outs = [c.parts[0].function_response.response["output"] for c in g.contents
            if c.parts and c.parts[0].function_response]
    assert removed == 3800
    assert "older tool output shortened" in outs[0] and len(outs[1]) == len(outs[2]) == 5000
    assert g.compact(keep_last=2, max_chars=1200) == 0  # idempotent
    assert all(c.parts[0].text == "thinking" for c in g.contents if c.role == "model")


def test_openai_compaction(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    from incident_agent.providers.openai_compat import OpenAICompatProvider
    o = OpenAICompatProvider("m", "sys", [], flavour="groq")
    for _ in range(3):
        o.messages.append({"role": "assistant", "content": ""})
        o.add_tool_results(_results(2, 3000))
    assert o.compact(keep_last=1, max_chars=1000) == 4 * 2000


def test_compaction_flag_logs_event(tmp_path):
    class CompactingFake(FakeProvider):
        def compact(self, keep_last, max_chars):
            return 123
    fake = CompactingFake([text("plan"), calls(("list_sources", {})), calls(("submit_report", GOOD))])
    c = AgentConfig(provider="fake", runs_dir=tmp_path / "runs", salt_path=tmp_path / "salt", compact_history=True)
    res = IncidentAgent(c, provider_factory=lambda *a: fake).run(
        IncidentInput(paths=[str(FX)], start=parse_when("2024-03-01 10:00:30"), end=parse_when("2024-03-01 10:01:30")))
    ev = [json.loads(l) for l in Path(res.log_path).read_text().splitlines()]
    assert "history_compacted" in [e["event"] for e in ev] and res.totals.compacted_chars == 123


def test_empty_window_is_stated_up_front(tmp_path):
    fake = FakeProvider([text("plan"), calls(("submit_report", {
        "status": "no_incident_found", "root_cause": "no data in window", "category": "unknown",
        "confidence": "high", "evidence": []}))])
    c = AgentConfig(provider="fake", runs_dir=tmp_path / "runs", salt_path=tmp_path / "salt")
    res = IncidentAgent(c, provider_factory=lambda *a: fake).run(
        IncidentInput(paths=[str(FX)], start=parse_when("2030-01-01 00:00"), end=parse_when("2030-01-01 01:00")))
    task = fake.history[0][1]
    assert "no log line falls inside the incident window" in task and "2024-03-01" in task
    ev = [json.loads(l) for l in Path(res.log_path).read_text().splitlines()]
    assert "window_empty" in [e["event"] for e in ev]


def test_nested_quantifier_regex_rejected(box):
    ok, out = box.call("search_logs", {"query": "(a+)+$", "regex": True})
    assert not ok and "nested quantifier" in out
    ok, _ = box.call("search_logs", {"query": "fail(ed|ure)", "regex": True})
    assert ok
