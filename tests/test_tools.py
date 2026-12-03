import json
from pathlib import Path

import pytest

from incident_agent.index import LogIndex
from incident_agent.logparse import parse_when
from incident_agent.redact import Redactor
from incident_agent.tools import ToolBox, validate_report
from incident_agent.verify import verify_report

FX = Path(__file__).parent / "fixtures"


@pytest.fixture
def box():
    idx = LogIndex.build([str(FX)], assume_year=2024, redactor=Redactor(b"k" * 32))
    return ToolBox(idx, parse_when("2024-03-01 10:00:30"), parse_when("2024-03-01 10:01:30"))


def call(box, name, **args):
    ok, out = box.call(name, args)
    return ok, json.loads(out)


def test_continuation_lines_inherit_time_and_level(box):
    rec = box.index.get("app.log", 5)  # "java.lang.IllegalStateException: pool exhausted"
    assert rec.continuation and rec.level == "ERROR" and rec.ts == parse_when("2024-03-01 10:01:02")


def test_yearless_syslog_uses_assumed_year(box):
    fi = box.index.files["auth.log"]
    assert fi.format == "syslog" and not fi.format_has_year
    assert fi.first_ts == parse_when("2024-03-01 10:00:59")


def test_list_sources_counts_window(box):
    ok, out = call(box, "list_sources")
    assert ok
    by = {s["file"]: s for s in out["sources"]}
    assert by["app.log"]["lines_in_window"] == 5  # 10:01:00 .. 10:01:03 incl. 2 continuation lines
    assert by["auth.log"]["year_assumed"] is True


def test_search_filters_and_redaction(box):
    ok, out = call(box, "search_logs", query="failed", min_level="ERROR", file="app.log")
    assert ok and out["total_matches"] == 1
    assert "alice" not in out["results"][0]["text"] and "192.168.1.20" not in out["results"][0]["text"]
    ok, out = call(box, "search_logs", query="password", file="auth.log", start="2024-03-01 10:01:00")
    assert out["total_matches"] == 1 and out["results"][0]["line"] == 2


def test_search_bad_regex_is_model_error(box):
    ok, out = call(box, "search_logs", query="(unclosed", regex=True)
    assert not ok and "invalid regex" in out["error"]


def test_unknown_file_is_model_error(box):
    ok, out = call(box, "read_context", file="nope.log", line=1)
    assert not ok and "unknown file" in out["error"]


def test_read_context_bounds(box):
    ok, out = call(box, "read_context", file="app.log", line=1, before=5, after=1)
    assert ok and [l["line"] for l in out["lines"]] == [1, 2]
    ok, out = call(box, "read_context", file="app.log", line=99)
    assert not ok


def test_summarize_new_in_window_and_time_order(box):
    ok, out = call(box, "summarize_window", start="2024-03-01 10:00:00", end="2024-03-01 10:10:00", file="unsorted.log")
    assert ok
    ok, out = call(box, "summarize_window", start="2024-03-01 09:00:00", end="2024-03-01 11:00:00", min_level="WARN")
    rows = {r["template"]: r for r in out["templates"]}
    assert all(r["new_in_window"] for r in rows.values())  # nothing before 09:00


def test_summarize_first_last_by_time_not_file_order(tmp_path):
    p = tmp_path / "u.log"
    p.write_text("2024-03-01 10:05:00,000 WARN [x] disk slow 1\n"
                 "2024-03-01 09:59:00,000 WARN [x] disk slow 2\n"
                 "2024-03-01 10:01:00,000 WARN [x] disk slow 3\n")
    idx = LogIndex.build([str(p)], 2024, Redactor(b"k" * 32))
    b = ToolBox(idx, parse_when("2024-03-01 09:00"), parse_when("2024-03-01 11:00"))
    ok, out = b.call("summarize_window", {"start": "2024-03-01 09:00", "end": "2024-03-01 11:00"})
    row = json.loads(out)["templates"][0]
    assert row["count"] == 3 and row["first"]["line"] == 2 and row["last"]["line"] == 1


def test_output_is_capped(box):
    box.max_output_chars = 600
    ok, out = call(box, "search_logs", query="2024", limit=100)
    assert ok and "output_truncated" in out


def test_validate_report():
    assert validate_report({"status": "root_cause_found", "root_cause": "x", "evidence": []})
    assert not validate_report({"status": "no_incident_found", "root_cause": "nothing abnormal", "evidence": []})


def test_verify_citations(box):
    rep = {"evidence": [
        {"role": "root_cause", "file": "app.log", "line": 4, "quote": "Could not acquire connection: pool exhausted"},
        {"role": "symptom", "file": "app.log", "line": 3, "quote": "Could not acquire connection"},
        {"role": "context", "file": "app.log", "line": 500, "quote": "Service started ok ok"},
        {"role": "context", "file": "ghost.log", "line": 1, "quote": "whatever whatever"},
    ]}
    v = verify_report(rep, box.index, box.window_start, box.window_end)
    st = [c["status"] for c in v["citations"]]
    assert st == ["verified", "quote_not_on_line", "line_out_of_range", "unknown_file"]
    assert v["citations"][1]["quote_found_at_lines"] == [4]
    assert v["root_cause_verified"] and not v["all_verified"]
