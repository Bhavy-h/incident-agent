from datetime import datetime

import pytest

from incident_agent.logparse import FORMATS, detect_format, extract_level, match_ts, parse_when

SAMPLES = {
    "hdfs": ("081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 terminating", datetime(2008, 11, 9, 20, 36, 15)),
    "apache": ("[Sun Dec 04 04:47:44 2005] [error] mod_jk child workerEnv in error state 6", datetime(2005, 12, 4, 4, 47, 44)),
    "syslog": ("Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 1.2.3.4", datetime(2017, 12, 10, 6, 55, 46)),
    "iso": ("2015-10-18 18:01:47,978 INFO [main] org.apache.hadoop.X: hi", datetime(2015, 10, 18, 18, 1, 47, 978000)),
    "bgl": ("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02 RAS KERNEL INFO x",
            datetime(2005, 6, 3, 15, 42, 50, 675872)),
    "slash_yy": ("17/06/09 20:10:40 INFO executor.CoarseGrainedExecutorBackend: Registered", datetime(2017, 6, 9, 20, 10, 40)),
    "healthapp": ("20171223-22:15:29:606|Step_LSC|30002312|onStandStepChanged 3579", datetime(2017, 12, 23, 22, 15, 29, 606000)),
    "android": ("03-17 16:13:38.811  1702  2395 D WindowManager: x", datetime(2017, 3, 17, 16, 13, 38, 811000)),
    "proxifier": ("[10.30 16:49:06] chrome.exe - proxy.example.com:5070 open through proxy", datetime(2017, 10, 30, 16, 49, 6)),
    "thunderbird": ("- 1131566461 2005.11.09 dn228 Nov 9 12:01:01 dn228/dn228 crond[2915]: x", datetime(2005, 11, 9, 12, 1, 1)),
}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_each_format_parses_and_is_detected(name):
    line, expected = SAMPLES[name]
    fmt = detect_format([line] * 5, assume_year=2017)
    assert fmt is not None and fmt.name == name
    m = match_ts(fmt, line, 2017)
    assert m is not None and m.ts == expected


def test_openstack_prefix_does_not_confuse_iso():
    line = "nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server x"
    fmt = detect_format([line], 2017)
    assert fmt.name == "iso"
    assert match_ts(fmt, line, 2017).ts == datetime(2017, 5, 16, 0, 0, 0, 8000)


def test_yearless_formats_flagged():
    assert {f.name for f in FORMATS if not f.has_year} == {"syslog", "android", "proxifier"}


@pytest.mark.parametrize("line,level", [
    ("2015-07-29 19:04:29,071 - WARN  [SendWorker] - x", "WARN"),
    ("[Sun Dec 04 04:47:44 2005] [error] mod_jk", "ERROR"),
    ("[Sun Dec 04 04:47:44 2005] [notice] jk2_init()", "INFO"),
    ("2016-09-28 04:30:30, Info                  CBS    Loaded", "INFO"),
    ("03-17 16:13:38.811  1702  2395 E WindowManager: x", "ERROR"),
    ("- 1 2005.06.03 R02 2005-06-03-15.42.50.675872 R02 RAS KERNEL FATAL data TLB error interrupt", "FATAL"),
    ("Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster", None),
])
def test_extract_level(line, level):
    assert extract_level(line) == level


def test_parse_when_forms():
    assert parse_when("2024-03-01 10:01") == datetime(2024, 3, 1, 10, 1)
    assert parse_when("2024-03-01T10:01:02") == datetime(2024, 3, 1, 10, 1, 2)
    with pytest.raises(ValueError):
        parse_when("yesterday")
