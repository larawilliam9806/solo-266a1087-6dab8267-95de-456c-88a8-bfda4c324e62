import csv
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joinlog
from joinlog import Config, InputError, JoinEngine, TempSpaceExceeded


def make_engine(tmp_path, memory=10, temp_mb=64):
    return JoinEngine(str(tmp_path / "work"), Config(memory, temp_mb * 1024 * 1024))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    return str(path)


def collect(engine):
    return list(csv.reader(io.StringIO(
        b"".join(joinlog.iter_csv(engine)).decode("utf-8"))))


def test_left_join_keeps_unmatched_entries_and_drops_orphan_upstream_rows(tmp_path):
    entries = write(tmp_path / "e.csv", [["a"], ["b"], ["c"]])
    upstream = write(tmp_path / "u.csv", [
        ["a", "gw-1", "200"],
        ["a", "gw-2", "502"],
        ["c", "gw-3", "201"],
        ["zzz", "gw-9", "404"],   # no entry row: not part of the left join
    ])
    e = make_engine(tmp_path)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
    rows = collect(e)
    assert rows[0] == ["request", "call_no", "instance", "status"]
    body = rows[1:]
    assert body == [
        ["a", "1", "gw-1", "200"],
        ["a", "2", "gw-2", "502"],
        ["b", "", "", ""],
        ["c", "1", "gw-3", "201"],
    ]
    assert e.stats.unmatched_upstream == 1
    assert e.stats.unmatched_entries == 1
    assert e.stats.entry_rows == 3
    assert e.stats.upstream_rows == 4
    assert e.stats.matched_calls == 3


def test_single_request_with_more_calls_than_memory_is_complete(tmp_path):
    entries = write(tmp_path / "e.csv", [["hot"], ["cold"]])
    calls = [["hot", "inst-%d" % i, str(200 + i)] for i in range(500)]
    calls.append(["cold", "gw", "204"])
    upstream = write(tmp_path / "u.csv", calls)

    e = make_engine(tmp_path, memory=7)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
    assert e.stats.spool_batches > 1
    rows = collect(e)
    hot = [r for r in rows[1:] if r[0] == "hot"]
    assert len(hot) == 500
    assert hot[0][1:] == ["1", "inst-0", "200"]
    assert hot[-1][1:] == ["500", "inst-499", "699"]
    assert [r for r in rows if r[0] == "cold"] == [["cold", "1", "gw", "204"]]
    e.finish()
    assert e.stats.temp_peak > 0


def test_memory_limit_of_one_record_still_produces_full_result(tmp_path):
    entries = write(tmp_path / "e.csv", [["r%d" % i] for i in range(50)])
    upstream = write(tmp_path / "u.csv", [["r%d" % i, "i", "200"] for i in range(50)])
    e = make_engine(tmp_path, memory=1)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
    rows = collect(e)
    assert len(rows) == 51
    assert [r[0] for r in rows[1:]] == ["r%d" % i for i in range(50)]


def test_temp_budget_is_enforced_and_message_is_explanatory(tmp_path):
    entries = write(tmp_path / "e.csv", [["hot"]])
    upstream = write(tmp_path / "u.csv", [["hot", "inst-%d" % i, "200"] for i in range(2000)])
    e = JoinEngine(str(tmp_path / "work"), Config(2, 32 * 1024))
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with pytest.raises(TempSpaceExceeded) as info:
        with open(upstream, "rb") as fh:
            e.load_upstream(fh)
    assert "临时盘空间不足" in str(info.value)


def test_temp_peak_counts_unpublished_result(tmp_path):
    entries = write(tmp_path / "e.csv", [["a"]])
    upstream = write(tmp_path / "u.csv", [["a", "i", "200"]])
    e = make_engine(tmp_path)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
    for _ in joinlog.iter_csv(e):
        pass
    e.finish()
    assert e.stats.temp_peak >= joinlog.dir_size(e.workdir) > 0


def test_duplicate_entry_is_rejected(tmp_path):
    entries = write(tmp_path / "e.csv", [["a"], ["a"]])
    e = make_engine(tmp_path)
    with open(entries, "rb") as fh:
        with pytest.raises(InputError):
            e.load_entries(fh)


def test_wrong_column_count_is_rejected(tmp_path):
    entries = write(tmp_path / "e.csv", [["a", "b"]])
    e = make_engine(tmp_path)
    with open(entries, "rb") as fh:
        with pytest.raises(InputError):
            e.load_entries(fh)


def test_sources_are_read_once(tmp_path):
    entries = write(tmp_path / "e.csv", [["a"], ["b"]])
    upstream = write(tmp_path / "u.csv", [["a", "i", "200"], ["b", "i", "200"]])
    e = make_engine(tmp_path)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
        assert fh.tell() == os.path.getsize(entries)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
        assert fh.tell() == os.path.getsize(upstream)


def test_utf8_bom_and_blank_lines(tmp_path):
    path = tmp_path / "e.csv"
    path.write_bytes("﻿req-1\n\nreq-2\n".encode("utf-8"))
    up = write(tmp_path / "u.csv", [["req-1", "实例-甲", "成功"]])
    e = make_engine(tmp_path)
    with open(path, "rb") as fh:
        e.load_entries(fh)
    with open(up, "rb") as fh:
        e.load_upstream(fh)
    rows = collect(e)
    assert rows[1:] == [["req-1", "1", "实例-甲", "成功"], ["req-2", "", "", ""]]


def test_payloads_with_quotes_newlines_and_unicode_survive(tmp_path):
    entries = write(tmp_path / "e.csv", [["r1"], ["r2"]])
    upstream = write(tmp_path / "u.csv", [
        ["r1", 'gw,"x"', "状态, 200"],
        ["r1", "gw\nline2", "ok"],
        ["r2", "😀", "202"],
    ])
    e = make_engine(tmp_path, memory=1)
    with open(entries, "rb") as fh:
        e.load_entries(fh)
    with open(upstream, "rb") as fh:
        e.load_upstream(fh)
    rows = collect(e)
    assert rows[1:] == [
        ["r1", "1", 'gw,"x"', "状态, 200"],
        ["r1", "2", "gw\nline2", "ok"],
        ["r2", "1", "😀", "202"],
    ]
