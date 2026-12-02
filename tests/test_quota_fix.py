"""Regression tests for the shared temp-disk quota fix.

The quota is the sum of file lengths in the run directory (uploads + SQLite
index + call spool + unpublished result) under one limit.  These tests cover:

* the Budget gate measures the real directory and refuses *before* writing,
  carrying the blocked stage;
* SQLite index growth is folded in at checkpoints and reported as the index
  stage when it crosses the cap;
* a 1 MiB run with small CSVs either completes with an honest peak within the
  cap (and a complete downloadable result) or fails naming the stage, cleans
  its run directory and leaves the previous published result byte-identical.
"""

import csv
import io
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joinlog
from app import create_app
from joinlog import (
    Config,
    Budget,
    JoinEngine,
    STAGE_INDEX,
    STAGE_SPOOL,
    STAGE_RESULT,
    TempSpaceExceeded,
    dir_size,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")
ONE_MIB = 1024 * 1024
KNOWN_STAGES = {"upload", "index", "spool", "result"}


# ---------------------------------------------------------------------------
# Budget unit behaviour: measured total, pre-write refusal, stage attribution
# ---------------------------------------------------------------------------

def test_budget_reserve_uses_measured_length_and_refuses_before_write(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "entries.csv").write_bytes(b"x" * 100)
    spool = root / "calls.spool"

    budget = Budget(str(root), limit=150)
    assert budget.measure() == 100
    # 40 more bytes fit exactly (100 + 40 == 150).
    assert budget.reserve(40, STAGE_SPOOL) == 140
    with open(spool, "ab") as out:
        out.write(b"y" * 40)
    assert dir_size(str(root)) == 140
    budget.note()
    assert budget.peak >= 140

    # The next 20 bytes would reach 160 > 150: refuse with full accounting.
    with pytest.raises(TempSpaceExceeded) as info:
        budget.reserve(20, STAGE_SPOOL)
    exc = info.value
    assert exc.stage == STAGE_SPOOL
    assert exc.used == 140
    assert exc.needed == 20
    assert exc.remaining == 10
    assert exc.limit == 150
    assert "调用暂存" in str(exc)
    # The refused batch must not have touched the spool file.
    assert spool.stat().st_size == 40
    # The peak still records the real occupancy reached.
    assert budget.peak == 140


def test_budget_check_flags_sqlite_index_growth_as_index_stage(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "index.sqlite").write_bytes(b"z" * 200)
    budget = Budget(str(root), limit=128)
    with pytest.raises(TempSpaceExceeded) as info:
        budget.check(STAGE_INDEX)
    assert info.value.stage == STAGE_INDEX
    assert "SQLite 索引" in str(info.value)
    assert budget.peak == 200


def test_budget_allows_every_gated_write_within_cap(tmp_path):
    """Property check: every accepted gated write leaves the dir at <= cap,
    and the first write that would cross the cap is refused before touching
    the file."""
    root = tmp_path / "run"
    root.mkdir()
    budget = Budget(str(root), limit=4096)
    target = root / "work.bin"
    written = 0
    refused = False
    with open(target, "wb") as out:
        for _ in range(10000):
            n = 37
            try:
                budget.reserve(n, STAGE_RESULT)
            except TempSpaceExceeded:
                refused = True
                break
            out.write(b"a" * n)
            out.flush()
            written += n
            assert dir_size(str(root)) <= 4096
    assert refused
    assert written == target.stat().st_size
    assert written <= 4096


# ---------------------------------------------------------------------------
# Engine: result writing goes through the remaining-quota gate and peak is real
# ---------------------------------------------------------------------------

def test_result_write_gate_and_peak_include_the_published_candidate(tmp_path):
    entries = tmp_path / "entries.csv"
    upstream = tmp_path / "upstream.csv"
    with open(entries, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([["a"], ["b"]])
    with open(upstream, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([
            ["a", "gw-1", "200"], ["a", "gw-2", "502"], ["b", "gw-3", "204"],
        ])
    work = tmp_path / "work"
    engine = JoinEngine(str(work), Config(memory_records=2, temp_bytes=64 * 1024 * 1024))
    with open(entries, "rb") as fh:
        engine.load_entries(fh)
    with open(upstream, "rb") as fh:
        engine.load_upstream(fh)

    result_path = work / "result-test.csv"
    result_bytes = 0
    with open(result_path, "wb") as out:
        for chunk in joinlog.iter_csv(engine):
            engine.budget.reserve(len(chunk), STAGE_RESULT)
            result_bytes += len(chunk)
            out.write(chunk)
            out.flush()
    engine.finish()
    engine.close()

    assert result_path.stat().st_size == result_bytes
    # The reported peak is the measured directory high-water mark, which must
    # cover the SQLite index, spool AND the complete result candidate.
    assert engine.budget.peak >= dir_size(str(work))
    assert engine.budget.peak >= result_bytes
    # Full join content is intact (iter_csv emits CRLF; read bytes so Python's
    # text newline translation does not hide them).
    text = result_path.read_bytes().decode("utf-8")
    assert "a,1,gw-1,200\r\na,2,gw-2,502\r\nb,1,gw-3,204\r\n" in text


# ---------------------------------------------------------------------------
# Flask app end-to-end
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path):
    application = create_app(str(tmp_path / "data"))
    application.config.update(TESTING=True)
    with application.test_client() as test_client:
        test_client.app = application
        yield test_client


def _upload(client, entries: bytes, upstream: bytes, memory: str = "100000",
            temp_mb: str = "1"):
    return client.post(
        "/runs",
        data={
            "memory_records": memory,
            "temp_mb": temp_mb,
            "entries": (io.BytesIO(entries), "entries.csv"),
            "upstream": (io.BytesIO(upstream), "upstream.csv"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )


def _wait_done(client, location: str, tries: int = 500):
    for _ in range(tries):
        res = client.get(location + "?format=json")
        if res.status_code != 200:
            raise AssertionError("status %s: %s" % (res.status_code,
                                                    res.get_data(as_text=True)[:400]))
        data = res.get_json()
        if data["done"]:
            return data
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def _wait_runs_empty(client):
    runs_dir = client.app.config["RUNS_DIR"]
    for _ in range(200):
        if not os.path.exists(runs_dir) or os.listdir(runs_dir) == []:
            return
        time.sleep(0.02)
    assert os.listdir(runs_dir) == []


def _shape(n_entries: int, n_calls: int) -> tuple[bytes, bytes]:
    """Small-CSV / index-heavy shape: the source pair stays far under 1 MiB."""
    rids = ["r%05d" % i for i in range(n_entries)]
    entries = "request_id\n" + "".join(r + "\n" for r in rids)
    upstream = "request_id,instance,status\n"
    for i in range(n_calls):
        upstream += "%s,i%07d,200\n" % (rids[i % n_entries], i % 10_000_000)
    return entries.encode("utf-8"), upstream.encode("utf-8")


def test_examples_fit_one_mib_and_publish_complete_result(client):
    with open(os.path.join(EXAMPLES_DIR, "entries.csv"), "rb") as fh:
        entries = fh.read()
    with open(os.path.join(EXAMPLES_DIR, "upstream.csv"), "rb") as fh:
        upstream = fh.read()
    assert len(entries) + len(upstream) < ONE_MIB

    res = _upload(client, entries, upstream, memory="100000", temp_mb="1")
    assert res.status_code == 302, res.get_data(as_text=True)[:400]
    data = _wait_done(client, res.headers["Location"])
    assert data["error"] is None, data["error"]
    assert data["blocked_stage"] is None
    # A successful 1 MiB run can never report a peak above the cap.
    assert data["temp_peak"] <= ONE_MIB
    assert data["temp_used_human"] and data["temp_peak_human"]

    latest = client.get("/results/latest")
    assert latest.status_code == 200
    rows = list(csv.reader(io.StringIO(latest.get_data(as_text=True))))
    assert rows[0] == ["request", "call_no", "instance", "status"]
    assert len(rows) == 437  # header + 436 joined rows from examples/
    run_result = client.get(f"/runs/{data['id']}/result")
    assert run_result.status_code == 200
    assert run_result.data == latest.data
    _wait_runs_empty(client)


def test_index_growth_over_one_mib_blocks_named_stage_and_keeps_previous(client):
    # First publish a known-good result (the "previous result" that must survive).
    ok = _upload(client, b"a\nb\n", b"a,gw-1,200\na,gw-2,502\nb,gw-3,201\n",
                 memory="10", temp_mb="64")
    assert ok.status_code == 302
    first = _wait_done(client, ok.headers["Location"])
    assert first["error"] is None, first["error"]
    previous = client.get("/results/latest").data
    assert b"gw-1" in previous

    # The two source CSVs are only ~255 KiB, but the call index/spool growth
    # pushes the shared run-dir total past the 1 MiB operator cap.
    entries, upstream = _shape(3000, 12000)
    assert len(entries) + len(upstream) < ONE_MIB
    res = _upload(client, entries, upstream, memory="100000", temp_mb="1")
    assert res.status_code == 302, res.get_data(as_text=True)[:400]
    data = _wait_done(client, res.headers["Location"])

    assert data["done"] is True
    assert data["error"] and "临时盘空间不足" in data["error"]
    assert "受阻阶段" in data["error"]
    assert data["blocked_stage"] in KNOWN_STAGES
    assert data["blocked_stage_label"]
    # The peak shown is the real measured occupancy (may exceed the cap).
    assert data["temp_peak"] > 0

    # The blocked run has no downloadable result of its own ...
    assert client.get(f"/runs/{data['id']}/result").status_code == 404
    # ... the previous published result is untouched and still downloads ...
    again = client.get("/results/latest")
    assert again.status_code == 200
    assert again.data == previous
    # ... the index page still offers the previous download ...
    index_html = client.get("/").get_data(as_text=True)
    assert "/results/latest" in index_html
    # ... and this run's staging directory was removed.
    _wait_runs_empty(client)
    runs_dir = client.app.config["RUNS_DIR"]
    assert os.listdir(runs_dir) == []


def test_large_index_heavy_run_is_blocked_at_spool_pre_write(client):
    # A known-good previous result that must remain downloadable.
    ok = _upload(client, b"a\n", b"a,i,200\n", memory="10", temp_mb="64")
    assert ok.status_code == 302
    previous = _wait_done(client, ok.headers["Location"])
    assert previous["error"] is None, previous["error"]
    previous_bytes = client.get("/results/latest").data

    # Compact source pair (< 1 MiB) but tens of thousands of calls whose spool
    # batch + SQLite index cannot fit the 1 MiB shared quota: the gate must
    # refuse the spool append before writing it.
    entries, upstream = _shape(200, 40000)
    assert len(entries) + len(upstream) < ONE_MIB
    res = _upload(client, entries, upstream, memory="100000", temp_mb="1")
    assert res.status_code == 302
    data = _wait_done(client, res.headers["Location"])
    assert data["error"] and "受阻阶段" in data["error"]
    assert data["blocked_stage"] in KNOWN_STAGES
    assert client.get(f"/runs/{data['id']}/result").status_code == 404
    latest = client.get("/results/latest")
    assert latest.status_code == 200
    assert latest.data == previous_bytes
    _wait_runs_empty(client)


def test_upload_over_one_mib_is_refused_with_stage_and_no_run_dir(client):
    big = "x\n" * (2 * 1024 * 1024)  # 2 MiB entry file against a 1 MiB cap
    res = _upload(client, big.encode("utf-8"), b"x,i,200\n",
                  memory="10", temp_mb="1")
    assert res.status_code == 507
    body = res.get_data(as_text=True)
    assert "临时盘空间不足" in body
    assert "上传文件" in body  # blocked stage is called out on the page
    _wait_runs_empty(client)
    assert os.listdir(client.app.config["RUNS_DIR"]) == []
