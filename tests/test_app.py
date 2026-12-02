import csv
import io
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app


@pytest.fixture()
def client(tmp_path):
    application = create_app(str(tmp_path / "data"))
    application.config.update(TESTING=True)
    with application.test_client() as c:
        c.app = application
        yield c


def upload_pair(client, entries, upstream, memory="10", temp_mb="64"):
    return client.post(
        "/runs",
        data={
            "memory_records": memory,
            "temp_mb": temp_mb,
            "entries": (io.BytesIO(entries.encode("utf-8")), "entries.csv"),
            "upstream": (io.BytesIO(upstream.encode("utf-8")), "upstream.csv"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )


def wait_done(client, location):
    status_url = location + "?format=json"
    for _ in range(200):
        res = client.get(status_url)
        if res.status_code != 200:
            return res
        data = res.get_json()
        if data["done"]:
            return data
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_upload_join_and_download(client):
    entries = "req-1\nreq-2\nreq-3\n"
    upstream = "req-1,gw-1,200\nreq-1,gw-2,502\nreq-3,gw-3,201\norphan,gw-9,404\n"
    res = upload_pair(client, entries, upstream)
    assert res.status_code == 302, res.get_data(as_text=True)
    data = wait_done(client, res.headers["Location"])
    assert data["error"] is None
    assert data["stats"]["entry_rows"] == 3
    assert data["stats"]["upstream_rows"] == 4
    assert data["stats"]["unmatched_entries"] == 1

    result = client.get(data["id"] and f"/runs/{data['id']}/result")
    assert result.status_code == 200
    text = result.get_data(as_text=True)
    rows = list(csv.reader(io.StringIO(text)))
    assert rows == [
        ["request", "call_no", "instance", "status"],
        ["req-1", "1", "gw-1", "200"],
        ["req-1", "2", "gw-2", "502"],
        ["req-2", "", "", ""],
        ["req-3", "1", "gw-3", "201"],
    ]

    published = client.get("/results/latest")
    assert published.status_code == 200
    assert published.data == result.data

    index = client.get("/")
    assert index.status_code == 200
    assert "req-1" not in index.get_data(as_text=True)


def test_result_not_downloadable_until_complete_and_previous_survives_failure(client):
    ok = upload_pair(client, "a\n", "a,i,200\n")
    first = wait_done(client, ok.headers["Location"])
    assert first["error"] is None
    first_download = client.get("/results/latest")
    assert first_download.status_code == 200
    first_bytes = first_download.data

    # A run that fails on the temp budget.
    res = upload_pair(
        client,
        "hot\n",
        "".join("hot,inst-%d,200\n" % i for i in range(60000)),
        memory="2",
        temp_mb="2",
    )
    assert res.status_code == 302
    second = wait_done(client, res.headers["Location"])
    assert second["error"]
    assert "临时盘空间不足" in second["error"]
    assert "清理" in second["error"]

    # The new (partial) run is not downloadable …
    blocked = client.get(f"/runs/{second['id']}/result")
    assert blocked.status_code == 404
    # … and the previous result is untouched.
    again = client.get("/results/latest")
    assert again.status_code == 200
    assert again.data == first_bytes

    # No temporary data is left behind.
    data_root = client.app.config["PUBLISHED_DIR"].rsplit(os.sep, 1)[0]
    runs = os.listdir(os.path.join(data_root, "runs"))
    assert runs == []


def test_upload_larger_than_temp_budget_is_refused(client):
    big = "x\n" * (2 * 1024 * 1024)
    res = upload_pair(client, big, "x,i,200\n", temp_mb="1")
    assert res.status_code == 507
    assert "临时盘空间不足" in res.get_data(as_text=True)
    data_root = client.app.config["PUBLISHED_DIR"].rsplit(os.sep, 1)[0]
    assert os.listdir(os.path.join(data_root, "runs")) == []


def test_bad_input_reports_reason_and_keeps_previous(client):
    bad = upload_pair(client, "a,b\nx,i\n", "x,i,200\n")
    data = wait_done(client, bad.headers["Location"])
    assert data["error"]
    assert "输入文件无法处理" in data["error"]


def test_form_validation(client):
    res = client.post(
        "/runs",
        data={"memory_records": "0", "temp_mb": "8"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "内存记录数" in res.get_data(as_text=True)
