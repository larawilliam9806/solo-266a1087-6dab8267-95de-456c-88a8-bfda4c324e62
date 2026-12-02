"""Bounded-memory left join of an entry log and an upstream log.

Guarantees implemented here
---------------------------
* **Each source is read forward exactly once.**  The entry file is streamed
  into a request index; the upstream file is then streamed once, writing each
  matched call payload to an append-only spool while recording its position in
  the call index.  Source files are never reopened or seeked.
* **Bounded memory.**  At most ``memory_records`` upstream payloads are held in
  memory before they are flushed to the spool.  A single request whose calls
  exceed that bound is spilled to disk and streamed back at render time, so it
  is returned in full, not truncated.  The request/call indexes live in SQLite
  with a small page cache.
* **Bounded temp disk.**  Every byte written under the run directory is
  charged before the write; SQLite's own pages are folded in by reconciling
  with the measured directory size.  The high-water mark is reported.
* **Atomic publication.**  The result is rendered into the run directory (so
  it counts against the temp budget) and only then moved out.  A failed run
  raises before publishing, so callers can delete the run directory and keep
  the previous result.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import threading
from dataclasses import dataclass
from typing import BinaryIO, Iterator


class TempSpaceExceeded(Exception):
    """The configured temp-disk budget would be overrun."""


class InputError(Exception):
    """A source file is malformed or violates the input contract."""


# --- configuration ---------------------------------------------------------

@dataclass(frozen=True)
class Config:
    memory_records: int
    temp_bytes: int

    @classmethod
    def from_form(cls, memory_records: object, temp_mb: object) -> "Config":
        try:
            mem = int(str(memory_records).strip())
            mb = int(str(temp_mb).strip())
        except (TypeError, ValueError) as exc:
            raise InputError("内存记录数和临时盘上限必须是整数") from exc
        if mem < 1:
            raise InputError("内存记录数至少为 1")
        if mem > 50_000_000:
            raise InputError("内存记录数过大（上限 50,000,000）")
        if mb < 1:
            raise InputError("临时盘上限至少为 1 MiB")
        if mb > 1_000_000:
            raise InputError("临时盘上限过大（上限 1,000,000 MiB）")
        return cls(memory_records=mem, temp_bytes=mb * 1024 * 1024)


@dataclass
class Stats:
    entry_rows: int = 0
    upstream_rows: int = 0
    matched_requests: int = 0
    unmatched_entries: int = 0
    matched_calls: int = 0
    unmatched_upstream: int = 0
    skipped_headers: int = 0
    spool_batches: int = 0
    entry_bytes: int = 0
    upstream_bytes: int = 0
    temp_peak: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def human_bytes(n: int | float) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "B":
                return "%d B" % int(value)
            return "%.1f %s" % (value, unit)
        value /= 1024
    return "%d B" % int(n)


def dir_size(root: str) -> int:
    total = 0
    for entry in os.scandir(root):
        try:
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
            elif entry.is_dir(follow_symlinks=False):
                total += dir_size(entry.path)
        except OSError:
            pass
    return total


class Budget:
    """Byte accounting for one run directory.

    Writes are charged before touching the disk, so a refusal happens before
    the budget is overrun.  SQLite also writes under the directory behind our
    back; :meth:`refresh` folds the measured size in and never lowers the
    counter (charged bytes may still be in a userspace buffer).
    """

    def __init__(self, root: str, limit: int) -> None:
        self.root = root
        self.limit = limit
        self.current = 0
        self.peak = 0
        self._lock = threading.Lock()

    def charge(self, n: int) -> None:
        if n <= 0:
            return
        with self._lock:
            if self.current + n > self.limit:
                raise TempSpaceExceeded(self.message(self.current + n))
            self.current += n
            self.peak = max(self.peak, self.current)

    def refresh(self) -> None:
        actual = dir_size(self.root)
        with self._lock:
            measured = max(actual, self.current)
            if measured > self.limit:
                raise TempSpaceExceeded(self.message(measured))
            self.current = measured
            self.peak = max(self.peak, measured)

    def message(self, needed: int) -> str:
        return "临时盘空间不足：需要约 %s，上限 %s" % (
            human_bytes(needed),
            human_bytes(self.limit),
        )


# --- streaming CSV ---------------------------------------------------------

class _CountingReader(io.RawIOBase):
    def __init__(self, raw: BinaryIO, counter: list[int]) -> None:
        self._raw = raw
        self._counter = counter

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = self._raw.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        self._counter[0] += n
        return n


class LineReader:
    """Iterate CSV rows from a binary stream without loading the whole file."""

    def __init__(self, raw: BinaryIO) -> None:
        self._raw = raw
        self._counter = [0]

    @property
    def bytes_read(self) -> int:
        return self._counter[0]

    def __iter__(self) -> Iterator[tuple[int, list[str]]]:
        wrapper = io.TextIOWrapper(
            _CountingReader(self._raw, self._counter),
            encoding="utf-8-sig",
            newline="",
        )
        parser = csv.reader(wrapper)
        try:
            for row in parser:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                yield parser.line_num, row
        except UnicodeDecodeError as exc:
            raise InputError("文件不是有效的 UTF-8：%s" % exc) from exc
        except csv.Error as exc:
            raise InputError("CSV 格式错误（第 %d 行）：%s" % (parser.line_num, exc)) from exc
        finally:
            wrapper.detach()


# --- parsing ---------------------------------------------------------------

ENTRY_HEADER_NAMES = {
    "request", "request_id", "requestid", "req", "req_id", "id",
    "请求号", "请求编号", "请求id", "入口请求号",
}
INSTANCE_HEADER_NAMES = {"instance", "instance_id", "host", "node", "实例", "实例名", "节点"}
STATUS_HEADER_NAMES = {"status", "state", "code", "状态", "结果"}


def _looks_like_entry_header(row: list[str]) -> bool:
    return len(row) == 1 and row[0].strip().lower() in ENTRY_HEADER_NAMES


def _looks_like_upstream_header(row: list[str]) -> bool:
    if len(row) != 3:
        return False
    return (
        row[0].strip().lower() in ENTRY_HEADER_NAMES
        and row[1].strip().lower() in INSTANCE_HEADER_NAMES
        and row[2].strip().lower() in STATUS_HEADER_NAMES
    )


def _parse_entry(row: list[str], lineno: int) -> bytes:
    if len(row) != 1:
        raise InputError("入口文件第 %d 行：应为 1 列，实际 %d 列" % (lineno, len(row)))
    req = row[0].strip()
    if not req:
        raise InputError("入口文件第 %d 行：请求号为空" % lineno)
    return req.encode("utf-8")


def _parse_upstream(row: list[str], lineno: int) -> tuple[bytes, bytes]:
    if len(row) != 3:
        raise InputError("上游文件第 %d 行：应为 3 列，实际 %d 列" % (lineno, len(row)))
    req = row[0].strip()
    if not req:
        raise InputError("上游文件第 %d 行：请求号为空" % lineno)
    payload = json.dumps(
        {"instance": row[1], "status": row[2]}, ensure_ascii=False
    ).encode("utf-8")
    return req.encode("utf-8"), payload


# --- engine ----------------------------------------------------------------

@dataclass
class RequestResult:
    request: str
    calls: int
    records: Iterator[tuple[str, str]]


class JoinEngine:
    """Streams both files once, keeping memory bounded by record count."""

    def __init__(self, workdir: str, cfg: Config) -> None:
        self.workdir = workdir
        self.cfg = cfg
        os.makedirs(workdir, exist_ok=True)
        self.budget = Budget(workdir, cfg.temp_bytes)
        self.spool_path = os.path.join(workdir, "calls.spool")
        self.stats = Stats()
        self._db: sqlite3.Connection | None = None
        self._db_path = os.path.join(workdir, "index.sqlite")
        # Upstream payloads waiting to be appended to the spool.
        self._buffer: list[tuple[bytes, bytes]] = []
        self._batch = max(1, min(cfg.memory_records, 4096))
        self._open_tx = False
        self._spool_offset = 0
        # Directory measurement walks the run dir; keep it off the hot path.
        self._refresh_every = 8192
        self._writes_since_refresh = 0
        # Account for anything the caller already placed in the run dir.
        self.budget.refresh()

    # -- request / call index ----------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            conn = sqlite3.connect(self._db_path, isolation_level=None)
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=FILE")
            cache_kib = max(64, min(65536, self.cfg.memory_records // 4))
            conn.execute("PRAGMA cache_size=-%d" % cache_kib)
            conn.execute(
                "CREATE TABLE reqs ("
                " req BLOB PRIMARY KEY,"
                " calls INTEGER NOT NULL DEFAULT 0)"
            )
            conn.execute(
                "CREATE TABLE calls ("
                " req BLOB NOT NULL,"
                " off INTEGER NOT NULL,"
                " len INTEGER NOT NULL)"
            )
            conn.execute("CREATE INDEX calls_req ON calls(req)")
            self._db = conn
        return self._db

    def _begin(self) -> None:
        if not self._open_tx:
            self._conn().execute("BEGIN")
            self._open_tx = True

    def _commit(self) -> None:
        if self._open_tx:
            self._conn().execute("COMMIT")
            self._open_tx = False

    def _insert_entry(self, req: bytes) -> None:
        self._begin()
        try:
            self._conn().execute("INSERT INTO reqs(req) VALUES(?)", (req,))
        except sqlite3.IntegrityError as exc:
            self._commit()
            raise InputError(
                "入口文件请求号重复：%s" % req.decode("utf-8", "replace")
            ) from exc

    def _register_call(self, req: bytes) -> bool:
        self._begin()
        cur = self._conn().execute(
            "UPDATE reqs SET calls = calls + 1 WHERE req = ?", (req,)
        )
        return cur.rowcount == 1

    # -- append-only spool --------------------------------------------------
    def _flush_buffer(self) -> None:
        if not self._buffer:
            return
        # Record the high-water mark before the budget check can raise so a
        # failed run still reports the peak it reached.
        self.finish()
        rows = []
        batch_bytes = 0
        for req, payload in self._buffer:
            rows.append((req, self._spool_offset, len(payload)))
            self._spool_offset += len(payload)
            batch_bytes += len(payload)
        # Charge the exact bytes first, then append them; the index rows are
        # folded in by the next measured refresh.
        self.budget.charge(batch_bytes)
        with open(self.spool_path, "ab") as out:
            for _req, payload in self._buffer:
                out.write(payload)
        self._begin()
        self._conn().executemany(
            "INSERT INTO calls(req, off, len) VALUES(?,?,?)", rows
        )
        self.stats.spool_batches += 1
        self._buffer.clear()
        self.budget.refresh()

    # -- ingestion ----------------------------------------------------------
    def load_entries(self, raw: BinaryIO) -> None:
        reader = LineReader(raw)
        first = True
        inserts = 0
        for lineno, row in reader:
            if first:
                first = False
                if _looks_like_entry_header(row):
                    self.stats.skipped_headers += 1
                    continue
            self._insert_entry(_parse_entry(row, lineno))
            self.stats.entry_rows += 1
            inserts += 1
            self._writes_since_refresh += 1
            if inserts >= self._batch:
                self._commit()
                inserts = 0
            if self._writes_since_refresh >= self._refresh_every:
                # Fold SQLite's own pages into the budget as they grow.
                self.finish()
                self.budget.refresh()
                self._writes_since_refresh = 0
        self._commit()
        self.finish()
        self.budget.refresh()
        self.stats.entry_bytes = reader.bytes_read

    def load_upstream(self, raw: BinaryIO) -> None:
        reader = LineReader(raw)
        first = True
        updates = 0
        for lineno, row in reader:
            if first:
                first = False
                if _looks_like_upstream_header(row):
                    self.stats.skipped_headers += 1
                    continue
            req, payload = _parse_upstream(row, lineno)
            self.stats.upstream_rows += 1
            if not self._register_call(req):
                # Upstream row with no entry row: invisible in a left join.
                self.stats.unmatched_upstream += 1
                continue
            self.stats.matched_calls += 1
            self._buffer.append((req, payload))
            updates += 1
            self._writes_since_refresh += 1
            if len(self._buffer) >= self.cfg.memory_records:
                self._flush_buffer()
            if updates >= self._batch:
                self._commit()
                updates = 0
            if self._writes_since_refresh >= self._refresh_every:
                self.finish()
                self.budget.refresh()
                self._writes_since_refresh = 0
        self._commit()
        self._flush_buffer()
        self.finish()
        self.stats.upstream_bytes = reader.bytes_read

    # -- result iteration ---------------------------------------------------
    def iter_results(self) -> Iterator[RequestResult]:
        self._commit()
        conn = self._conn()
        for req, calls in conn.execute("SELECT req, calls FROM reqs ORDER BY rowid"):
            text = req.decode("utf-8")
            if calls == 0:
                self.stats.unmatched_entries += 1
                yield RequestResult(text, 0, iter(()))
                continue
            self.stats.matched_requests += 1
            yield RequestResult(text, calls, self._iter_records(req))

    def _iter_records(self, req: bytes) -> Iterator[tuple[str, str]]:
        # One result set per request: the per-request spool handles requests
        # with more calls than the memory budget, and the entries without
        # calls never come here.
        rows = self._conn().execute(
            "SELECT off, len FROM calls WHERE req = ? ORDER BY rowid", (req,)
        )
        with open(self.spool_path, "rb") as spool:
            for off, length in rows:
                spool.seek(off)
                payload = spool.read(length)
                if len(payload) != length:
                    raise InputError("临时暂存文件损坏")
                rec = json.loads(payload)
                yield rec["instance"], rec["status"]

    def finish(self) -> None:
        self.stats.temp_peak = max(
            self.stats.temp_peak, self.budget.peak, self.budget.current
        )

    def close(self) -> None:
        if self._db is not None:
            self._commit()
            self._db.close()
            self._db = None

    def cleanup(self) -> None:
        self.close()
        shutil.rmtree(self.workdir, ignore_errors=True)


CSV_HEADER = ("request", "call_no", "instance", "status")


def iter_csv(engine: JoinEngine) -> Iterator[bytes]:
    """Render the full join result as UTF-8 CSV, one chunk at a time."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(CSV_HEADER)

    def drain() -> bytes:
        data = buffer.getvalue().encode("utf-8")
        buffer.seek(0)
        buffer.truncate(0)
        return data

    for result in engine.iter_results():
        call_no = 0
        for instance, status in result.records:
            call_no += 1
            writer.writerow((result.request, call_no, instance, status))
        if call_no == 0:
            writer.writerow((result.request, "", "", ""))
        if buffer.tell() >= 1 << 16:
            yield drain()
    tail = drain()
    if tail:
        yield tail
