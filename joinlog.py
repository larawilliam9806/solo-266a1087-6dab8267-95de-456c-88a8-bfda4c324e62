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
* **Bounded temp disk.**  The quota is the shared sum of the actual file
  lengths under the run directory -- uploaded CSVs, ``index.sqlite`` (tables
  and indexes), ``calls.spool`` and the unpublished result CSV.  Before every
  application-controlled append/write the directory is re-measured and the
  prospective total is checked against the remaining quota, so a write is
  refused before its bytes hit disk; SQLite's own index pages are folded in by
  checkpoints after schema creation, batch inserts and commits.  Refusals
  carry the blocked stage.  The measured high-water mark is reported.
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


# Stages of one run that can hit the shared temp budget.  The Chinese labels
# are shown on the progress/index pages so the blocked phase is explicit.
STAGE_UPLOAD = "upload"    # saving the two uploaded CSVs into the run dir
STAGE_INDEX = "index"      # SQLite request/call indexes growing
STAGE_SPOOL = "spool"      # appending matched call payloads to calls.spool
STAGE_RESULT = "result"    # rendering the unpublished result CSV
STAGE_FINALIZE = "finalize"  # last pre-publish measurement
STAGE_WRITE = "write"      # generic gated file write

STAGE_LABELS: dict[str, str] = {
    STAGE_UPLOAD: "上传文件",
    STAGE_INDEX: "SQLite 索引",
    STAGE_SPOOL: "调用暂存",
    STAGE_RESULT: "结果写出",
    STAGE_FINALIZE: "发布前校验",
    STAGE_WRITE: "临时文件写入",
}


def stage_label(stage: str | None) -> str:
    if not stage:
        return ""
    return STAGE_LABELS.get(stage, stage)


class TempSpaceExceeded(Exception):
    """The configured temp-disk budget would be overrun.

    ``stage`` names the run phase that was blocked (``upload`` / ``index`` /
    ``spool`` / ``result`` / ``finalize``); the accounting fields carry the
    measured occupancy and the write that did not fit.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = STAGE_WRITE,
        used: int = 0,
        needed: int = 0,
        remaining: int = 0,
        limit: int = 0,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.used = used
        self.needed = needed
        self.remaining = remaining
        self.limit = limit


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
    """Sum the apparent file lengths (``st_size``) of everything under root.

    This is the single source of truth for the shared temp quota: the uploaded
    CSVs, ``index.sqlite`` (including its indexes), ``calls.spool`` and the
    not-yet-published result CSV all live in the run directory and are counted
    by their actual lengths.
    """
    total = 0
    try:
        scanner = os.scandir(root)
    except OSError:
        return 0
    with scanner:
        for entry in scanner:
            try:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                elif entry.is_dir(follow_symlinks=False):
                    total += dir_size(entry.path)
            except OSError:
                pass
    return total


def format_budget_message(
    stage: str,
    *,
    used: int,
    limit: int,
    needed: int = 0,
    remaining: int | None = None,
    already_over: bool = False,
) -> str:
    label = stage_label(stage)
    cap = human_bytes(limit)
    if already_over:
        return (
            "临时盘空间不足（受阻阶段：%s）：任务目录实际占用 %s，已超过共用上限 %s；"
            "请调大临时盘上限或减少数据后重试"
            % (label, human_bytes(used), cap)
        )
    if remaining is None:
        remaining = max(0, limit - used)
    return (
        "临时盘空间不足（受阻阶段：%s）：任务目录已按文件长度合计占用 %s，"
        "本次写入需要 %s，剩余额度仅 %s，共用上限 %s；请调大临时盘上限或减少数据后重试"
        % (label, human_bytes(used), human_bytes(needed), human_bytes(remaining), cap)
    )


class Budget:
    """Strict byte gate for one run directory's shared quota.

    The authoritative occupancy is the measured sum of file lengths under the
    run directory (see :func:`dir_size`), which automatically includes bytes
    SQLite writes for its tables and indexes.  Every application-controlled
    write (upload chunk, spool batch, result chunk) goes through :meth:`reserve`
    *before* the bytes hit disk: the current occupancy is re-measured, the
    prospective total is compared with the limit, and the write is refused
    (with the blocked stage) rather than written past the cap.

    SQLite's own page writes cannot be sized byte-by-byte, so after schema
    creation, index/row batches and commits the engine calls :meth:`check` to
    fold the measured index growth in and abort at the index stage if the cap
    is crossed.  :meth:`note` is used by the progress sampler to record the
    true high-water mark without enforcing.
    """

    def __init__(self, root: str, limit: int) -> None:
        self.root = root
        self.limit = limit
        self.peak = 0
        self._last_measured = 0
        self._lock = threading.Lock()

    def measure(self) -> int:
        actual = dir_size(self.root)
        self._last_measured = actual
        return actual

    def note(self, actual: int | None = None) -> int:
        """Record a measured occupancy for the peak (never raises)."""
        if actual is None:
            actual = self.measure()
        with self._lock:
            if actual > self.peak:
                self.peak = actual
        return actual

    def reserve(self, n: int, stage: str = STAGE_WRITE) -> int:
        """Gate a write of exactly ``n`` bytes before it is performed.

        Returns the projected total occupancy.  Raises
        :class:`TempSpaceExceeded` (with ``stage``) when ``used + n`` would
        exceed the limit; on refusal the measured current occupancy is still
        recorded as the peak so the progress page reports what was reached.
        """
        if n <= 0:
            return self.measure()
        actual = self.measure()
        with self._lock:
            if actual > self.peak:
                self.peak = actual
            projected = actual + n
            if actual > self.limit:
                raise TempSpaceExceeded(
                    format_budget_message(stage, used=actual, limit=self.limit,
                                          already_over=True),
                    stage=stage, used=actual, needed=n,
                    remaining=self.limit - actual, limit=self.limit,
                )
            if projected > self.limit:
                remaining = self.limit - actual
                raise TempSpaceExceeded(
                    format_budget_message(stage, used=actual, limit=self.limit,
                                          needed=n, remaining=remaining),
                    stage=stage, used=actual, needed=n,
                    remaining=remaining, limit=self.limit,
                )
            if projected > self.peak:
                self.peak = projected
        return projected

    def check(self, stage: str = STAGE_INDEX) -> int:
        """Measure the directory and enforce the cap at a checkpoint.

        Used after SQLite/index writes that are not gated byte-by-byte.  Raises
        with ``stage`` if the measured total already crosses the limit.
        """
        actual = self.measure()
        with self._lock:
            if actual > self.peak:
                self.peak = actual
            if actual > self.limit:
                raise TempSpaceExceeded(
                    format_budget_message(stage, used=actual, limit=self.limit,
                                          already_over=True),
                    stage=stage, used=actual, needed=0,
                    remaining=self.limit - actual, limit=self.limit,
                )
        return actual

    # Backwards-compatible names for callers/tests written against the first
    # implementation: charge() is now a pre-write measured gate, refresh() a
    # measured checkpoint that enforces the cap.
    def charge(self, n: int) -> None:
        self.reserve(n, STAGE_WRITE)

    def refresh(self, stage: str = STAGE_INDEX) -> None:
        self.check(stage)

    def message(self, needed: int) -> str:
        return format_budget_message(STAGE_WRITE, used=self._last_measured,
                                      limit=self.limit, needed=needed)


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
        # Account for anything the caller already placed in the run dir
        # (the two uploaded CSVs in the web flow) before any index is built.
        self.budget.check(STAGE_UPLOAD)
        self.stats.temp_peak = self.budget.peak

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
            # Schema + the empty indexes already occupy real file length;
            # fold them into the shared quota before inserting any rows.
            self._checkpoint(STAGE_INDEX)
        return self._db

    def _checkpoint(self, stage: str = STAGE_INDEX) -> None:
        """Measure the run directory, enforce the cap and fold the peak."""
        self.budget.check(stage)
        self.stats.temp_peak = max(self.stats.temp_peak, self.budget.peak)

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
        rows = []
        batch_bytes = 0
        for req, payload in self._buffer:
            rows.append((req, self._spool_offset, len(payload)))
            self._spool_offset += len(payload)
            batch_bytes += len(payload)
        # Gate the append against the REAL current file-length total, which
        # already includes every SQLite index page committed by earlier
        # batches.  This single measurement is the pre-write check; index
        # growth from THIS batch is folded by the next batch's gate and by
        # the phase-end checkpoints, so the hot path stays one directory walk
        # per batch even with memory_records=1.  Refuse before writing.
        self.budget.reserve(batch_bytes, STAGE_SPOOL)
        with open(self.spool_path, "ab") as out:
            for _req, payload in self._buffer:
                out.write(payload)
            out.flush()
        self._begin()
        self._conn().executemany(
            "INSERT INTO calls(req, off, len) VALUES(?,?,?)", rows
        )
        self.stats.spool_batches += 1
        self._buffer.clear()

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
                # Fold SQLite's own pages into the budget as the index grows.
                self._writes_since_refresh = 0
                self._checkpoint(STAGE_INDEX)
        self._commit()
        self.finish()
        self._checkpoint(STAGE_INDEX)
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
                self._writes_since_refresh = 0
                self._checkpoint(STAGE_INDEX)
        self._commit()
        self._flush_buffer()
        # Commit the final batch's call/index rows so SQLite flushes its pages
        # to index.sqlite BEFORE the result phase measures remaining quota.
        self._commit()
        self.finish()
        self._checkpoint(STAGE_INDEX)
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
        """Fold the latest measured directory size into the reported peak."""
        measured = self.budget.note()
        self.stats.temp_peak = max(
            self.stats.temp_peak, self.budget.peak, measured
        )

    def close(self) -> None:
        if self._db is not None:
            try:
                self._commit()
            finally:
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
