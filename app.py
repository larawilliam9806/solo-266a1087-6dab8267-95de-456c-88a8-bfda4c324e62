"""Flask UI: upload both exports, run the bounded join, download the result."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from flask import (
    Flask,
    abort,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

import joinlog
from joinlog import (
    Config,
    Budget,
    InputError,
    JoinEngine,
    STAGE_RESULT,
    STAGE_UPLOAD,
    TempSpaceExceeded,
    human_bytes,
    stage_label,
)

DEFAULT_MEMORY_RECORDS = 100_000
DEFAULT_TEMP_MB = 256
# A single upload may not exceed the run's whole temp budget, but the HTTP
# layer needs a hard ceiling too (protects the process, not the budget).
HTTP_UPLOAD_CAP = 4 * 1024 * 1024 * 1024


@dataclass
class RunState:
    id: str
    workdir: str = ""
    phase: str = "queued"
    done: bool = False
    error: str | None = None
    blocked_stage: str | None = None
    stats: dict[str, int] = field(default_factory=dict)
    result_bytes: int = 0
    temp_peak: int = 0
    temp_limit: int = 0
    memory_records: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Live readers wired to the engine's Budget so the progress page shows the
    # measured occupancy/peak even while a long phase is running.
    peak_provider: Callable[[], int] | None = field(default=None, repr=False,
                                                    compare=False)
    used_provider: Callable[[], int] | None = field(default=None, repr=False,
                                                    compare=False)

    def snapshot(self) -> dict:
        with self.lock:
            snap = {
                "id": self.id,
                "phase": self.phase,
                "done": self.done,
                "error": self.error,
                "blocked_stage": self.blocked_stage,
                "stats": dict(self.stats),
                "result_bytes": self.result_bytes,
                "temp_peak": self.temp_peak,
                "temp_limit": self.temp_limit,
                "memory_records": self.memory_records,
                "started": self.started,
                "finished": self.finished,
                "elapsed": round((self.finished or time.time()) - self.started, 2),
            }
        # Providers walk the run directory; evaluate outside the state lock.
        peak = snap["temp_peak"]
        used = 0
        if self.peak_provider is not None:
            try:
                peak = max(peak, int(self.peak_provider() or 0))
            except Exception:
                pass
        if self.used_provider is not None:
            try:
                used = int(self.used_provider() or 0)
            except Exception:
                pass
        snap["temp_peak"] = peak
        snap["temp_used"] = used
        snap["temp_peak_human"] = human_bytes(peak)
        snap["temp_used_human"] = human_bytes(used)
        snap["temp_limit_human"] = human_bytes(snap["temp_limit"])
        snap["result_human"] = human_bytes(snap["result_bytes"])
        snap["blocked_stage_label"] = stage_label(snap["blocked_stage"]) \
            if snap["blocked_stage"] else ""
        return snap

    def set(self, **kwargs) -> None:
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)


class RunRegistry:
    """One active run at a time; a published result survives failed runs."""

    def __init__(self, published_dir: str) -> None:
        self.published_dir = published_dir
        self._lock = threading.Lock()
        self._active: RunState | None = None
        self._published: dict | None | bool = False  # False = not loaded yet

    def _load(self) -> None:
        if self._published is not False:
            return
        self._published = None
        meta_path = os.path.join(self.published_dir, "meta.json")
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            return
        filename = meta.get("filename")
        if not filename:
            return
        if not os.path.isfile(os.path.join(self.published_dir, filename)):
            return
        self._published = meta

    def published(self) -> dict | None:
        with self._lock:
            self._load()
            return dict(self._published) if self._published else None

    def published_path(self) -> tuple[dict, str] | None:
        with self._lock:
            self._load()
            if not self._published:
                return None
            meta = dict(self._published)
        return meta, os.path.join(self.published_dir, meta["filename"])

    def active(self) -> RunState | None:
        with self._lock:
            return self._active

    def start(self) -> RunState | None:
        with self._lock:
            if self._active is not None and not self._active.done:
                return None
            run = RunState(id=uuid.uuid4().hex)
            self._active = run
            return run

    def finish(self, run: RunState) -> None:
        with self._lock:
            if self._active is run:
                self._active = None

    def published_for(self, run_id: str) -> dict | None:
        with self._lock:
            self._load()
            meta = self._published
            if not meta or meta.get("run_id") != run_id:
                return None
            return dict(meta)

    def publish(self, meta: dict) -> None:
        with self._lock:
            self._load()
            previous = self._published
            self._published = meta
        if previous:
            _remove_quiet(os.path.join(self.published_dir, previous["filename"]))
        write_meta(self.published_dir, meta)


def create_app(data_root: str | None = None) -> Flask:
    data_root = data_root or os.environ.get("JOINLOG_DATA_DIR", "/data")
    runs_dir = os.path.join(data_root, "runs")
    published_dir = os.path.join(data_root, "results")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(published_dir, exist_ok=True)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = HTTP_UPLOAD_CAP
    app.config["MAX_FORM_MEMORY_SIZE"] = 1 << 20
    app.config["RUNS_DIR"] = runs_dir
    app.config["PUBLISHED_DIR"] = published_dir
    registry = RunRegistry(published_dir)
    app.extensions["registry"] = registry

    @app.template_filter("filesize")
    def filesize(value) -> str:
        return human_bytes(int(value or 0))

    def render_index(error: str | None = None, status: int = 200,
                     memory: object = None, temp_mb: object = None):
        body = render_template(
            "index.html",
            published=registry.published(),
            active=registry.active(),
            default_memory=DEFAULT_MEMORY_RECORDS if memory in (None, "") else memory,
            default_temp=DEFAULT_TEMP_MB if temp_mb in (None, "") else temp_mb,
            error=error,
        )
        return body, status

    @app.get("/")
    def index():
        return render_index()

    @app.post("/runs")
    def start_run():
        memory_form = request.form.get("memory_records", "")
        temp_form = request.form.get("temp_mb", "")
        entry = request.files.get("entries")
        upstream = request.files.get("upstream")
        try:
            cfg = Config.from_form(memory_form, temp_form)
        except InputError as exc:
            _discard_upload_tempfiles(entry, upstream)
            return render_index(str(exc), 400, memory_form, temp_form)

        if entry is None or upstream is None or not entry.filename or not upstream.filename:
            _discard_upload_tempfiles(entry, upstream)
            return render_index("请同时选择入口文件和上游文件", 400, memory_form, temp_form)

        run_dir = os.path.join(runs_dir, uuid.uuid4().hex)
        os.makedirs(run_dir, exist_ok=True)
        entry_path = os.path.join(run_dir, "entries.csv")
        upstream_path = os.path.join(run_dir, "upstream.csv")
        # One budget for the whole run directory; both uploads are gated
        # against the measured total before each chunk is written.
        upload_budget = Budget(run_dir, cfg.temp_bytes)
        try:
            save_upload(entry, entry_path, upload_budget, STAGE_UPLOAD)
            save_upload(upstream, upstream_path, upload_budget, STAGE_UPLOAD)
            # Werkzeug may have spooled oversized parts to its own temp dir,
            # outside the run directory; that copy is not ours to keep.
            _discard_upload_tempfiles(entry, upstream)
        except TempSpaceExceeded as exc:
            _discard_upload_tempfiles(entry, upstream)
            shutil.rmtree(run_dir, ignore_errors=True)
            return render_index("%s。本次暂存已清理，上一份结果仍可下载。" % exc, 507,
                                memory_form, temp_form)
        except OSError as exc:
            _discard_upload_tempfiles(entry, upstream)
            shutil.rmtree(run_dir, ignore_errors=True)
            return render_index("接收上传失败：%s" % exc, 500, memory_form, temp_form)

        run = registry.start()
        if run is None:
            shutil.rmtree(run_dir, ignore_errors=True)
            return render_index("已有查询正在执行，请等待它完成", 409, memory_form, temp_form)
        run.set(workdir=run_dir, temp_limit=cfg.temp_bytes,
                memory_records=cfg.memory_records, phase="排队")

        threading.Thread(
            target=run_join,
            args=(registry, run, cfg, entry_path, upstream_path),
            daemon=True,
        ).start()
        return redirect(url_for("run_status", run_id=run.id))

    @app.get("/runs/<run_id>/status")
    def run_status(run_id: str):
        run = registry.active()
        if run is None or run.id != run_id:
            return render_index("该查询不存在或已结束，请重新发起", 404)
        snapshot = run.snapshot()
        if request.args.get("format") == "json" or (
            request.accept_mimetypes.best == "application/json"
            and request.accept_mimetypes["application/json"]
            > request.accept_mimetypes["text/html"]
        ):
            return snapshot
        return render_template("status.html", run=snapshot,
                               published=registry.published())

    @app.get("/runs/<run_id>/result")
    def run_result(run_id: str):
        meta = registry.published_for(run_id)
        if meta is None:
            abort(404)
        path = os.path.join(published_dir, meta["filename"])
        if not os.path.isfile(path):
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True,
                         download_name=meta.get("download_name", "join-result.csv"),
                         max_age=0)

    @app.get("/results/latest")
    def latest_result():
        found = registry.published_path()
        if found is None:
            abort(404)
        meta, path = found
        if not os.path.isfile(path):
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True,
                         download_name=meta.get("download_name", "join-result.csv"),
                         max_age=0)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        _discard_upload_tempfiles(*request.files.values())
        return render_index("上传内容超过服务器允许的大小上限", 413)

    return app


def _discard_upload_tempfiles(*storages) -> None:
    """Close and delete Werkzeug's spool files for the uploads we consumed."""
    for storage in storages:
        stream = getattr(storage, "stream", None)
        path = getattr(stream, "name", None)
        try:
            storage.close()
        except Exception:
            pass
        if isinstance(path, str) and os.path.isfile(path):
            _remove_quiet(path)


def save_upload(storage, destination: str, budget: Budget, stage: str) -> int:
    """Copy an upload into the run directory under the shared budget gate.

    Each chunk is checked against the *measured* directory occupancy before
    it is written, so the upload can never push the run directory past the
    cap and then fail.  Returns the number of bytes written.
    """
    written = 0
    with open(destination, "wb") as out:
        while True:
            chunk = storage.stream.read(1 << 20)
            if not chunk:
                break
            budget.reserve(len(chunk), stage)
            out.write(chunk)
            out.flush()
            written += len(chunk)
    return written


def write_meta(directory: str, meta: dict) -> None:
    tmp = os.path.join(directory, "meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(directory, "meta.json"))


def _remove_quiet(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def run_join(registry: RunRegistry, run: RunState, cfg: Config,
             entry_path: str, upstream_path: str) -> None:
    """Worker thread: join, render, then atomically publish."""
    engine: JoinEngine | None = None
    sampler: threading.Thread | None = None
    sample_stop = threading.Event()

    def sample_peak() -> None:
        # Independent observer: the progress page must show the real measured
        # high-water mark even while the worker is inside a long phase.
        while not sample_stop.wait(0.2):
            try:
                if engine is not None:
                    engine.budget.note()
            except Exception:
                pass

    try:
        run.set(phase="建立索引")
        # The engine's temp root is the run dir itself, so the uploaded
        # copies, the request index, the call spool and the not-yet-published
        # result all share (and are measured against) one budget.
        engine = JoinEngine(run.workdir, cfg)
        run.peak_provider = lambda: engine.budget.peak if engine else 0
        run.used_provider = lambda: engine.budget.measure() if engine else 0
        sampler = threading.Thread(target=sample_peak, name="joinlog-peak",
                                    daemon=True)
        sampler.start()

        with open(entry_path, "rb") as fh:
            engine.load_entries(fh)
        engine.finish()
        run.set(phase="读取上游", stats=engine.stats.as_dict(),
                temp_peak=engine.budget.peak)
        with open(upstream_path, "rb") as fh:
            engine.load_upstream(fh)
        engine.finish()
        run.set(phase="写出结果", stats=engine.stats.as_dict(),
                temp_peak=engine.budget.peak)

        result_name = "result-%s.csv" % run.id
        result_tmp = os.path.join(run.workdir, result_name)
        result_bytes = 0
        with open(result_tmp, "wb") as out:
            for chunk in joinlog.iter_csv(engine):
                # Gate the result append on the freshly measured remaining
                # quota (which includes index growth); refuse before writing.
                engine.budget.reserve(len(chunk), STAGE_RESULT)
                result_bytes += len(chunk)
                out.write(chunk)
                out.flush()
                progress = engine.stats.as_dict()
                progress["temp_peak"] = max(progress["temp_peak"],
                                            engine.budget.peak)
                run.set(stats=progress, result_bytes=result_bytes,
                        temp_peak=engine.budget.peak)
        engine.finish()
        engine.close()
        # Final authoritative gate: after SQLite is closed/flushed, the sum
        # of every file length in the run dir must still fit the shared cap
        # before the result is moved out and published.
        engine.budget.check(STAGE_RESULT)
        stats = engine.stats.as_dict()
        peak = max(engine.stats.temp_peak, engine.budget.peak)

        final_path = os.path.join(registry.published_dir, result_name)
        shutil.move(result_tmp, final_path)
        meta = {
            "run_id": run.id,
            "filename": result_name,
            "download_name": "join-result-%s.csv" % run.id[:8],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "result_bytes": result_bytes,
            "temp_peak": peak,
            "temp_limit": cfg.temp_bytes,
            "memory_records": cfg.memory_records,
            "stats": stats,
        }
        registry.publish(meta)
        # Terminal details are recorded now; the done flag is flipped only in
        # finally() after the run directory has been removed, so a client that
        # observes done can rely on staging being gone.
        run.set(phase="完成", blocked_stage=None, stats=stats,
                result_bytes=result_bytes, temp_peak=peak)
    except TempSpaceExceeded as exc:
        peak = engine.budget.peak if engine is not None else 0
        run.set(phase="失败", blocked_stage=exc.stage,
                error="%s。本次运行的暂存已全部清理，上一份结果仍可下载。" % exc,
                stats=engine.stats.as_dict() if engine else {},
                temp_peak=max(peak, engine.stats.temp_peak if engine else 0))
    except InputError as exc:
        run.set(phase="失败", blocked_stage=None,
                error="输入文件无法处理：%s。本次运行的暂存已全部清理。" % exc,
                stats=engine.stats.as_dict() if engine else {},
                temp_peak=engine.stats.temp_peak if engine else 0)
    except Exception as exc:  # pragma: no cover - defensive
        run.set(phase="失败", blocked_stage=None,
                error="处理失败：%s。本次运行的暂存已全部清理。" % exc,
                temp_peak=engine.stats.temp_peak if engine else 0)
    finally:
        sample_stop.set()
        if sampler is not None:
            sampler.join(timeout=1.0)
        if engine is not None:
            try:
                engine.finish()
            except Exception:
                pass
            try:
                engine.close()
            except Exception:
                pass
        run.peak_provider = None
        run.used_provider = None
        # Nothing in the run dir is needed any more: the result (on success)
        # has already been moved out to the published directory.
        shutil.rmtree(run.workdir, ignore_errors=True)
        # Publish the terminal state only after cleanup has completed.
        run.set(done=True, finished=time.time())


if __name__ == "__main__":  # pragma: no cover
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True)
