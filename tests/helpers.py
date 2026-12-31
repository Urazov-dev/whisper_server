"""Shared test helpers: fake llama-server, ASGI calls without a server, job dicts, the page runner in node.
Imported by the test modules; fixtures defined here are used by name through those imports.
"""

import asyncio
import importlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import app.summary.llm as llm_mod
from app import config
from app.errors.job_errors import JobStopped
from app.jobs import (
    md_summary,
    runners,
    state_file,
    store,
    summary_step,
    url_job,
    worker as worker_local_submit,
    worker as worker_mod,
)
from app.sources import download as src_download, youtube as src_youtube
from app.transcription import audio as audio_mod, models as models_mod, transcribe as transcribe_mod


def put_job(ws, **kw):
    """A ready entry in JOBS (the state the job would reach by itself)."""
    base = {
        "id": uuid.uuid4().hex[:8],
        "path": "C:\\media\\lec.mp3",
        "status": "done",
        "progress": 100,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": True,
        "formats": ["md"],
        "output_dir": None,
        "overwrite": False,
        "outputs": [],
        "duration": 1.0,
        "error": None,
        "created": "2026-12-01T10:00:00",
        "started": None,
        "finished": None,
        "source": "local",
        "batched": False,
        "resumed": 0,
        "summary": False,
        "summary_lang": "en",
        "summary_outputs": [],
        "stage": "",
    }
    base.update(kw)
    with ws.JOBS_LOCK:
        ws.JOBS[base["id"]] = base
    return base


def deferred_job(ws, env, name, **kw):
    """A job in the state "transcript ready, summary deferred" (as after run_local_job)."""
    out = env.tmp / "out"
    out.mkdir(exist_ok=True)
    stem = Path(name).stem
    md = out / f"{stem}.md"
    md.write_text(f"# {stem}\n\nтекст\n", encoding="utf-8")
    base = dict(
        status="queued",
        summary=True,
        summary_lang="en",
        summary_deferred=True,
        progress=50,
        outputs=[str(md)],
        path=str(env.tmp / name),
        output_dir=str(out),
        formats=["md"],
        started=ws.now_iso(),
        created="2026-12-01T10:00:00",
        language="ru",
        stage="ждёт саммари",
        transcript_done={
            "outputs": [str(md)],
            "stem": stem,
            "summary_lang": "ru",
            "info": {"language": "ru", "languages": {"ru": 1.0}, "duration": 4.0},
        },
    )
    base.update(kw)
    return put_job(ws, **base), md


class Crash(BaseException):
    """Simulates a power loss / KeyboardInterrupt in the middle of a job (not caught by except Exception)."""


def job_dict(jid="a1b2c3d4", status="queued", **kw):
    base = {
        "id": jid,
        "path": f"C:\\media\\{jid}.mp3",
        "status": status,
        "progress": 0,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": True,
        "formats": ["md", "srt"],
        "output_dir": None,
        "overwrite": False,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": "2026-11-30T10:00:00",
        "started": None,
        "finished": None,
        "source": "local",
        "batched": False,
        "resumed": 0,
    }
    base.update(kw)
    return base


def url_job_dict(jid="u1", **kw):
    base = job_dict(
        jid,
        path="https://example.com/course",
        kind="url",
        title=None,
        stage="",
        items_total=None,
        items_done=0,
        errors=[],
        source="url",
    )
    base.update(kw)
    return base


def write_state(path, jobs=None, raw=None):
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        path.write_text(json.dumps({"version": 1, "jobs": jobs or []}, ensure_ascii=False), encoding="utf-8")


_WS = importlib.import_module("server_facade")


@pytest.fixture(scope="session")
def _ws_module():
    return _WS


@pytest.fixture
def state(_ws_module, monkeypatch, tmp_path):
    """Isolation: own STATE_FILE, own queue (the worker does not touch the test's jobs), own INBOX_DIR."""
    path = tmp_path / "jobs_state.json"
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return SimpleNamespace(path=path, queue=q, inbox=tmp_path / "inbox", tmp=tmp_path)


class Engine:
    """faster-whisper stub: transcribe() returns a lazy generator, like the real one."""

    def __init__(self, errors=(), gen_fail=None, segs=None):
        self.model = None
        self.calls = []
        self._errors = list(errors)
        self._gen_fail = gen_fail
        self.segs = (
            segs
            if segs is not None
            else [
                SimpleNamespace(start=0.0, end=2.0, text="Привет"),
                SimpleNamespace(start=2.0, end=4.0, text="мир"),
            ]
        )
        self.info = SimpleNamespace(duration=4.0, language="ru")

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        if self._errors:
            raise self._errors.pop(0)
        return self._gen(), self.info

    def _gen(self):
        for i, s in enumerate(self.segs):
            if self._gen_fail is not None and i == 1:
                raise self._gen_fail
            yield s


class FakeManager:
    def __init__(self, model):
        self.slot = {"model": model, "batched": None, "active": 0, "last_used": 0.0, "load_lock": threading.Lock()}
        self.infer_lock = threading.Lock()
        self.released = 0

    def acquire(self, name):
        return self.slot

    def release(self, slot):
        self.released += 1


@pytest.fixture
def tx(_ws_module, monkeypatch):
    ws = _ws_module
    model = Engine()
    mgr = FakeManager(model)
    pipes = []

    def make_pipe(model):
        p = Engine()
        p.model = model
        pipes.append(p)
        return p

    monkeypatch.setattr(models_mod, "manager", mgr)
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", make_pipe)
    return SimpleNamespace(model=model, mgr=mgr, pipes=pipes, ws=ws)


def http_delete(ws, job_id, query="", auth=None):
    """One DELETE to the app without a server: status and JSON response."""
    headers = [(b"host", b"testserver")]
    if auth:
        headers.append((b"authorization", auth.encode("latin-1")))
    path = f"/v1/jobs/{job_id}"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "DELETE",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": headers,
        "client": ("127.0.0.1", 5555),
        "server": ("testserver", 80),
    }
    msgs = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        return msgs.pop(0) if msgs else {"type": "http.disconnect"}

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    resp["json"] = json.loads(resp["body"].decode("utf-8"))
    return resp


@pytest.fixture
def inbox(ws, tmp_path, monkeypatch):
    """INBOX_DIR — a separate folder inside tmp_path (the module reads INBOX_DIR on every call)."""
    box = tmp_path / "inbox"
    box.mkdir()
    monkeypatch.setattr(config, "INBOX_DIR", str(box))
    return box


@pytest.fixture
def gate(ws, monkeypatch):
    """Fake transcription: block* holds the worker until release, boom* fails, the rest write
    <stem>.md into output_dir and become done. Nothing but these files is created."""
    g = SimpleNamespace(release=threading.Event(), calls=[])

    def fake_run(job):
        g.calls.append(job["id"])
        name = Path(job["path"]).name
        if name.startswith("block"):
            g.release.wait(5)
        if name.startswith("boom"):
            raise RuntimeError("boom")
        out = Path(job["output_dir"]) / (Path(job["path"]).stem + ".md")
        out.write_text("результат", encoding="utf-8")
        job.update(status="done", progress=100, outputs=[str(out)])

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    yield g
    g.release.set()


def enqueue(ws, path, out_dir):
    job, ev = ws.enqueue_job(
        Path(path), Path(out_dir), "large-v3", ["md"], "ru", "transcribe", None, None, None, None, source="test"
    )
    return job, ev


def wait_status(ws, wait_for, job_id, status):
    wait_for(lambda: job_id in ws.JOBS and ws.JOBS[job_id]["status"] == status, msg=f"job {status}")


@pytest.fixture
def clean_env():
    """Restore os.environ after tests that call prepare() (it writes into os.environ directly)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def entry():
    import whisper_server

    return whisper_server


worker = importlib.import_module("app.jobs.worker")


CONFLICT_RERUN_RUNNING = "Запустить снова можно только завершённую, остановленную задачу или с ошибкой (статус running)"


def _add_job(job_id, status, **extra):
    """Puts a minimal job dict into the shared list (the same dict object the endpoints read)."""
    job = {"id": job_id, "status": status, "outputs": [], "stage": "", "path": "x.mp3"}
    job.update(extra)
    with store.JOBS_LOCK:
        store.JOBS[job_id] = job
    return job


@pytest.fixture
def gate_jobs_delete(ws, monkeypatch):
    """Replaces run_local_job: block*.mp3 files hold the worker (status running) until release,
    boom*.mp3 fail with an error, the rest finish at once. calls — the real start order."""
    g = SimpleNamespace(release=threading.Event(), calls=[])

    def fake_run(job):
        g.calls.append(job["id"])
        name = Path(job["path"]).name
        if name.startswith("block"):
            g.release.wait(5)
        if name.startswith("boom"):
            raise RuntimeError("boom")
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    yield g
    g.release.set()


def enqueue_jobs_delete(ws, name, out_dir=None):
    job, ev = ws.enqueue_job(
        Path(name), Path(out_dir or "."), "large-v3", ["md"], "ru", "transcribe", None, None, None, None, source="test"
    )
    return job, ev


def status_of(ws, job_id):
    return ws.JOBS[job_id]["status"] if job_id in ws.JOBS else None


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Recorder for worker.enqueue_job and store.prune_jobs. ALLOWED_ROOTS is off (no 403 in endpoint tests)."""
    calls, prunes = [], []

    def enqueue(
        f,
        out_dir,
        model,
        formats,
        language,
        task,
        prompt,
        prompt_src,
        hotwords,
        hot_src,
        vad_filter=True,
        overwrite=False,
        source="local",
        batched=False,
        summary=False,
        summary_lang="en",
    ):
        job = {
            "id": uuid.uuid4().hex[:8],
            "path": str(f),
            "output_dir": str(out_dir),
            "status": "queued",
            "prompt": prompt,
            "prompt_source": prompt_src,
            "hotwords": hotwords,
            "hotwords_source": hot_src,
            "overwrite": overwrite,
            "formats": formats,
            "source": source,
        }
        calls.append(job)
        return job, threading.Event()

    monkeypatch.setattr(worker_local_submit, "enqueue_job", enqueue)
    monkeypatch.setattr(store, "prune_jobs", lambda: prunes.append(1))
    monkeypatch.setattr(config, "ALLOWED_ROOTS", [])
    return SimpleNamespace(calls=calls, prunes=prunes)


def touch(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


MD = "# Лекция\n\nПро агентов и RAG.\n".encode("utf-8")


def enqueue_md(env, name, data=MD, deferred=False):
    p = env.tmp / name
    p.write_bytes(data)
    return md_summary.enqueue_md_summary(p, env.tmp, "ru", deferred=deferred)


@pytest.fixture
def parked(monkeypatch):
    """Jobs go into a queue the worker does not read: the "queued" state without a start."""
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    return q


def enqueue_local(ws, env, name, summary=True, lang="en", formats=("md",)):
    job, ev = ws.enqueue_job(
        env.tmp / name,
        env.tmp / "out",
        "large-v3",
        list(formats),
        "ru",
        "transcribe",
        None,
        None,
        None,
        None,
        summary=summary,
        summary_lang=lang,
    )
    return job, ev


def hold_audio(ws, env, name):
    """Audio without a summary that holds the worker until the test releases it (the job "occupies" the queue)."""
    env.gates[name] = threading.Event()
    job, _ = enqueue_local(ws, env, name, summary=False)
    return job, env.gates[name]


def md_file(folder, name, data=MD):
    p = Path(folder) / name
    p.write_bytes(data)
    return p


class FakeTime:
    """Stands in for the time module inside state_file: records the pauses instead of sleeping."""

    def __init__(self):
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)


@pytest.fixture
def fake_time(monkeypatch):
    """Replaces the time module as seen by state_file only."""
    ft = FakeTime()
    monkeypatch.setattr(state_file, "time", ft)
    return ft


def make_job(jid, status="queued", **kw):
    job = {"id": jid, "status": status, "path": f"C:\\media\\{jid}.mp3", "created": "2026-12-01T10:00:00"}
    job.update(kw)
    return job


def permission_error():
    return PermissionError(13, "Access is denied", None, 5)


class FlakyRead:
    """Stands in for state_file._read_text: raises `make_exc()` for the first `failures` calls, then returns text."""

    def __init__(self, failures, make_exc, text):
        self.failures = failures
        self.make_exc = make_exc
        self.text = text
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.make_exc()
        return self.text


def locked_error():
    return PermissionError(13, "The process cannot access the file", None, 32)


def saved_text(*jobs):
    return json.dumps({"version": 1, "saved": "t", "jobs": list(jobs)}, ensure_ascii=False)


WS = importlib.import_module("server_facade")


REAL_RUN_URL = url_job.run_url_job  # before the conftest fixtures: conftest replaces run_url_job with a stub


ITEM = {"rel": "Лекция 1.mp4", "title": "Лекция 1", "kind": "ytdlp", "url": "https://example.com/v1"}


SLEEPER = """import pathlib, sys, time
if len(sys.argv) > 2 and sys.argv[2] == "frag":  # как --FragN у yt-dlp: файл в текущей папке
    pathlib.Path("--Frag1").write_bytes(b"x" * 1000)
time.sleep(float(sys.argv[1]))
"""


OK_YTDLP = """import pathlib, sys
pathlib.Path("--Frag1").write_bytes(b"x" * 1000)
sys.stdout.buffer.write(bytes(16000 * 4))
"""


FAIL_YTDLP = """import sys
sys.stderr.write("ERROR: boom")
sys.exit(1)
"""


TREE_PARENT = """import subprocess, sys, time
subprocess.Popen([sys.executable, sys.argv[2], sys.argv[1]], stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(60)
"""


HEARTBEAT = """import sys, time
f = open(sys.argv[1], "a")
while True:
    f.write("x"); f.flush(); time.sleep(0.05)
"""


@pytest.fixture(scope="session")
def scripts(tmp_path_factory):
    d = tmp_path_factory.mktemp("dl_scripts")
    paths = {
        "sleeper": d / "sleeper.py",
        "ok": d / "ok_ytdlp.py",
        "fail": d / "fail_ytdlp.py",
        "tree": d / "tree_parent.py",
        "hb": d / "heartbeat.py",
    }
    for k, src in (
        ("sleeper", SLEEPER),
        ("ok", OK_YTDLP),
        ("fail", FAIL_YTDLP),
        ("tree", TREE_PARENT),
        ("hb", HEARTBEAT),
    ):
        paths[k].write_text(src, encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Own _DL, own paths (cookies, state, inbox), own queue; model unloads are stubs."""
    monkeypatch.setattr(src_download, "_DL", threading.local())
    monkeypatch.setattr(config, "COOKIES_FILE", str(tmp_path / "cookies.txt"))  # the real cookies.txt is left alone
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 0.0)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", 0.0)
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(models_mod.manager, "unload", lambda *a, **k: [])
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: None)
    monkeypatch.setattr(url_job, "run_url_job", url_job.run_url_job)  # the real one (conftest replaces it with a stub)
    return tmp_path


@pytest.fixture
def worker_stop_download(monkeypatch):
    """The real job_worker on its own queue (the global queue is not touched)."""
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(
        url_job, "run_url_job", REAL_RUN_URL
    )  # conftest replaces it with a stub (done without downloading)
    threading.Thread(target=WS.job_worker, args=(q,), daemon=True).start()
    return q


def set_ff(monkeypatch, argv):
    monkeypatch.setattr(src_youtube, "ffmpeg_cmd", lambda inp, headers=None: list(argv))
    monkeypatch.setattr(src_download, "ffmpeg_cmd", lambda inp, headers=None: list(argv))


def ff_sleep(scripts):
    return [sys.executable, scripts["sleeper"], "60"]


def spawn_sleep(seconds=60):
    return subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_later(job, delay):
    t = threading.Timer(delay, lambda: job.__setitem__("stop_requested", True))
    t.start()
    return t


def wait_until(pred, timeout=10.0, msg="condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(
        f"timeout waiting for {msg}: {[(k, v.get('status'), v.get('stage')) for k, v in list(WS.JOBS.items())]}"
    )


def dl_job(jid="dl1", **kw):
    base = {"id": jid, "stage": "скачиваю звук: Лекция 1.mp4", "status": "running"}
    base.update(kw)
    return base


def make_url_job(jid="u1", **kw):
    base = {
        "id": jid,
        "path": "https://example.com/course",
        "kind": "url",
        "status": "queued",
        "progress": 0,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": True,
        "formats": ["md"],
        "output_dir": None,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": "2026-12-01T10:00:00",
        "started": None,
        "finished": None,
        "source": "url",
        "batched": False,
        "resumed": 0,
        "stage": "",
        "title": None,
        "items_total": None,
        "items_done": 0,
        "errors": [],
    }
    base.update(kw)
    return base


def fake_transcribe(ws_calls=None):
    def transcribe(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        temperature=None,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
    ):
        if should_stop and should_stop():
            raise JobStopped()
        if ws_calls is not None:
            ws_calls.append(label)
        segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир")]
        return segs, SimpleNamespace(duration=2.0, language="ru")

    return transcribe


AUDIO = np.zeros(16000, dtype=np.float32)


def sleep_download(monkeypatch, scripts):
    """item_audio stub: the real killable over a real child process (waits until stopped)."""
    seen = {}

    def item_audio(item):
        p = spawn_sleep(60)
        seen["proc"] = p
        with src_download.killable(p):
            p.wait()
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    return seen


def dl_ctx(job=None):
    job = job or dl_job()
    src_download._DL.job = job
    return job


def wait_status_stop_download(jid, statuses, timeout=15.0):
    wait_until(
        lambda: (WS.JOBS.get(jid) or {}).get("status") in statuses or jid not in WS.JOBS,
        timeout=timeout,
        msg=f"status {statuses}",
    )
    return WS.JOBS.get(jid, {}).get("status")


ORIG_RUN_LOCAL = runners.run_local_job


ORIG_RUN_URL = url_job.run_url_job


@pytest.fixture
def _real_runners(_ws_module, monkeypatch):
    """conftest replaces run_*_job with a stub; here the real ones are restored (tests patch
    transcription/loading themselves where needed)."""
    monkeypatch.setattr(runners, "run_local_job", ORIG_RUN_LOCAL)
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)


def job_dict_stop_rerun(jid="a1b2c3d4", status="queued", **kw):
    base = {
        "id": jid,
        "path": f"C:\\media\\{jid}.mp3",
        "status": status,
        "progress": 0,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": True,
        "formats": ["md", "srt"],
        "output_dir": None,
        "overwrite": False,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": "2026-12-01T10:00:00",
        "started": None,
        "finished": None,
        "source": "local",
        "batched": False,
        "resumed": 0,
    }
    base.update(kw)
    return base


def multipart(fields=None, files=()):
    """files: (field name, file name, bytes). Returns (body, content-type)."""
    b = "----whisperSummaryBoundary"
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    for field, fname, data in files:
        parts.append(
            (
                f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{fname}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def asgi_call(ws, method, path, json_body=None, multipart=None):
    """One request to the app without a server. Returns status, body (bytes), json (or None)."""
    if json_body is not None:
        body, ctype = json.dumps(json_body).encode("utf-8"), "application/json"
    elif multipart is not None:
        body, ctype = multipart
    else:
        body, ctype = b"", None
    raw_path, _, qs = path.partition("?")
    headers = [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())]
    if ctype:
        headers.append((b"content-type", ctype.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode(),
        "root_path": "",
        "query_string": qs.encode(),
        "headers": headers,
        "client": ("127.0.0.1", 5555),
        "server": ("testserver", 80),
    }
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if pending:
            return pending.pop(0)
        await asyncio.Event().wait()  # the client does not disconnect (otherwise FileResponse aborts sending the file)

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    try:
        resp["json"] = json.loads(resp["body"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        resp["json"] = None
    return resp


def stop(ws, jid):
    return asgi_call(ws, "POST", f"/v1/jobs/{jid}/stop")


def rerun(ws, jid):
    return asgi_call(ws, "POST", f"/v1/jobs/{jid}/rerun")


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


class TimeStub:
    """A ws.time stand-in: sleep records the pause (and may set a stop), the rest is the real time."""

    def __init__(self, on_sleep=None):
        self.sleeps = []
        self._on_sleep = on_sleep

    def sleep(self, s):
        self.sleeps.append(s)
        if self._on_sleep:
            self._on_sleep(len(self.sleeps))

    def __getattr__(self, name):
        return getattr(time, name)


class CountingEngine:
    """faster-whisper stub: a lazy segment generator; counts how many were really yielded."""

    def __init__(self, n=5, on_yield=None):
        self.n = n
        self.produced = 0
        self.calls = []
        self.on_yield = on_yield  # on_yield(i) is called when segment i has been yielded by the generator
        self.info = SimpleNamespace(duration=2.0 * n, language="ru")

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return self._gen(), self.info

    def _gen(self):
        for i in range(self.n):
            self.produced += 1
            yield SimpleNamespace(start=2.0 * i, end=2.0 * i + 2.0, text=f"фраза {i}")
            if self.on_yield:
                self.on_yield(i)


class MgrFake:
    """ModelManager stub: one slot, release/unload counters."""

    def __init__(self, model):
        self.slot = {"model": model, "batched": None, "active": 0, "last_used": 0.0, "load_lock": threading.Lock()}
        self.infer_lock = threading.Lock()
        self.released = 0
        self.unloads = 0

    def acquire(self, name):
        return self.slot

    def release(self, slot):
        self.released += 1

    def unload(self, *a, **kw):
        self.unloads += 1


@pytest.fixture
def state_stop_rerun(_ws_module, monkeypatch, tmp_path):
    """Own STATE_FILE, own queue, own INBOX_DIR — no worker (the test reads the queue itself)."""
    path = tmp_path / "jobs_state.json"
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return SimpleNamespace(path=path, queue=q, inbox=tmp_path / "inbox", tmp=tmp_path)


@pytest.fixture
def worker_stop_rerun(_ws_module, monkeypatch, tmp_path):
    """The real job_worker in a separate thread on its own queue."""
    ws = _ws_module
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    threading.Thread(target=ws.job_worker, args=(q,), daemon=True).start()  # forever on its own queue
    return SimpleNamespace(queue=q, path=tmp_path / "jobs_state.json", inbox=tmp_path / "inbox")


def _wait_status(wait_for, ws, jid, status, timeout=5.0):
    wait_for(
        lambda: ws.JOBS[jid]["status"] == status,
        timeout=timeout,
        msg=f"{jid} -> {status} (сейчас {ws.JOBS[jid]['status']})",
    )


ORIG_RUN_MD = importlib.import_module("app.jobs.md_summary").run_md_job


META = {
    "model": "large-v3",
    "task": "transcribe",
    "source": "lec.mp3",
    "language_mode": None,
    "prompt_source": None,
    "hotwords_source": None,
}


def _segs():
    return [
        SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
        SimpleNamespace(start=2.0, end=4.0, text="hello world"),
    ]


class FakeLLM:
    """llama-server behaviour: which profiles are up, busy state, streamed answer, errors."""

    def __init__(self):
        self.models = ["qwen-text"]  # None: the server does not answer (503)
        self.shared = False  # True: `models` are the names of one server
        self.n_ctx = 8192  # None: the /v1/models response has no n_ctx
        self.busy = False
        self.busy_seq = []  # /slots answers in turn, then self.busy
        self.slots_code = 200
        self.props = None  # the /props answer; None: 404
        self.gets = []  # paths of every GET
        self.reply = ["Тезисы", " готовы"]
        self.chat_code = 200
        self.before_stream = None  # called in the server thread before the answer
        self.after_reply = []  # lines after the last chunk, before [DONE]
        self.after_done = []  # lines after [DONE] — the client must not read them
        self.requests = []  # (path, body) of every POST
        self.start_code, self.start_text = 0, ""
        self.start_loads = True  # the start script brings up qwen-text
        self.stop_code = 0

    def next_busy(self):
        return self.busy_seq.pop(0) if self.busy_seq else self.busy


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # the body ends by closing the connection — no Content-Length

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _line(self, s):
        try:
            self.wfile.write(s.encode("utf-8") + b"\n")
            self.wfile.flush()
        except OSError:  # the client aborted the stream (job stop): BrokenPipe / 10053 / 10054
            pass

    def do_GET(self):
        st = self.server.fake
        st.gets.append(self.path)
        if self.path == "/v1/models":
            if st.models is None:
                return self._json(503, {"error": "unavailable"})
            meta = {"n_ctx": st.n_ctx} if st.n_ctx else {}
            if st.shared:  # one server under several names, as llama-server --alias a,b,c answers
                one = {"id": st.models[0], "aliases": st.models, "meta": meta}
                return self._json(200, {"data": [one]})
            return self._json(200, {"data": [{"id": m, "meta": meta} for m in st.models]})
        if self.path == "/props" and st.props is not None:
            return self._json(200, st.props)
        if self.path == "/slots":
            if st.slots_code != 200:
                return self._json(st.slots_code, {"error": "no slots"})
            return self._json(200, [{"id": 0, "is_processing": st.next_busy()}])
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        st = self.server.fake
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        st.requests.append((self.path, body))
        if st.models is None:  # profile unloaded: the port does not answer
            return self._json(503, {"error": "unavailable"})
        if st.chat_code != 200:
            return self._json(st.chat_code, {"error": "boom"})
        if st.before_stream:
            st.before_stream()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in st.reply:
            self._line("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}, ensure_ascii=False))
            self._line("")
        for s in st.after_reply:
            self._line(s)
        self._line("data: [DONE]")
        self._line("")
        for s in st.after_done:
            self._line(s)


def settle_llm(timeout=10):
    """Wait until no request of an earlier test is still inside llm.using()/chat() (a worker thread may finish
    a moment after the test ends), then start from 0. Plain assignment on purpose: monkeypatching the counter
    would restore a value taken while such a thread was inside, and leave active=1 for every later test."""
    deadline = time.time() + timeout
    while llm_mod.llm.active > 0 and time.time() < deadline:
        time.sleep(0.02)
    if llm_mod.llm.active > 0:
        warnings.warn(
            f"llm.active={llm_mod.llm.active} after {timeout} s: a thread of an earlier test is stuck in the LLM",
            stacklevel=2,
        )
    llm_mod.llm.active = 0
    llm_mod.llm.full_gpu = False  # also set by ensure() in job threads: plain reset, not monkeypatch


@pytest.fixture
def llm_srv(ws, monkeypatch):
    """Fake llama-server on a random port; _script (PowerShell) is replaced and records calls in scripts."""
    st = FakeLLM()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.fake = st
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm_mod, "LLM_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    # a local address — bypasses the system/registry proxy
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(urllib.request.ProxyHandler({})))
    scripts = []

    def fake_script(path, args=()):
        scripts.append(path)
        if path == llm_mod.LLM_START_SCRIPT:
            st.start_args.append(list(args))
            if st.start_code == 0 and st.start_loads:
                st.models = [llm_mod.LLM_MODEL]
            return st.start_code, st.start_text
        if path == llm_mod.LLM_STOP_SCRIPT:
            if st.stop_code == 0:
                st.models = None
            return st.stop_code, "stopped"
        raise AssertionError(f"неизвестный скрипт: {path}")

    monkeypatch.setattr(llm_mod.llm, "_script", fake_script)
    settle_llm()
    st.scripts = scripts
    st.start_args = []
    st.START = llm_mod.LLM_START_SCRIPT
    st.STOP = llm_mod.LLM_STOP_SCRIPT
    yield st
    settle_llm()  # the job thread of this test leaves chat() before the fake server stops
    srv.shutdown()
    srv.server_close()


def stop_when_chatting(llm):
    """Stopping a job right during the summary: the llama-server stream hook waits until the test hands over the job.
    Returns bind(job)."""
    ref, ready = {}, threading.Event()

    def hook():
        ready.wait(10)
        ref["job"]["stop_requested"] = True

    llm.before_stream = hook

    def bind(job):
        ref["job"] = job
        ready.set()

    return bind


class FakeManager_summary:
    """ModelManager stub: only a counter of Whisper unloads."""

    def __init__(self):
        self.unloads = 0

    def unload(self, *a, **kw):
        self.unloads += 1
        return []

    def status(self):
        return {}


def make_job_summary(ws, out_dir=None, formats=("md",), lang="en", **kw):
    """A job for job_summary / run_* (a dict as from enqueue_*)."""
    job = {
        "id": uuid.uuid4().hex[:8],
        "status": "running",
        "formats": list(formats),
        "summary": True,
        "summary_lang": lang,
        "summary_outputs": [],
        "stage": "",
        "output_dir": str(out_dir or ""),
        "path": "C:\\media\\lec.mp3",
        "kind": None,
    }
    job.update(kw)
    return job


@pytest.fixture
def real_runners(ws, monkeypatch):
    """conftest replaces run_*_job with a stub; here the real ones are restored (Whisper/network are stubs below)."""
    monkeypatch.setattr(runners, "run_local_job", ORIG_RUN_LOCAL)
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)
    monkeypatch.setattr(importlib.import_module("app.jobs.md_summary"), "run_md_job", ORIG_RUN_MD)

    def no_network(*a, **kw):
        raise RuntimeError("сеть в тестах отключена")

    monkeypatch.setattr(url_job, "list_url_items", no_network)  # a safety net against jobs left in the shared queue
    monkeypatch.setattr(url_job, "item_audio", no_network)


def fake_transcribe_summary(gates=None, calls=None):
    """transcribe_audio stub. gates: {job label substring: Event} — wait before transcribing."""

    def fake(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
        **kw,
    ):
        if calls is not None:
            calls.append(label)
        for key, ev in (gates or {}).items():
            if key in label:
                ev.wait(10)
                break
        if should_stop and should_stop():
            raise _WS.JobStopped()
        if progress:
            progress(50)
        return _segs(), SimpleNamespace(duration=4.0, language="ru")

    return fake


@pytest.fixture
def local_env(ws, real_runners, llm_srv, monkeypatch, tmp_path):
    """The real queue worker + local jobs; Whisper, audio and unloads are stubs."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    env = SimpleNamespace(mgr=mgr, unloads=unloads, llm=llm_srv, tmp=tmp_path, calls=[], gates={})
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_summary(env.gates, env.calls))
    return env


@pytest.fixture
def url_env(ws, real_runners, llm_srv, monkeypatch, tmp_path):
    """Links: item list and download are stubs; Whisper and unloads are stubs."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    env = SimpleNamespace(mgr=mgr, unloads=unloads, llm=llm_srv, tmp=tmp_path, items=[], title="Курс")

    def list_url_items(url):
        return env.title, [dict(i) for i in env.items]

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_summary())
    return env


def _idle_worker(ws):
    # the shared worker may still be finishing the previous test's job — its unload does not belong here
    for _ in range(200):
        if not any(j["status"] in ("running", "queued") for j in ws.JOBS.values()):
            break
        time.sleep(0.05)


def url_items(*rels):
    return [{"rel": r, "kind": "yt", "url": f"https://example.com/v/{i}"} for i, r in enumerate(rels)]


def make_done_summary_job(ws, tmp_path, summary_error=None):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    tr, sm = out / "lec.md", out / "summary_lec.md"
    tr.write_text("ТРАНСКРИПТ", encoding="utf-8")
    sm.write_text("САММАРИ", encoding="utf-8")
    return put_job(
        ws,
        id=uuid.uuid4().hex[:8],
        summary=True,
        summary_lang="ru",
        output_dir=str(out),
        outputs=[str(tr), str(sm)],
        summary_outputs=[str(sm)],
        summary_error=summary_error,
    )


class Rec(dict):
    """A job that records every progress value (job.__setitem__ and obj[...] = ...)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hist = []

    def __setitem__(self, k, v):
        if k == "progress":
            self.hist.append(v)
        super().__setitem__(k, v)


def fine_progress(ws, monkeypatch, expected=100):
    """One "batch" of tokens gives a visible bar step: 20 chunks = 0.2 with 100 tokens expected."""
    monkeypatch.setattr(llm_mod, "SUMMARY_EXPECTED_TOKENS", expected)


def scripted_transcribe(ws, monkeypatch, calls, segs=None, language="ru", steps=(0, 100)):
    """transcribe_audio stub: reports progress steps and segments segs (Russian by default)."""

    def fake(
        audio,
        model_name,
        language_=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
        **kw,
    ):
        calls.append(label)
        for p in steps:
            if progress:
                progress(p)
        return (segs if segs is not None else _segs()), SimpleNamespace(duration=4.0, language=language)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake)


def _cyr_segs(text):
    return [SimpleNamespace(start=0.0, end=2.0, text=text), SimpleNamespace(start=2.0, end=4.0, text=text)]


UK_SEGS = _cyr_segs("Сьогодні ми говоримо про історію України і її культуру")


DE_SEGS = [
    SimpleNamespace(start=0.0, end=2.0, text="Guten Tag und willkommen zur Vorlesung"),
    SimpleNamespace(start=2.0, end=4.0, text="Heute sprechen wir über Geschichte"),
]


def record_calls(monkeypatch):
    """Wraps summary_step.job_summary (the real one runs inside): records where and the job id of each call."""
    calls = []
    real = summary_step.job_summary

    def spy(job, md_text, out_dir, stem, where, **kw):
        calls.append({"where": where, "job_id": job["id"]})
        return real(job, md_text, out_dir, stem, where, **kw)

    monkeypatch.setattr(summary_step, "job_summary", spy)
    return calls


def replace_summary(monkeypatch, fn):
    """Puts a stub in place of summary_step.job_summary (the callers look it up on the module each time)."""
    monkeypatch.setattr(summary_step, "job_summary", fn)


@pytest.fixture
def tmp_dir(monkeypatch, tmp_path):
    """TMP_DIR of the test: a folder that does NOT exist yet (temp_upload must create it)."""
    d = tmp_path / "inbox" / "_tmp"
    monkeypatch.setattr(config, "TMP_DIR", d)
    return d


def _listing(d):
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


@pytest.fixture
def _isolate(_ws_module, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "COOKIES_FILE", str(tmp_path / "cookies.txt"))
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [60.0, 120.0])
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", 0.0)
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    yield


def youtube_job(jid="yt1", status="queued", **kw):
    base = {
        "id": jid,
        "path": "https://www.youtube.com/watch?v=abc123",
        "kind": "url",
        "status": status,
        "progress": 0,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": True,
        "formats": ["md"],
        "output_dir": None,
        "overwrite": False,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": "2026-12-01T10:00:00",
        "started": None,
        "finished": None,
        "source": "url",
        "batched": False,
        "resumed": 0,
        "title": None,
        "stage": "",
        "items_total": None,
        "items_done": 0,
        "errors": [],
    }
    base.update(kw)
    return base


def put_job_youtube_block(ws, job):
    with ws.JOBS_LOCK:
        ws.JOBS[job["id"]] = job
    return job


def call(ws, method, path, body=None, client=("127.0.0.1", 5555), headers=()):
    """A request straight to the ASGI app (httpx is not installed, TestClient is unavailable)."""
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = [(b"host", b"testserver"), (b"content-length", str(len(raw)).encode())]
    if body is not None:
        hdrs.append((b"content-type", b"application/json"))
    hdrs += [(k.lower().encode("latin-1"), v.encode("utf-8")) for k, v in headers]
    path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode("ascii"),
        "headers": hdrs,
        "client": client,
        "server": ("testserver", 80),
    }
    pending = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    try:
        resp["json"] = json.loads(resp["body"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        resp["json"] = None
    return resp


def run_worker(ws, *ids):
    """Run the worker on its own queue until it takes all ids and finishes the last one.
    A dummy marker is taken after all jobs, so its disappearance = the jobs are finished."""
    q = queue.Queue()
    for i in ids:
        q.put(i)
    q.put("__end__")
    t = threading.Thread(target=ws.job_worker, args=(q,), daemon=True)
    t.start()
    end = time.time() + 10
    while not q.empty():
        assert time.time() < end, "worker did not drain its queue"
        time.sleep(0.005)
    time.sleep(0.02)  # the last job may still be running finally (the queue is already empty)


def _block_run(exc_factory, calls=None):
    def run(job):
        if calls is not None:
            calls.append(job["id"])
        raise exc_factory()

    return run
