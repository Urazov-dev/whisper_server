"""Stopping a job ("Stop") and running it again ("Run again"): the stop/rerun endpoints,
the queue worker, transcription with should_stop, retry pauses, restoring state from disk.

Offline: the Whisper model, network and yt-dlp are stubs. httpx is not installed, so TestClient
is unavailable — requests go straight to the ASGI app (the asgi_call helper, as in test_batched_resume.py).
The queue worker is a separate thread on its own queue (the global queue and worker are not touched)."""
import asyncio
import copy
import json
import queue
import shutil
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from app.transcription import models as models_mod, transcribe as transcribe_mod

import importlib
from app import config
from app.transcription import audio as audio_mod
from app.jobs import retries, runners, url_job
from app.jobs import store

_WS = importlib.import_module("whisper_server")
ORIG_RUN_LOCAL = runners.run_local_job
ORIG_RUN_URL = url_job.run_url_job

AUDIO = np.zeros(16000, dtype=np.float32)


@pytest.fixture(scope="session")
def _ws_module():
    return _WS


@pytest.fixture(autouse=True)
def _real_runners(_ws_module, monkeypatch):
    """conftest replaces run_*_job with a stub; here the real ones are restored (tests patch
    transcription/loading themselves where needed)."""
    monkeypatch.setattr(runners, "run_local_job", ORIG_RUN_LOCAL)
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)


# ---------------------------------------------------------------- helpers

def job_dict(jid="a1b2c3d4", status="queued", **kw):
    base = {
        "id": jid, "path": f"C:\\media\\{jid}.mp3", "status": status, "progress": 0,
        "model": "large-v3", "language": "ru", "task": "transcribe", "prompt": None,
        "prompt_source": None, "hotwords": None, "hotwords_source": None, "vad_filter": True,
        "formats": ["md", "srt"], "output_dir": None, "overwrite": False, "outputs": [],
        "duration": None, "error": None, "created": "2026-12-01T10:00:00", "started": None,
        "finished": None, "source": "local", "batched": False, "resumed": 0,
    }
    base.update(kw)
    return base


def url_job_dict(jid="u1", **kw):
    base = job_dict(jid, path="https://example.com/course", kind="url", title=None, stage="",
                    items_total=None, items_done=0, errors=[], source="url")
    base.update(kw)
    return base


def asgi_call(ws, method, path, json_body=None):
    """One request to the app without a server. Returns status, body, json."""
    body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": b"", "headers": headers, "client": ("127.0.0.1", 5555),
             "server": ("testserver", 80)}
    pending = [{"type": "http.request", "body": body, "more_body": False}]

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


def stop(ws, jid):
    return asgi_call(ws, "POST", f"/v1/jobs/{jid}/stop")


def rerun(ws, jid):
    return asgi_call(ws, "POST", f"/v1/jobs/{jid}/rerun")


def write_state(path, jobs):
    path.write_text(json.dumps({"version": 1, "jobs": jobs}, ensure_ascii=False), encoding="utf-8")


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
        self.slot = {"model": model, "batched": None, "active": 0, "last_used": 0.0,
                     "load_lock": threading.Lock()}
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
def state(_ws_module, monkeypatch, tmp_path):
    """Own STATE_FILE, own queue, own INBOX_DIR — no worker (the test reads the queue itself)."""
    ws = _ws_module
    path = tmp_path / "jobs_state.json"
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return SimpleNamespace(path=path, queue=q, inbox=tmp_path / "inbox", tmp=tmp_path)


@pytest.fixture
def worker(_ws_module, monkeypatch, tmp_path):
    """The real job_worker in a separate thread on its own queue."""
    ws = _ws_module
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    threading.Thread(target=ws.job_worker, args=(q,), daemon=True).start()  # forever on its own queue
    return SimpleNamespace(queue=q, path=tmp_path / "jobs_state.json", inbox=tmp_path / "inbox")


# ================================================================ 1. the stop endpoint

def test_stop_queued_job_is_stopped_immediately(state, _ws_module):
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1", status="queued", stage="ждёт")
    r = stop(ws, "q1")
    assert r["status"] == 200 and r["json"] == {"ok": True, "id": "q1", "was": "queued"}
    job = ws.JOBS["q1"]
    assert job["status"] == "stopped" and job["stage"] == "" and job["finished"]
    assert "stop_requested" not in job  # no flag needed for a queued job


def test_stop_queued_job_is_persisted_and_releases_waiter(state, _ws_module):
    ws = _ws_module
    ws.JOBS["q2"] = job_dict("q2", status="queued")
    ev = threading.Event()
    ws.JOB_EVENTS["q2"] = ev
    stop(ws, "q2")
    assert ev.is_set() and "q2" not in ws.JOB_EVENTS  # a ?wait=true waiter does not hang
    saved = read_state(state.path)["jobs"]
    assert [j["status"] for j in saved] == ["stopped"]


def test_stop_queued_twice_second_is_409(state, _ws_module):
    ws = _ws_module
    ws.JOBS["q3"] = job_dict("q3", status="queued")
    assert stop(ws, "q3")["status"] == 200
    r = stop(ws, "q3")
    assert r["status"] == 409 and ws.JOBS["q3"]["status"] == "stopped"


def test_stop_running_job_only_sets_flag(state, _ws_module):
    ws = _ws_module
    ws.JOBS["r1"] = job_dict("r1", status="running", progress=40)
    r = stop(ws, "r1")
    assert r["status"] == 200 and r["json"]["was"] == "running"
    job = ws.JOBS["r1"]
    assert job["status"] == "running"  # the worker stops, not the endpoint
    assert job["stop_requested"] is True and job["stage"] == "останавливаю…"
    assert job["progress"] == 40


def test_stop_running_twice_is_idempotent(state, _ws_module):
    ws = _ws_module
    ws.JOBS["r2"] = job_dict("r2", status="running")
    assert stop(ws, "r2")["status"] == 200
    assert stop(ws, "r2")["status"] == 200
    assert ws.JOBS["r2"]["stop_requested"] is True


def test_public_hides_stop_requested_flag(state, _ws_module):
    ws = _ws_module
    ws.JOBS["r3"] = job_dict("r3", status="running")
    stop(ws, "r3")
    got = asgi_call(ws, "GET", "/v1/jobs/r3")
    assert got["status"] == 200 and "stop_requested" not in got["json"]
    lst = asgi_call(ws, "GET", "/v1/jobs")
    assert lst["status"] == 200 and lst["json"]
    assert all("stop_requested" not in j for j in lst["json"])


@pytest.mark.parametrize("status", ["done", "error", "stopped"])
def test_stop_finished_or_stopped_job_is_409(state, _ws_module, status):
    ws = _ws_module
    ws.JOBS["f1"] = job_dict("f1", status=status)
    r = stop(ws, "f1")
    assert r["status"] == 409 and ws.JOBS["f1"]["status"] == status
    assert not state.path.exists()  # a refusal does not write state to disk


def test_stop_unknown_job_is_404(state, _ws_module):
    assert stop(_ws_module, "nope")["status"] == 404


# ================================================================ 2. the rerun endpoint

@pytest.mark.parametrize("status", ["queued", "running"])  # done — allowed (see test_summary_progress.py)
def test_rerun_wrong_status_is_409_and_queue_untouched(state, _ws_module, status):
    ws = _ws_module
    ws.JOBS["w1"] = job_dict("w1", status=status, error=None)
    r = asgi_call(ws, "POST", "/v1/jobs/w1/rerun")
    assert r["status"] == 409
    assert ws.JOBS["w1"]["status"] == status and drain(state.queue) == []


def test_rerun_unknown_job_is_404(state, _ws_module):
    assert asgi_call(_ws_module, "POST", "/v1/jobs/nope/rerun")["status"] == 404


def test_rerun_stopped_local_job_requeues_and_resets_state(state, _ws_module):
    ws = _ws_module
    ws.JOBS["s1"] = job_dict("s1", status="stopped", progress=35, stage="",
                             finished="2026-12-01T11:00:00", interrupts=2, reruns=None,
                             error=None, planned_outputs=None)
    r = rerun(ws, "s1")
    assert r["status"] == 200 and r["json"]["ok"] is True
    job = ws.JOBS["s1"]
    assert job["status"] == "queued" and job["progress"] == 0
    assert job["finished"] is None and job["interrupts"] == 0 and job["reruns"] == 1
    assert "stop_requested" not in job
    assert drain(state.queue) == ["s1"]
    assert read_state(state.path)["jobs"][0]["status"] == "queued"


def test_rerun_error_job_clears_error(state, _ws_module):
    ws = _ws_module
    ws.JOBS["e1"] = job_dict("e1", status="error", error="ffmpeg: boom", finished="x")
    r = rerun(ws, "e1")
    assert r["status"] == 200
    assert ws.JOBS["e1"]["error"] is None and ws.JOBS["e1"]["status"] == "queued"
    assert drain(state.queue) == ["e1"]


def test_rerun_counter_grows_across_cycles(state, _ws_module):
    ws = _ws_module
    ws.JOBS["c1"] = job_dict("c1", status="stopped", reruns=2)
    assert rerun(ws, "c1")["status"] == 200
    assert ws.JOBS["c1"]["reruns"] == 3
    ws.JOBS["c1"]["status"] = "stopped"  # stopped again
    assert rerun(ws, "c1")["status"] == 200
    assert ws.JOBS["c1"]["reruns"] == 4
    assert drain(state.queue) == ["c1", "c1"]


def test_rerun_keeps_url_progress_and_resume(state, _ws_module):
    """For a link the progress is per file; "run again" does not reset it or the resume state."""
    ws = _ws_module
    resume = {"done": ["x|1"], "files": {}, "stems": {}, "written": [], "used": [], "dur": 1.0, "shares": {}}
    ws.JOBS["u1"] = url_job_dict("u1", status="stopped", progress=50, resume=resume, items_done=1)
    r = rerun(ws, "u1")
    assert r["status"] == 200
    job = ws.JOBS["u1"]
    assert job["progress"] == 50 and job["resume"] == resume
    assert "resume" not in r["json"]["job"]  # no internal state in the response


def test_rerun_response_is_public_copy(state, _ws_module):
    ws = _ws_module
    ws.JOBS["p1"] = job_dict("p1", status="stopped", planned_outputs=["x"], stop_requested=True)
    r = rerun(ws, "p1")
    assert "planned_outputs" not in r["json"]["job"] and "stop_requested" not in r["json"]["job"]


def test_stop_then_rerun_via_endpoints_queues_once_per_rerun(state, _ws_module):
    ws = _ws_module
    ws.JOBS["sr"] = job_dict("sr", status="queued")
    stop(ws, "sr")
    assert rerun(ws, "sr")["status"] == 200
    assert rerun(ws, "sr")["status"] == 409  # already queued
    assert drain(state.queue) == ["sr"]


# ---------------------------------------------------------------- concurrency

def _hammer(n, fn):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return [f.result() for f in [ex.submit(fn) for _ in range(n)]]


def test_concurrent_rerun_of_same_stopped_job_requeues_once(state, _ws_module):
    ws = _ws_module
    ws.JOBS["cc1"] = job_dict("cc1", status="stopped")
    codes = _hammer(8, lambda: rerun(ws, "cc1")["status"])
    assert sorted(codes) == [200] + [409] * 7
    assert drain(state.queue) == ["cc1"]
    assert ws.JOBS["cc1"]["reruns"] == 1


def test_concurrent_stop_of_same_queued_job_stops_once(state, _ws_module):
    ws = _ws_module
    ws.JOBS["cc2"] = job_dict("cc2", status="queued")
    codes = _hammer(8, lambda: stop(ws, "cc2")["status"])
    assert sorted(codes) == [200] + [409] * 7
    assert ws.JOBS["cc2"]["status"] == "stopped"


def test_concurrent_stop_of_running_job_all_accepted(state, _ws_module):
    ws = _ws_module
    ws.JOBS["cc3"] = job_dict("cc3", status="running")
    codes = _hammer(6, lambda: stop(ws, "cc3")["status"])
    assert codes == [200] * 6 and ws.JOBS["cc3"]["stop_requested"] is True


# ================================================================ 3. transcription with should_stop

def test_stop_flag_helper_reads_live_value(_ws_module):
    job = job_dict("h1")
    check = _ws_module._stop_check(job)
    assert check() is False
    job["stop_requested"] = True
    assert check() is True


def test_decode_stops_before_start_without_calling_engine(_ws_module):
    eng = CountingEngine()
    with pytest.raises(_ws_module.JobStopped):
        _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", lambda: True)
    assert eng.calls == [] and eng.produced == 0


def test_decode_stops_mid_stream_after_current_segment(_ws_module):
    eng = CountingEngine(n=5)
    answers = iter([False, False, True])  # before the start, after segment 0, after segment 1
    with pytest.raises(_ws_module.JobStopped):
        _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", lambda: next(answers))
    assert eng.produced == 2  # the generator is not pulled further


def test_decode_without_stop_returns_all_segments(_ws_module):
    eng = CountingEngine(n=4)
    segs, info = _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", None)
    assert len(segs) == 4 and info is eng.info


def test_sequential_transcribe_stops_and_releases_slot(_ws_module, monkeypatch):
    ws = _ws_module
    model = CountingEngine(n=5)
    mgr = MgrFake(model)
    monkeypatch.setattr(models_mod, "manager", mgr)
    seen = {"n": 0}

    def stop_after_two():
        seen["n"] += 1
        return seen["n"] > 3  # 1st check — before loading the model, 2nd — before the start

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=False, should_stop=stop_after_two)
    assert model.produced == 2 and mgr.released == 1


def test_batched_stop_does_not_fall_back_to_sequential(_ws_module, monkeypatch):
    """JobStopped is not like running out of VRAM: batched mode is not rerun as sequential."""
    ws = _ws_module
    model = CountingEngine(n=5)
    pipe = CountingEngine(n=5)
    mgr = MgrFake(model)
    monkeypatch.setattr(models_mod, "manager", mgr)
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    seen = {"n": 0}

    def stop_after_one():
        seen["n"] += 1
        return seen["n"] > 2  # 1st check — before loading the model

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=stop_after_one)
    assert model.calls == []  # sequential mode did not run
    assert pipe.produced == 1 and mgr.released == 1


def test_batched_stop_before_start_skips_pipeline(_ws_module, monkeypatch):
    ws = _ws_module
    model = CountingEngine()
    pipe = CountingEngine()
    monkeypatch.setattr(models_mod, "manager", MgrFake(model))
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=lambda: True)
    assert pipe.calls == [] and model.calls == []


def test_oom_then_stop_during_sequential_retry_is_stop(_ws_module, monkeypatch):
    """Batched mode failed on memory → sequential mode, and the user pressed "Stop" right there."""
    ws = _ws_module

    class OomEngine(CountingEngine):
        def transcribe(self, audio, **kw):
            if "batch_size" in kw:
                raise RuntimeError("CUDA out of memory")
            return super().transcribe(audio, **kw)

    model = CountingEngine(n=5)
    pipe = OomEngine(n=5)
    monkeypatch.setattr(models_mod, "manager", MgrFake(model))
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    monkeypatch.setattr(transcribe_mod, "gc", SimpleNamespace(collect=lambda: 0))
    seen = {"n": 0}

    def stop_on_second_check():
        seen["n"] += 1
        return seen["n"] >= 2  # 1st check — before batched mode, 2nd — before sequential

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=stop_on_second_check)
    assert model.calls == []  # sequential mode did not start: the stop came before it


# ================================================================ 4. retry pauses

def test_retry_pause_steps_and_total(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    retries.retry_pause({"id": "p"}, 2.5)
    assert t.sleeps == [1.0, 1.0, 0.5]


def test_retry_pause_zero_delay_does_not_sleep(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    retries.retry_pause({"id": "p"}, 0)
    assert t.sleeps == []


def test_retry_pause_with_stop_already_set_raises_without_sleep(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause({"id": "p", "stop_requested": True}, 30)
    assert t.sleeps == []


def test_retry_pause_stop_during_wait_ends_within_one_step(_ws_module, monkeypatch):
    ws = _ws_module
    job = {"id": "p2", "stop_requested": False}

    def on_sleep(n):
        if n == 2:
            job["stop_requested"] = True

    t = TimeStub(on_sleep)
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause(job, 30)
    assert t.sleeps == [1.0, 1.0]  # not 30 s


def test_retry_pause_stop_on_last_step_still_raises(_ws_module, monkeypatch):
    ws = _ws_module
    job = {"id": "p3", "stop_requested": False}
    t = TimeStub(lambda n: job.__setitem__("stop_requested", True))
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause(job, 1.0)


# ---------------------------------------------------------------- link: retries and stop

class UrlFake:
    """Link stub: file list, download, transcription with a way to stop at a step."""

    ITEMS = [
        {"rel": "Курс/01 Вступление.mp3", "url": "https://x.example/1", "title": "Вступление", "id": "1"},
        {"rel": "Курс/02 Модели.mp3", "url": "https://x.example/2", "title": "Модели", "id": "2"},
        {"rel": "Курс/03 Итоги.m4a", "url": "https://x.example/3", "title": "Итоги", "id": "3"},
        {"rel": "Курс/04 Вопросы.mp3", "url": "https://x.example/4", "title": "Вопросы", "id": "4"},
    ]

    def __init__(self):
        self.transcribed = []
        self.downloads = []
        self.fail_download = {}   # rel -> list of exceptions (one per attempt)
        self.on_transcribe = None  # callable(rel), called after a file is transcribed
        self.listing_error = None  # the exception the listing raises (once)


@pytest.fixture
def url_fake(state, _ws_module, monkeypatch):
    ws = _ws_module
    f = UrlFake()

    def list_url_items(url):
        if f.listing_error is not None:
            err, f.listing_error = f.listing_error, None
            raise err
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    def item_audio(item):
        f.downloads.append(item["rel"])
        errs = f.fail_download.get(item["rel"])
        if errs:
            raise errs.pop(0)
        return AUDIO

    def transcribe(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
                   temperature=None, progress=None, label="", hotwords=None, batched=False, should_stop=None):
        rel = next(i["rel"] for i in UrlFake.ITEMS if label.endswith(i["rel"]))
        if should_stop and should_stop():
            raise ws.JobStopped()
        f.transcribed.append(rel)
        if progress:
            progress(50)
        if f.on_transcribe:
            f.on_transcribe(rel)
        segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
                SimpleNamespace(start=2.0, end=4.0, text="hello world")]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    monkeypatch.setattr(config, "INBOX_DIR", str(state.inbox))
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30.0)
    return f


def test_url_retry_stop_during_download_retry_ends_job_as_stopped(url_fake, _ws_module, monkeypatch):
    """Lost connection during a download: the pause is interrupted by the stop, the file is not marked as an error."""
    ws = _ws_module
    job = url_dict_live(ws, "ur1")
    url_fake.fail_download[UrlFake.ITEMS[0]["rel"]] = [ConnectionError("reset by peer")] * 5

    def on_sleep(n):
        if n == 2:
            job["stop_requested"] = True

    t = TimeStub(on_sleep)
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert url_fake.downloads == [UrlFake.ITEMS[0]["rel"]]  # no retry happened
    assert t.sleeps == [1.0, 1.0]
    assert job.get("errors") == []


def test_url_listing_retry_stop_raises_job_stopped(url_fake, _ws_module, monkeypatch):
    ws = _ws_module
    job = url_dict_live(ws, "ur2")
    url_fake.listing_error = ConnectionError("reset by peer")

    def on_sleep(n):
        job["stop_requested"] = True

    monkeypatch.setattr(retries, "time", TimeStub(on_sleep))
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert url_fake.downloads == [] and url_fake.transcribed == []


def test_url_item_error_while_stopping_is_stop_not_item_error(url_fake, _ws_module, monkeypatch):
    """A file error (not network) at a moment when "Stop" was already pressed is a stop."""
    ws = _ws_module
    job = url_dict_live(ws, "ur3")
    rel = UrlFake.ITEMS[1]["rel"]

    def boom(item):
        if item["rel"] == rel:
            job["stop_requested"] = True
            raise RuntimeError("ffmpeg: broken pipe on stop")
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", boom)
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert job.get("errors") == []
    assert url_fake.transcribed == [UrlFake.ITEMS[0]["rel"]]


def test_url_item_error_without_stop_is_recorded_and_job_goes_on(url_fake, _ws_module):
    ws = _ws_module
    job = url_dict_live(ws, "ur4")
    url_fake.fail_download[UrlFake.ITEMS[1]["rel"]] = [ValueError("битый файл")]
    url_job.run_url_job(job)
    assert job["status"] == "done"
    assert any("битый файл" in e for e in job["errors"])
    assert len(url_fake.transcribed) == 3


def url_dict_live(ws, jid, **kw):
    job = url_job_dict(jid, **kw)
    ws.JOBS[jid] = job
    return job


# ================================================================ 5. worker: stop and rerun

def _wait_status(wait_for, ws, jid, status, timeout=5.0):
    wait_for(lambda: ws.JOBS[jid]["status"] == status, timeout=timeout,
             msg=f"{jid} -> {status} (сейчас {ws.JOBS[jid]['status']})")


def test_worker_skips_job_stopped_while_queued(worker, _ws_module, monkeypatch, wait_for):
    """A job stopped while queued does not start, and the next one in the queue does."""
    ws = _ws_module
    gate = threading.Event()
    ran = []

    def fake_run(job):
        if job["id"] == "blocker":
            gate.wait(5)
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["blocker"] = job_dict("blocker", status="queued")
    ws.JOBS["target"] = job_dict("target", status="queued")
    ws.JOBS["after"] = job_dict("after", status="queued")
    for jid in ("blocker", "target", "after"):
        worker.queue.put(jid)
    _wait_status(wait_for, ws, "blocker", "running")
    assert stop(ws, "target")["status"] == 200
    gate.set()
    _wait_status(wait_for, ws, "after", "done")
    assert ran == ["blocker", "after"]
    assert ws.JOBS["target"]["status"] == "stopped"


def test_duplicate_queue_entry_runs_job_only_once(worker, _ws_module, monkeypatch, wait_for):
    ws = _ws_module
    ran = []

    def fake_run(job):
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["dup"] = job_dict("dup", status="queued")
    ws.JOBS["sentinel"] = job_dict("sentinel", status="queued")
    worker.queue.put("dup")
    worker.queue.put("dup")
    worker.queue.put("sentinel")
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ran == ["dup", "sentinel"]


def test_stop_then_rerun_leaves_stale_entry_but_runs_once(worker, _ws_module, monkeypatch, wait_for):
    """Stopped while queued (the queue entry stayed), run again (a second entry): one start."""
    ws = _ws_module
    gate = threading.Event()
    ran = []

    def fake_run(job):
        if job["id"] == "blocker":
            gate.wait(5)
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["blocker"] = job_dict("blocker", status="queued")
    ws.JOBS["x"] = job_dict("x", status="queued")
    ws.JOBS["sentinel"] = job_dict("sentinel", status="queued")
    worker.queue.put("blocker")
    worker.queue.put("x")
    _wait_status(wait_for, ws, "blocker", "running")
    assert stop(ws, "x")["status"] == 200
    assert rerun(ws, "x")["status"] == 200
    worker.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ran == ["blocker", "x", "sentinel"]


def test_running_local_job_stopped_mid_transcription_by_endpoint(worker, _ws_module, monkeypatch,
                                                                  tmp_path, wait_for):
    ws = _ws_module
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    out = tmp_path / "out"
    unloads = {}
    eng = CountingEngine(n=5, on_yield=lambda i: stop(ws, "loc") if i == 1 else None)
    mgr = MgrFake(eng)
    monkeypatch.setattr(models_mod, "manager", mgr)
    ws.JOBS["loc"] = job_dict("loc", path=str(tmp_path / "lec.mp3"), output_dir=str(out), status="queued")
    worker.queue.put("loc")
    _wait_status(wait_for, ws, "loc", "stopped")
    job = ws.JOBS["loc"]
    assert eng.produced <= 3  # stop before the fifth segment
    assert mgr.unloads == 1 and mgr.released == 1  # the model is unloaded from VRAM
    assert not out.exists() or not any(out.iterdir())  # no results
    assert job["stage"] == "" and job["progress"] < 100
    assert "stop_requested" not in job and "planned_outputs" not in job


def test_stopped_local_job_can_be_rerun_and_completes(worker, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    out = tmp_path / "out"
    first = {"done": False}

    def on_yield(i):
        if not first["done"] and i == 1:
            first["done"] = True
            stop(ws, "re1")

    eng = CountingEngine(n=3, on_yield=on_yield)
    mgr = MgrFake(eng)
    monkeypatch.setattr(models_mod, "manager", mgr)
    ws.JOBS["re1"] = job_dict("re1", path=str(tmp_path / "lec.mp3"), output_dir=str(out), status="queued")
    worker.queue.put("re1")
    _wait_status(wait_for, ws, "re1", "stopped")
    assert rerun(ws, "re1")["status"] == 200
    _wait_status(wait_for, ws, "re1", "done")
    job = ws.JOBS["re1"]
    assert job["reruns"] == 1 and job["progress"] == 100
    assert sorted(Path(p).name for p in job["outputs"]) == ["lec.md", "lec.srt"]
    assert mgr.unloads == 1  # after the stop; after a successful run there is no unload


def test_url_job_stopped_then_rerun_continues_from_next_file(worker, _ws_module, monkeypatch, wait_for):
    """Stopped after the second file → "Run again" goes from the third, in the same folder,
    the zip holds all files."""
    ws = _ws_module
    run = {"first": True}
    seen_transcribed = []

    def list_items(url):
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    def item_audio(item):
        return AUDIO

    def transcribe(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
                   temperature=None, progress=None, label="", hotwords=None, batched=False, should_stop=None):
        rel = next(i["rel"] for i in UrlFake.ITEMS if label.endswith(i["rel"]))
        if should_stop and should_stop():
            raise ws.JobStopped()
        seen_transcribed.append(rel)
        if run["first"] and rel == UrlFake.ITEMS[1]["rel"]:
            run["first"] = False
            stop(ws, "zip1")
        segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
                SimpleNamespace(start=2.0, end=4.0, text="hello world")]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    ws.JOBS["zip1"] = url_job_dict("zip1", status="queued")
    worker.queue.put("zip1")
    _wait_status(wait_for, ws, "zip1", "stopped")
    first_dir = ws.JOBS["zip1"]["output_dir"]
    assert ws.JOBS["zip1"]["items_done"] == 2
    assert rerun(ws, "zip1")["status"] == 200
    _wait_status(wait_for, ws, "zip1", "done")
    job = ws.JOBS["zip1"]
    assert seen_transcribed == [i["rel"] for i in UrlFake.ITEMS]  # no repeats, in order
    assert job["output_dir"] == first_dir
    assert job["items_done"] == 4
    zips = [Path(p) for p in job["outputs"]]
    assert len(zips) == 1 and zips[0].suffix == ".zip"
    with zipfile.ZipFile(zips[0]) as z:
        names = sorted(z.namelist())
    assert len(names) == 8  # 4 files × (md, srt)
    assert all(n.startswith("Курс/") for n in names)
    assert "Курс/01 Вступление.md" in names and "Курс/04 Вопросы.srt" in names


def test_url_rerun_stopped_before_first_file_reuses_folder(worker, _ws_module, monkeypatch, wait_for):
    """Stopped before the first file: the folder is already created. "Run again" must write into the same folder
    (as on a service restart), not create a second one with a time suffix."""
    ws = _ws_module
    stopped_once = {"v": False}

    def list_items(url):
        if not stopped_once["v"]:
            stopped_once["v"] = True
            stop(ws, "early")  # stop while getting the list — before the first file
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    monkeypatch.setattr(url_job, "list_url_items", list_items)
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", lambda *a, **kw: (
        [SimpleNamespace(start=0.0, end=2.0, text="x")], SimpleNamespace(duration=2.0, language="ru")))
    ws.JOBS["early"] = url_job_dict("early", status="queued")
    worker.queue.put("early")
    _wait_status(wait_for, ws, "early", "stopped")
    first_dir = ws.JOBS["early"]["output_dir"]
    assert first_dir  # the folder is already assigned
    rerun(ws, "early")
    _wait_status(wait_for, ws, "early", "done")
    assert ws.JOBS["early"]["output_dir"] == first_dir


# ================================================================ 6. restore from disk

def test_restore_stopped_job_stays_stopped_and_not_queued(state, _ws_module):
    ws = _ws_module
    resume = {"done": ["a|1"], "files": {}, "stems": {}, "written": [], "used": [], "dur": 0.0, "shares": {}}
    write_state(state.path, [url_job_dict("rs1", status="stopped", resume=resume, items_done=1,
                                          finished="2026-12-01T11:00:00")])
    assert ws.restore_jobs() == 0
    assert state.queue.empty()
    job = ws.JOBS["rs1"]
    assert job["status"] == "stopped" and job["resume"] == resume


def test_restore_running_with_stop_requested_becomes_stopped(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("rr1", status="running", stop_requested=True, resumed=0,
                                      planned_outputs=["C:\\x\\a.md"], stage="останавливаю…")])
    assert ws.restore_jobs() == 0  # not resumed
    job = ws.JOBS["rr1"]
    assert job["status"] == "stopped" and job["stage"] == ""
    assert job["resumed"] == 0  # this is not an "interruption", the counter does not grow
    assert "stop_requested" not in job and "planned_outputs" not in job
    assert state.queue.empty()
    assert "stop_requested" not in read_state(state.path)["jobs"][0]


def test_restore_running_without_stop_still_resumes(state, _ws_module):
    """Control: a plain interrupted job is still resumed."""
    ws = _ws_module
    write_state(state.path, [job_dict("rr2", status="running", resumed=0)])
    assert ws.restore_jobs() == 1
    assert ws.JOBS["rr2"]["status"] == "queued" and ws.JOBS["rr2"]["resumed"] == 1
    assert drain(state.queue) == ["rr2"]


def test_restore_then_rerun_stopped_job_queues_it(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("rr3", status="stopped", progress=30)])
    ws.restore_jobs()
    r = rerun(ws, "rr3")
    assert r["status"] == 200 and ws.JOBS["rr3"]["status"] == "queued"
    assert drain(state.queue) == ["rr3"]


def test_stop_persisted_then_restart_keeps_stopped(state, _ws_module):
    """A job was stopped, the service restarted: the stopped job stays stopped and does not start by itself."""
    ws = _ws_module
    ws.JOBS["ps1"] = job_dict("ps1", status="queued")
    stop(ws, "ps1")
    ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    assert ws.JOBS["ps1"]["status"] == "stopped"
    assert state.queue.empty()


def test_url_stopped_resume_state_survives_restart_and_rerun_continues(url_fake, state, _ws_module):
    """Stop after the first file → service restart → "Run again" continues from the second."""
    ws = _ws_module
    job = url_dict_live(ws, "rst")
    url_fake.on_transcribe = lambda rel: job.__setitem__("stop_requested", True) \
        if rel == UrlFake.ITEMS[0]["rel"] else None
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    # as in the worker: status "stopped", the resume state stays, then a save
    job.update(status="stopped", stage="")
    job.pop("stop_requested", None)
    store.save_jobs()
    ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    job = ws.JOBS["rst"]
    assert job["status"] == "stopped" and job["resume"]["done"]
    assert rerun(ws, "rst")["status"] == 200
    assert drain(state.queue) == ["rst"]
    url_fake.on_transcribe = None
    url_job.run_url_job(job)
    assert url_fake.transcribed == [i["rel"] for i in UrlFake.ITEMS]  # the first is not transcribed again
    assert job["items_done"] == 4


# ================================================================ 7. page (JS) — strings

def test_page_wires_stop_and_rerun_endpoints(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '"/v1/jobs/"+id+"/"+act' in page
    assert "jobAct('\"+id+\"','stop')" in page
    assert "jobAct('\"+id+\"','rerun')" in page


# ================================================================ 8. "Stop all" (stop-all)

STOP_ALL = "/v1/jobs/stop-all"


class CountMgr(MgrFake):
    """MgrFake that counts loads (acquire) and unload calls; unload returns the list of unloaded models."""

    def __init__(self, model=None, unload_result=("large-v3",)):
        super().__init__(model)
        self.acquired = []
        self._unload_result = list(unload_result)

    def acquire(self, name):
        self.acquired.append(name)
        return super().acquire(name)

    def unload(self, *a, **kw):
        self.unloads += 1
        return list(self._unload_result)


def _use_mgr(monkeypatch, ws, model=None, unload_result=("large-v3",)):
    m = CountMgr(model, unload_result)
    monkeypatch.setattr(models_mod, "manager", m)
    return m


def _call(ws, method, path, json_body=None, authorization=None):
    """A request to the ASGI app without a server; an Authorization header may be passed."""
    body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
    if authorization is not None:
        headers.append((b"authorization", authorization.encode("latin-1")))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": b"", "headers": headers, "client": ("127.0.0.1", 5555),
             "server": ("testserver", 80)}
    pending = [{"type": "http.request", "body": body, "more_body": False}]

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


def stop_all(ws, authorization=None):
    return _call(ws, "POST", STOP_ALL, authorization=authorization)


def gate_engine(n=5):
    """CountingEngine: on segment 1 it signals reached and waits for gate — the job "runs" until the test releases it."""
    reached, gate = threading.Event(), threading.Event()

    def on_yield(i):
        if i == 1:
            reached.set()
            gate.wait(5)

    return CountingEngine(n=n, on_yield=on_yield), reached, gate


def _local(tmp, jid, status="queued", **kw):
    return job_dict(jid, path=str(tmp / f"{jid}.mp3"), output_dir=str(tmp / "out" / jid),
                    status=status, **kw)


def _sentinel_runner(monkeypatch, ws):
    """End-of-queue marker: the 'sentinel' job is done at once; the others run the real run_local_job."""
    def run(job):
        if job["id"] == "sentinel":
            job.update(status="done", progress=100)
            return
        ORIG_RUN_LOCAL(job)

    monkeypatch.setattr(runners, "run_local_job", run)


# ---------------- empty queue, queue only, no reload

def test_stop_all_empty_returns_ok_with_empty_lists(state, _ws_module, monkeypatch):
    m = _use_mgr(monkeypatch, _ws_module, unload_result=[])
    r = stop_all(_ws_module)
    assert r["status"] == 200
    assert r["json"] == {"ok": True, "stopped": [], "stopping": [], "unloaded": []}
    assert m.unloads == 1 and m.acquired == []  # nothing was running: unload at once


def test_stop_all_only_queued_stops_each_and_unloads_immediately(state, _ws_module, monkeypatch):
    ws = _ws_module
    m = _use_mgr(monkeypatch, ws)
    for jid in ("q1", "q2", "q3"):
        ws.JOBS[jid] = job_dict(jid, status="queued")
    r = stop_all(ws)
    assert r["status"] == 200
    assert sorted(r["json"]["stopped"]) == ["q1", "q2", "q3"]
    assert r["json"]["stopping"] == [] and r["json"]["unloaded"] == ["large-v3"]
    assert m.unloads == 1 and m.acquired == []
    for jid in ("q1", "q2", "q3"):
        j = ws.JOBS[jid]
        assert j["status"] == "stopped" and j["stage"] == "" and j["finished"]
        assert "stop_requested" not in j


def test_stop_all_running_and_queued_queued_never_start(worker, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    _sentinel_runner(monkeypatch, ws)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    for jid in ("q1", "q2", "q3"):
        ws.JOBS[jid] = _local(tmp_path, jid)
    for jid in ("run1", "q1", "q2", "q3"):
        worker.queue.put(jid)
    assert reached.wait(5)

    r = stop_all(ws)
    assert r["status"] == 200
    assert r["json"]["stopping"] == ["run1"] and sorted(r["json"]["stopped"]) == ["q1", "q2", "q3"]
    assert r["json"]["unloaded"] == []  # the running job unloads the model itself when it stops
    assert m.unloads == 0  # the model is not touched until the running job stops
    # the marker goes in AFTER stop-all: it must start, the dead entries q1..q3 must not
    ws.JOBS["sentinel"] = job_dict("sentinel", status="queued")
    worker.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    _wait_status(wait_for, ws, "sentinel", "done")  # the queue reached its end: all "dead" entries were read

    for jid in ("q1", "q2", "q3"):
        assert ws.JOBS[jid]["status"] == "stopped" and ws.JOBS[jid]["started"] is None
    assert m.acquired == ["large-v3"] and len(eng.calls) == 1  # the model was loaded once — for run1
    assert m.unloads == 1  # exactly one unload — from the worker after the stop
    assert "stop_requested" not in ws.JOBS["run1"]


def test_stop_all_running_twice_is_idempotent_and_unloads_once(worker, _ws_module, monkeypatch, tmp_path,
                                                               wait_for):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    worker.queue.put("run1")
    assert reached.wait(5)
    for _ in range(2):
        r = stop_all(ws)
        assert r["status"] == 200
        assert r["json"]["stopping"] == ["run1"] and r["json"]["stopped"] == []
        assert r["json"]["unloaded"] == []
    assert m.unloads == 0
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    wait_for(lambda: m.unloads == 1, msg="воркер выгрузил модель")
    assert m.unloads == 1


def test_stop_all_done_error_stopped_jobs_untouched(state, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["d"] = job_dict("d", status="done", progress=100, finished="2026-12-01T11:00:00",
                            outputs=["C:\\out\\d.md"])
    ws.JOBS["e"] = job_dict("e", status="error", error="boom", finished="2026-12-01T11:05:00")
    ws.JOBS["s"] = job_dict("s", status="stopped", progress=30, finished="2026-12-01T11:10:00")
    ws.JOBS["q"] = job_dict("q", status="queued")
    before = {k: copy.deepcopy(ws.JOBS[k]) for k in ("d", "e", "s")}
    r = stop_all(ws)
    assert r["json"]["stopped"] == ["q"] and r["json"]["stopping"] == []
    for k, snap in before.items():
        assert ws.JOBS[k] == snap


def test_stop_all_is_saved_to_state_file(state, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["q1"] = job_dict("q1", status="queued")
    ws.JOBS["d1"] = job_dict("d1", status="done", finished="2026-12-01T11:00:00")
    assert stop_all(ws)["status"] == 200
    saved = {j["id"]: j for j in read_state(state.path)["jobs"]}
    assert saved["q1"]["status"] == "stopped" and saved["q1"]["finished"]
    assert saved["d1"]["status"] == "done"


def test_stop_all_running_then_restart_restores_stopped_and_queues_nothing(state, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["r1"] = job_dict("r1", status="running", progress=40, started="2026-12-01T10:30:00")
    ws.JOBS["q1"] = job_dict("q1", status="queued")
    r = stop_all(ws)
    assert r["json"]["stopping"] == ["r1"] and r["json"]["stopped"] == ["q1"]
    saved = {j["id"]: j for j in read_state(state.path)["jobs"]}
    assert saved["r1"]["status"] == "running" and saved["r1"]["stop_requested"] is True
    assert saved["q1"]["status"] == "stopped"
    # restart before the running job managed to stop: do not resume it, the queue is empty
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    assert ws.JOBS["r1"]["status"] == "stopped" and ws.JOBS["q1"]["status"] == "stopped"
    assert state.queue.empty()


def test_stop_all_requires_api_key_when_set(state, _ws_module, monkeypatch):
    ws = _ws_module
    m = _use_mgr(monkeypatch, ws)
    monkeypatch.setattr(config, "API_KEY", "secret")
    ws.JOBS["q1"] = job_dict("q1", status="queued")
    assert stop_all(ws)["status"] == 401
    assert stop_all(ws, authorization="Bearer wrong")["status"] == 401
    assert stop_all(ws, authorization="secret")["status"] == 401  # no Bearer word
    assert ws.JOBS["q1"]["status"] == "queued" and m.unloads == 0  # a refusal changes neither the queue nor the model
    r = stop_all(ws, authorization="Bearer secret")
    assert r["status"] == 200 and r["json"]["stopped"] == ["q1"] and m.unloads == 1


def test_stop_all_job_added_after_is_not_stopped(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    assert stop_all(ws)["json"]["stopped"] == []
    f = tmp_path / "late.mp3"
    f.write_bytes(b"x")
    r = _call(ws, "POST", "/v1/local/transcribe", json_body={"path": str(f)})
    assert r["status"] == 200
    assert r["json"]["jobs"][0]["status"] == "queued"


def test_stop_all_running_then_rerun_completes(worker, _ws_module, monkeypatch, tmp_path, wait_for):
    """After "Stop all" both the queued and the running job can be run again ("Run again")."""
    ws = _ws_module
    eng, reached, gate = gate_engine(n=5)
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    ws.JOBS["q1"] = _local(tmp_path, "q1")
    worker.queue.put("run1")
    worker.queue.put("q1")
    assert reached.wait(5)
    assert stop_all(ws)["json"]["stopped"] == ["q1"]
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    assert rerun(ws, "q1")["status"] == 200
    _wait_status(wait_for, ws, "q1", "done")
    assert rerun(ws, "run1")["status"] == 200
    _wait_status(wait_for, ws, "run1", "done")
    assert ws.JOBS["run1"]["outputs"] and ws.JOBS["q1"]["outputs"]
    assert len(m.acquired) == 3  # run1, q1, run1 again
    assert m.unloads == 1  # an unload only after the first stop


def test_stop_all_releases_wait_true_clients_queued_and_running(worker, _ws_module, monkeypatch, tmp_path,
                                                                wait_for):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    (tmp_path / "run1.mp3").write_bytes(b"x")
    (tmp_path / "q1.mp3").write_bytes(b"x")
    results = {}

    def call(name, f):
        results[name] = _call(ws, "POST", "/v1/local/transcribe", json_body={"path": str(f), "wait": True})

    t_run = threading.Thread(target=call, args=("run", tmp_path / "run1.mp3"), daemon=True)
    t_run.start()
    wait_for(lambda: any(j["path"].endswith("run1.mp3") for j in ws.JOBS.values()), msg="run1 в очереди")
    assert reached.wait(5)  # run1 is already running
    t_q = threading.Thread(target=call, args=("queued", tmp_path / "q1.mp3"), daemon=True)
    t_q.start()
    wait_for(lambda: any(j["path"].endswith("q1.mp3") for j in ws.JOBS.values()), msg="q1 в очереди")
    run_id = next(j["id"] for j in ws.JOBS.values() if j["path"].endswith("run1.mp3"))
    q_id = next(j["id"] for j in ws.JOBS.values() if j["path"].endswith("q1.mp3"))

    r = stop_all(ws)
    assert r["json"]["stopped"] == [q_id] and r["json"]["stopping"] == [run_id]
    t_q.join(5)
    assert not t_q.is_alive(), "клиент с wait=true для задачи в очереди не отпущен"
    assert results["queued"]["json"]["jobs"][0]["status"] == "stopped"
    assert t_run.is_alive()  # the running job is still stopping — its client waits
    gate.set()
    t_run.join(5)
    assert not t_run.is_alive(), "клиент с wait=true для идущей задачи не отпущен"
    assert results["run"]["json"]["jobs"][0]["status"] == "stopped"


def test_stop_all_concurrent_calls_stop_each_queued_job_once(state, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ids = [f"c{i}" for i in range(8)]
    for jid in ids:
        ws.JOBS[jid] = job_dict(jid, status="queued")
    results = _hammer(6, lambda: stop_all(ws))
    assert all(r["status"] == 200 for r in results)
    stopped = [jid for r in results for jid in r["json"]["stopped"]]
    assert sorted(stopped) == sorted(ids)  # no job is lost or counted twice
    assert all(ws.JOBS[j]["status"] == "stopped" for j in ids)


# ---------------- BUG: the model is not unloaded if the running job managed to reach the end

def test_stop_all_on_last_segment_still_unloads_model(worker, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    reached, gate = threading.Event(), threading.Event()

    def on_yield(i):
        if i == 4:  # the last of five segments
            reached.set()
            gate.wait(5)

    eng = CountingEngine(n=5, on_yield=on_yield)
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    _sentinel_runner(monkeypatch, ws)
    ws.JOBS["last"] = _local(tmp_path, "last")
    worker.queue.put("last")
    assert reached.wait(5)
    assert stop_all(ws)["json"]["stopping"] == ["last"]
    ws.JOBS["sentinel"] = job_dict("sentinel", status="queued")
    worker.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ws.JOBS["last"]["status"] == "done"  # the job reached the end
    assert m.unloads == 1  # expected: a stop was requested, the model must go


# ---------------- authorization, concurrency, page

def _node_body(ws):
    s = ws.WEB_PAGE
    script = s[s.index("<script>") + len("<script>"): s.index("</script>")]
    return script[: script.index("poll(); setInterval(poll,4000);")]


NODE = shutil.which("node")

SB_RUNNER = r"""
const fs = require('fs');
// страница по умолчанию английская; эти проверки — на русских подписях
globalThis.localStorage = { getItem: (k) => (k === 'whisperLang' ? 'ru' : null), setItem() {} };
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
function makeEl() {
  const el = { title: '', textContent: '', value: '', innerHTML: '', disabled: false, onclick: null, _cls: {} };
  el.classList = {
    toggle(n, f) { const v = f === undefined ? !el._cls[n] : !!f; el._cls[n] = v; return v; },
    contains(n) { return !!el._cls[n]; }, add(n) { el._cls[n] = true; }, remove(n) { el._cls[n] = false; },
  };
  return el;
}
function makeEnv(mode) {
  const els = {};
  const $ = (id) => (els[id] || (els[id] = makeEl()));
  const document = { title: 'Whisper', getElementById: $, querySelector: () => makeEl(),
                     createElement: () => makeEl(), addEventListener() {} };
  const calls = [], alerts = [];
  const fetch = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || 'GET', headers: opts.headers || {} });
    if (url === '/v1/jobs') {
      if (mode.poll === 'throw') throw new Error('network down');
      return { ok: true, status: 200, json: async () => mode.jobs || [], text: async () => '' };
    }
    if (mode.stop === 'throw') throw new Error('network down');
    if (mode.stop === 'ok') return { ok: true, status: 200, json: async () => ({ ok: true }), text: async () => '' };
    return { ok: false, status: 401, json: async () => ({}), text: async () => 'Invalid API key' };
  };
  const alert = (m) => alerts.push(m);
  return { els, $, document, fetch, calls, alerts, alert };
}
function build(env) {
  return new Function('document', 'fetch', 'setInterval', 'alert', input.body + '\nreturn { live, poll, $ };')(
    env.document, env.fetch, () => 0, env.alert);
}
const out = { live: [], click: [] };
(async () => {
  for (const c of input.live) {
    const env = makeEnv({});
    const api = build(env);
    const seq = [];
    for (const jobs of c.sequence) { api.live(jobs); seq.push(api.$('stopall').disabled); }
    out.live.push(seq);
  }
  for (const c of input.click) {
    const env = makeEnv(c.mode);
    const api = build(env);
    api.$('key').value = c.key || '';
    const p = api.$('stopall').onclick();
    const sync = api.$('stopall').disabled;
    await p;
    await new Promise((r) => setTimeout(r, 20));  // poll() не ждётся в onclick — дать ему завершиться
    out.click.push({ sync, calls: env.calls, alerts: env.alerts, after: api.$('stopall').disabled });
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def _sb_run(payload):
    res = subprocess.run([NODE, "-e", SB_RUNNER], input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         capture_output=True, timeout=60)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


def _pj(status, **kw):
    base = {"kind": "local", "status": status, "progress": 10, "stage": "", "path": "C:\\media\\a.mp3",
            "items_total": None, "items_done": 0, "errors": [], "title": None}
    base.update(kw)
    return base


def test_page_has_stopall_button_next_to_go(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '<button id="stopall" class="stopall" disabled' in page
    assert "■ Остановить все" in page
    assert page.index('id="go"') < page.index('id="stopall"') < page.index('id="up"')
    assert "button.stopall{" in page


def test_page_stopall_posts_to_endpoint_with_hdr_then_polls(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '$("stopall").onclick=async()=>{' in page
    assert 'fetch("/v1/jobs/stop-all",{method:"POST",headers:hdr()})' in page
    assert 'alert(t("err")+" "+r.status+": "+await r.text())' in page
    assert 'alert(t("netErr"))' in page


@pytest.fixture
def node_required():
    if not NODE:
        pytest.skip("node не найден: JS-проверки кнопки пропущены")


@pytest.mark.usefixtures("node_required")
def test_live_toggles_stopall_button(_ws_module):
    seqs = [
        [[], [_pj("running")], [], [_pj("queued"), _pj("queued")], [_pj("done"), _pj("error"), _pj("stopped")],
         [_pj("running"), _pj("queued")], [_pj("removed")]],
        [[_pj("queued")], [_pj("running", stage="останавливаю…")]],
    ]
    res = _sb_run({"body": _node_body(_ws_module), "live": [{"sequence": s} for s in seqs], "click": []})
    assert res["live"] == [[True, False, True, False, True, False, True],
                           [False, False]]


@pytest.mark.usefixtures("node_required")
def test_stopall_click_disables_posts_and_repolls(_ws_module):
    body = _node_body(_ws_module)
    cases = [
        {"mode": {"stop": "ok", "poll": "ok", "jobs": []}, "key": ""},
        {"mode": {"stop": "ok", "poll": "ok", "jobs": [_pj("running", stage="останавливаю…")]}, "key": "abc"},
        {"mode": {"stop": "401", "poll": "ok", "jobs": [_pj("queued")]}, "key": ""},
        {"mode": {"stop": "throw", "poll": "throw"}, "key": ""},
    ]
    res = _sb_run({"body": body, "live": [], "click": cases})["click"]
    ok, with_key, unauth, net = res
    # right after the click the button is disabled, POST goes to stop-all with the hdr() headers
    assert ok["sync"] is True
    assert ok["calls"][0] == {"url": "/v1/jobs/stop-all", "method": "POST", "headers": {}}
    assert ok["calls"][1]["url"] == "/v1/jobs"  # then poll
    assert ok["alerts"] == [] and ok["after"] is True  # no jobs — the button stays disabled
    assert with_key["calls"][0]["headers"] == {"Authorization": "Bearer abc"}
    assert with_key["calls"][1]["headers"] == {"Authorization": "Bearer abc"}
    assert with_key["after"] is False  # the job is still "stopping" — the button is available again
    assert unauth["alerts"] == ["Ошибка 401: Invalid API key"]
    assert unauth["after"] is False  # poll saw the queue
    assert net["alerts"] == ["Ошибка сети"]


@pytest.mark.usefixtures("node_required")
def test_stopall_whitespace_key_sends_no_auth_header(_ws_module):
    cases = [{"mode": {"stop": "ok", "poll": "ok", "jobs": []}, "key": "  "}]
    res = _sb_run({"body": _node_body(_ws_module), "live": [], "click": cases})["click"][0]
    assert res["calls"][0]["headers"] == {}  # spaces in the key field are the same as empty
