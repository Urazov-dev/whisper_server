"""Batched mode, the queue on disk (STATE_FILE), resuming jobs after a restart
and the "batched" button/tag on the web page.

Offline: the Whisper model, network and yt-dlp are stubs. TestClient is unavailable here (no httpx),
so HTTP routes are called directly through the ASGI app (the asgi_call helper)."""
import asyncio
import json
import os
import shutil
import subprocess
import threading
import queue
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from app.transcription import models as models_mod, transcribe as transcribe_mod
from fastapi import HTTPException

import importlib
from datetime import datetime, timedelta
from app import config
from app.transcription import audio as audio_mod
from app.jobs import retries, runners, url_job
from app.jobs import state_file, store

# Originals are taken at module import (before the conftest autouse fixture that replaces the worker with a stub).
_WS = importlib.import_module("server_facade")
ORIG_RUN_LOCAL = runners.run_local_job
ORIG_RUN_URL = url_job.run_url_job

NODE = shutil.which("node")


class Crash(BaseException):
    """Simulates a power loss / KeyboardInterrupt in the middle of a job (not caught by except Exception)."""


# ---------------------------------------------------------------- shared helpers

def job_dict(jid="a1b2c3d4", status="queued", **kw):
    base = {
        "id": jid, "path": f"C:\\media\\{jid}.mp3", "status": status, "progress": 0,
        "model": "large-v3", "language": "ru", "task": "transcribe", "prompt": None,
        "prompt_source": None, "hotwords": None, "hotwords_source": None, "vad_filter": True,
        "formats": ["md", "srt"], "output_dir": None, "overwrite": False, "outputs": [],
        "duration": None, "error": None, "created": "2026-11-30T10:00:00", "started": None,
        "finished": None, "source": "local", "batched": False, "resumed": 0,
    }
    base.update(kw)
    return base


def url_job_dict(jid="u1", **kw):
    base = job_dict(jid, path="https://example.com/course", kind="url", title=None, stage="",
                    items_total=None, items_done=0, errors=[], source="url")
    base.update(kw)
    return base


def write_state(path, jobs=None, raw=None):
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        path.write_text(json.dumps({"version": 1, "jobs": jobs or []}, ensure_ascii=False), encoding="utf-8")


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asgi_call(ws, method, path, json_body=None, multipart=None):
    """One request to the app without a server and without httpx. Returns status, body, json."""
    if json_body is not None:
        body, ctype = json.dumps(json_body).encode("utf-8"), "application/json"
    elif multipart is not None:
        body, ctype = multipart
    else:
        body, ctype = b"", None
    headers = [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())]
    if ctype:
        headers.append((b"content-type", ctype.encode()))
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


def multipart(fields=None, files=()):
    """files: (field name, file name, bytes). Returns (body, content-type)."""
    b = "----whisperTestBoundary"
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    for field, fname, data in files:
        parts.append((f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{fname}"\r\n'
                      "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8") + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


class TimeProxy:
    """A ws.time stand-in: sleep is recorded in a list, the rest is the real time module."""

    def __init__(self, sleeps):
        self.sleeps = sleeps

    def sleep(self, s):
        self.sleeps.append(s)

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def state(_ws_module, monkeypatch, tmp_path):
    """Isolation: own STATE_FILE, own queue (the worker does not touch the test's jobs), own INBOX_DIR."""
    ws = _ws_module
    path = tmp_path / "jobs_state.json"
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return SimpleNamespace(path=path, queue=q, inbox=tmp_path / "inbox", tmp=tmp_path)


@pytest.fixture(scope="session")
def _ws_module():
    return _WS


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


# ================================================================ 1. transcribe_audio, batched

class Engine:
    """faster-whisper stub: transcribe() returns a lazy generator, like the real one."""

    def __init__(self, errors=(), gen_fail=None, segs=None):
        self.model = None
        self.calls = []
        self._errors = list(errors)
        self._gen_fail = gen_fail
        self.segs = segs if segs is not None else [
            SimpleNamespace(start=0.0, end=2.0, text="Привет"),
            SimpleNamespace(start=2.0, end=4.0, text="мир"),
        ]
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
        self.slot = {"model": model, "batched": None, "active": 0, "last_used": 0.0,
                     "load_lock": threading.Lock()}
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


AUDIO = np.zeros(16000, dtype=np.float32)


def test_batched_uses_pipeline_with_forced_vad_and_batch_size(tx):
    segs, info = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False, batched=True)
    assert len(tx.pipes) == 1 and tx.model.calls == []
    kw = tx.pipes[0].calls[0]
    assert kw["vad_filter"] is True  # without VAD batched mode does not cut the recording: forced
    assert kw["batch_size"] == config.BATCH_SIZE >= 1
    assert kw["language"] == "ru" and kw["beam_size"] == config.BEAM_SIZE
    assert [s.text for s in segs] == ["Привет", "мир"] and info.language == "ru"


def test_sequential_default_does_not_create_pipeline(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False)
    assert tx.pipes == []
    kw = tx.model.calls[0]
    assert kw["vad_filter"] is False  # the original parameter is untouched in sequential mode
    assert "batch_size" not in kw


def test_pipeline_created_once_and_cached_in_slot(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 1
    assert len(tx.pipes[0].calls) == 2
    assert tx.mgr.slot["batched"] is tx.pipes[0]
    assert tx.pipes[0].model is tx.model  # a wrapper around the loaded model


def test_oom_falls_back_to_sequential_with_original_kwargs(tx, monkeypatch):
    pipe_err = [RuntimeError("CUDA failed with error out of memory")]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _with_errors(model, pipe_err, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False, batched=True)
    assert len(tx.pipes[0].calls) == 1  # there was a batched attempt
    assert len(tx.model.calls) == 1     # and a fallback to sequential mode
    seq = tx.model.calls[0]
    assert "batch_size" not in seq and seq["vad_filter"] is False  # the original kwargs, not the batched ones
    assert len(segs) == 2


def _with_errors(model, errs, pipes):
    p = Engine(errors=errs)
    p.model = model
    pipes.append(p)
    return p


@pytest.mark.parametrize("msg", [
    "CUDA failed with error out of memory",
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "OUT OF MEMORY",
    "cudaErrorMemoryAllocation: out of memory",
    "RuntimeError: cudaErrorMemoryAllocation",
])
def test_oom_message_variants_trigger_fallback(tx, monkeypatch, msg):
    errs = [RuntimeError(msg)]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, errs, tx.pipes))
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.model.calls) == 1


@pytest.mark.parametrize("exc", [RuntimeError("ffmpeg: invalid data"), ValueError("bad model"),
                                 OSError("disk full")])
def test_non_oom_error_propagates_without_fallback(tx, monkeypatch, exc):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, [exc], tx.pipes))
    with pytest.raises(type(exc)):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert tx.model.calls == []  # not swallowed and not retried
    assert tx.mgr.released == 1  # the slot is released even on an error


def test_oom_raised_lazily_during_iteration_still_falls_back(tx, monkeypatch):
    """faster-whisper returns a lazy generator: OOM may arrive only while reading segments."""
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _gen_pipe(model, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.model.calls) == 1
    assert len(segs) == 2


def _gen_pipe(model, pipes):
    p = Engine(gen_fail=RuntimeError("CUDA failed with error out of memory"))
    p.model = model
    pipes.append(p)
    return p


def test_oom_on_both_paths_propagates(tx, monkeypatch):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _with_errors(model, [RuntimeError("out of memory")], tx.pipes))
    tx.model._errors = [RuntimeError("out of memory again")]
    with pytest.raises(RuntimeError, match="again"):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert tx.mgr.released == 1


def test_multi_language_and_hotwords_reach_pipeline(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="multi", prompt="Доклад", hotwords="RAG, MCP",
                           batched=True)
    kw = tx.pipes[0].calls[0]
    assert kw["language"] is None and kw["multilingual"] is True
    assert kw["hotwords"] == "RAG, MCP" and kw["initial_prompt"] == "Доклад"


def test_old_faster_whisper_typeerror_drops_hotwords_and_retries(tx, monkeypatch):
    err = [TypeError("transcribe() got an unexpected keyword argument 'hotwords'")]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, err, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", hotwords="RAG", batched=True)
    assert len(segs) == 2
    assert "hotwords" in tx.pipes[0].calls[0] and "hotwords" not in tx.pipes[0].calls[1]


def test_unrelated_typeerror_is_not_swallowed(tx):
    tx.model._errors = [TypeError("transcribe() got an unexpected keyword argument 'bogus'")]
    with pytest.raises(TypeError):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", hotwords="RAG")


def test_empty_result_is_returned_not_error(tx, monkeypatch):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _empty_pipe(model, tx.pipes))
    segs, info = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert segs == [] and info.duration == 4.0


def _empty_pipe(model, pipes):
    p = Engine(segs=[])
    p.model = model
    pipes.append(p)
    return p


# ---- unloading the model resets the batched pipeline

def _slot(model=None, batched=None, active=0):
    return {"model": model, "batched": batched, "active": active, "last_used": 0.0,
            "load_lock": threading.Lock()}


def test_unload_clears_model_and_batched_pipeline(_ws_module):
    mm = models_mod.ModelManager()
    mm._slots["large-v3"] = _slot(model=object(), batched=object())
    assert mm.unload(name="large-v3") == ["large-v3"]
    assert mm._slots["large-v3"]["model"] is None
    assert mm._slots["large-v3"]["batched"] is None


def test_unload_skips_busy_slot_and_keeps_pipeline(_ws_module):
    mm = models_mod.ModelManager()
    pipe = object()
    mm._slots["busy"] = _slot(model=object(), batched=pipe, active=1)
    assert mm.unload(name="busy") == []
    assert mm._slots["busy"]["batched"] is pipe


def test_rebuilt_pipeline_after_unload(tx, monkeypatch):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 1
    tx.mgr.slot["batched"] = None  # as after unload(): the pipeline is recreated for the new model
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 2


# ================================================================ 2. the batched flag in the API and the worker

def test_request_models_default_and_coerce_batched(_ws_module):
    ws = _ws_module
    assert ws.LocalRequest(path="x").batched is False
    assert ws.LocalRequest(path="x", batched="true").batched is True
    assert ws.LocalRequest(path="x", batched="0").batched is False
    assert ws.UrlRequest(url="https://a.b/c").batched is False
    assert ws.UrlRequest(url="https://a.b/c", batched=True).batched is True


def test_local_transcribe_stores_batched_flag(state, _ws_module, tmp_path):
    ws = _ws_module
    f = tmp_path / "lecture.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f), "batched": True})
    assert r["status"] == 200
    jid = r["json"]["jobs"][0]["id"]
    assert r["json"]["jobs"][0]["batched"] is True
    assert ws.JOBS[jid]["batched"] is True
    assert read_state(state.path)["jobs"][0]["batched"] is True  # and in STATE_FILE

    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f)})
    assert r["json"]["jobs"][0]["batched"] is False


def test_url_transcribe_stores_batched_flag(state, _ws_module):
    ws = _ws_module
    r = asgi_call(ws, "POST", "/v1/url/transcribe",
                  {"url": "https://www.youtube.com/watch?v=abc", "batched": True})
    assert r["status"] == 200 and r["json"]["jobs"][0]["batched"] is True
    r = asgi_call(ws, "POST", "/v1/url/transcribe", {"url": "https://www.youtube.com/watch?v=abc"})
    assert r["json"]["jobs"][0]["batched"] is False


def test_upload_form_batched_flag(state, _ws_module):
    ws = _ws_module
    body = multipart({"batched": "true", "formats": "md"}, [("files", "clip.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["status"] == 200 and r["json"]["jobs"][0]["batched"] is True

    body = multipart({"batched": "false"}, [("files", "clip2.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["json"]["jobs"][0]["batched"] is False

    body = multipart({}, [("files", "clip3.mp3", b"ID3data")])  # field not sent — the default
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["json"]["jobs"][0]["batched"] is False


def test_audio_transcriptions_form_batched_reaches_transcribe(_ws_module, monkeypatch, state):
    ws = _ws_module
    seen = []

    def fake_transcribe(audio, model_name, *a, **kw):
        seen.append(kw.get("batched"))
        return [SimpleNamespace(start=0.0, end=1.0, text="тест")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe)
    body = multipart({"batched": "true"}, [("file", "a.mp3", b"ID3")])
    r = asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)
    assert r["status"] == 200 and r["json"] == {"text": "тест"}
    body = multipart({}, [("file", "b.mp3", b"ID3")])
    asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)
    assert seen == [True, False]


def test_run_local_job_passes_batched_from_job(_ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen = []

    def fake(audio, *a, **kw):
        seen.append(kw["batched"])
        return [SimpleNamespace(start=0.0, end=1.0, text="ok")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake)
    base = dict(path=str(tmp_path / "a.mp3"), output_dir=str(tmp_path / "out"), formats=["txt"])
    ORIG_RUN_LOCAL(job_dict("l1", batched=True, **base))
    legacy = job_dict("l2", **base)
    legacy.pop("batched")  # a job saved before the flag existed
    ORIG_RUN_LOCAL(legacy)
    assert seen == [True, False]


def test_run_url_job_passes_batched_from_job(state, _ws_module, monkeypatch):
    ws = _ws_module
    seen = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Видео", [{"rel": "a.mp3", "url": "u"}]))
    monkeypatch.setattr(url_job, "item_audio", lambda it: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio",
                        lambda audio, *a, **kw: (seen.append(kw["batched"]) or
                                                 ([SimpleNamespace(start=0, end=1, text="ok")],
                                                  SimpleNamespace(duration=1.0, language="ru"))))
    ORIG_RUN_URL(url_job_dict("u9", batched=True))
    assert seen == [True]


# ================================================================ 3. saving the queue (save_jobs)

def test_save_writes_only_persisted_statuses(state, _ws_module):
    ws = _ws_module
    for jid, st in [("q1", "queued"), ("r1", "running"), ("d1", "done"), ("e1", "error"),
                    ("x1", "removed")]:
        ws.JOBS[jid] = job_dict(jid, status=st)
    store.save_jobs()
    saved = read_state(state.path)
    assert saved["version"] == 1 and "saved" in saved
    assert sorted(j["id"] for j in saved["jobs"]) == ["d1", "e1", "q1", "r1"]


def test_save_keeps_resume_state_and_unicode_paths(state, _ws_module):
    ws = _ws_module
    resume = {"done": ["a|x"], "written": [str(state.tmp / "Лекция.md")], "used": [["", "лекция"]],
              "dur": 12.5, "shares": {"ru": 0.9}}
    ws.JOBS["u1"] = url_job_dict("u1", status="running", resume=resume, resumed=1,
                                 path="https://disk.yandex.ru/d/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C")
    store.save_jobs()
    j = read_state(state.path)["jobs"][0]
    assert j["resume"] == resume
    assert j["path"].endswith("%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C")
    assert not Path(str(state.path) + ".tmp").exists()  # tmp replaced atomically, not left behind


def test_save_disabled_when_state_file_empty(state, _ws_module, monkeypatch):
    ws = _ws_module
    monkeypatch.setattr(config, "STATE_FILE", "")
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    assert not state.path.exists()
    assert ws.restore_jobs() == 0


def test_failed_write_keeps_previous_state_file(state, _ws_module, monkeypatch):
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    before = state.path.read_text(encoding="utf-8")
    ws.JOBS["q2"] = job_dict("q2")

    def boom(src, dst):
        raise PermissionError("файл занят")

    monkeypatch.setattr(state_file, "_replace", boom)
    store.save_jobs()  # must not raise outward
    assert state.path.read_text(encoding="utf-8") == before


def _flaky_replace(real, failures, exc_factory):
    """An os.replace that fails the first `failures` times, then works for real."""
    calls = {"n": 0}

    def replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise exc_factory()
        return real(src, dst)
    return replace, calls


def test_save_retries_replace_after_transient_permission_error(state, _ws_module, monkeypatch, caplog):
    """An antivirus/indexer briefly holds STATE_FILE: os.replace fails with WinError 5 twice,
    the third attempt passes — the state is written, no error in the log."""
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    ws.JOBS["q2"] = job_dict("q2")
    replace, calls = _flaky_replace(os.replace, 2, lambda: PermissionError(13, "Access is denied", None, 5))
    monkeypatch.setattr(state_file, "_replace", replace)
    with caplog.at_level("WARNING", logger="whisper"):
        store.save_jobs()
    assert calls["n"] == 3
    assert sorted(j["id"] for j in read_state(state.path)["jobs"]) == ["q1", "q2"]
    assert not [r for r in caplog.records if "Cannot save job state" in r.getMessage()]


def test_save_gives_up_after_all_replace_attempts_and_logs(state, _ws_module, monkeypatch, caplog):
    """replace always fails: five attempts, an error in the log, no exception outward, the previous file intact."""
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    before = state.path.read_text(encoding="utf-8")
    ws.JOBS["q2"] = job_dict("q2")
    replace, calls = _flaky_replace(os.replace, 10**6, lambda: PermissionError(13, "Access is denied", None, 5))
    monkeypatch.setattr(state_file, "_replace", replace)
    start = time.time()
    with caplog.at_level("ERROR", logger="whisper"):
        store.save_jobs()  # does not raise
    assert calls["n"] == 5
    assert time.time() - start < 1.0  # the pauses are short
    assert [r for r in caplog.records if "Cannot save job state" in r.getMessage()]
    assert state.path.read_text(encoding="utf-8") == before


def test_save_does_not_retry_non_transient_os_error(state, _ws_module, monkeypatch, caplog):
    """Disk full etc. — not "busy": no retries, straight to the log."""
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    replace, calls = _flaky_replace(os.replace, 10**6, lambda: OSError(28, "No space left on device"))
    monkeypatch.setattr(state_file, "_replace", replace)
    with caplog.at_level("ERROR", logger="whisper"):
        store.save_jobs()
    assert calls["n"] == 1
    assert [r for r in caplog.records if "Cannot save job state" in r.getMessage()]


def test_concurrent_saves_leave_valid_json(state, _ws_module):
    ws = _ws_module
    for i in range(20):
        ws.JOBS[f"j{i:02d}"] = job_dict(f"j{i:02d}", status="running" if i % 2 else "queued")

    def hammer(n):
        for k in range(15):
            ws.JOBS[f"j{n:02d}"]["progress"] = k
            store.save_jobs()

    threads = [threading.Thread(target=hammer, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(read_state(state.path)["jobs"]) == 20


def test_slow_writer_cannot_overwrite_newer_state(state, _ws_module, monkeypatch):
    """Regression: the snapshot and the write happen under STATE_LOCK, so a slow thread with an old snapshot
    cannot write the file after a newer one and bring a job back to "running"."""
    ws = _ws_module
    job = job_dict("s1", status="running")
    ws.JOBS["s1"] = job
    started, release = threading.Event(), threading.Event()
    real_dumps = json.dumps
    calls = {"n": 0}

    class SlowJson:
        def __getattr__(self, name):
            return getattr(json, name)

        def dumps(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:  # the first (old) snapshot "gets stuck" after copying
                started.set()
                release.wait(5)
            return real_dumps(*a, **k)

    monkeypatch.setattr(state_file, "json", SlowJson())
    t = threading.Thread(target=store.save_jobs)
    t.start()
    assert started.wait(5)
    job["status"] = "done"
    store.save_jobs()  # the new snapshot is written first
    release.set()
    t.join(5)
    assert read_state(state.path)["jobs"][0]["status"] == "done"


# ================================================================ 4. restore (restore_jobs)

def test_restore_missing_file_returns_zero_and_creates_nothing(state, _ws_module):
    assert _ws_module.restore_jobs() == 0
    assert not state.path.exists()


def test_restore_done_and_error_as_is(state, _ws_module):
    ws = _ws_module
    d = job_dict("d1", status="done", outputs=["C:\\x\\a.md"], duration=12.0, resumed=2)
    e = job_dict("e1", status="error", error="boom")
    write_state(state.path, [d, e])
    assert ws.restore_jobs() == 0
    assert ws.JOBS["d1"]["status"] == "done" and ws.JOBS["d1"]["resumed"] == 2
    assert ws.JOBS["e1"]["error"] == "boom"
    assert drain(state.queue) == []  # none got into the queue


def test_restore_queued_is_requeued_without_resume_mark(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("q1", status="queued")])
    assert ws.restore_jobs() == 1
    assert ws.JOBS["q1"]["status"] == "queued" and ws.JOBS["q1"]["resumed"] == 0
    assert ws.JOBS["q1"]["stage"] == ""
    assert drain(state.queue) == ["q1"]


def test_restore_running_is_resumed_and_marked(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("r1", status="running", started="2026-11-30T10:05:00", progress=40)])
    assert ws.restore_jobs() == 1
    j = ws.JOBS["r1"]
    assert j["status"] == "queued" and j["resumed"] == 1
    assert j["stage"] == "ждёт продолжения после перезапуска"
    assert j["started"] == "2026-11-30T10:05:00"  # the first start time is kept until a new run
    assert drain(state.queue) == ["r1"]
    # the mark is on disk at once: the counter is not lost on the next failure
    assert read_state(state.path)["jobs"][0]["resumed"] == 1


@pytest.mark.parametrize("prev, expected_status, resumed", [
    (2, "queued", 3),   # 2 -> 3: still within MAX_RESUMES=3
    (3, "error", 4),    # 3 -> 4: exceeded, the job becomes an error
])
def test_restore_max_resumes_boundary(state, _ws_module, prev, expected_status, resumed):
    ws = _ws_module
    write_state(state.path, [job_dict("m1", status="running", resumed=prev, started="2026-11-30T10:00:00")])
    ws.restore_jobs()
    j = ws.JOBS["m1"]
    assert j["status"] == expected_status and j["resumed"] == resumed
    if expected_status == "error":
        assert "прерывалась 4 раз подряд" in j["error"] and j["finished"]
        assert drain(state.queue) == []
    else:
        assert drain(state.queue) == ["m1"]


def test_restore_queued_job_over_limit_becomes_error(state, _ws_module, monkeypatch):
    ws = _ws_module
    monkeypatch.setattr(config, "MAX_RESUMES", 0)
    write_state(state.path, [job_dict("q9", status="queued", resumed=1)])
    ws.restore_jobs()
    assert ws.JOBS["q9"]["status"] == "error"


@pytest.mark.parametrize("raw", [
    "{not json",
    "",
    '{"version": 1, "jobs": {"id": "x"}}',
    '["just", "a", "list"]',
    '{"jobs": "нет"}',
])
def test_corrupt_state_renamed_to_bad(state, _ws_module, raw):
    ws = _ws_module
    write_state(state.path, raw=raw)
    assert ws.restore_jobs() == 0
    assert ws.JOBS == {}
    assert not state.path.exists()
    assert Path(str(state.path) + ".bad").exists()


def test_restore_skips_duplicate_and_malformed_entries(state, _ws_module):
    ws = _ws_module
    entries = [
        job_dict("dup", status="queued"),
        job_dict("dup", status="queued"),          # the same id a second time
        "не словарь",
        {"status": "queued"},                       # no id
        {"id": 42, "status": "queued"},             # id is not a string
        job_dict("rm", status="removed"),           # not a persistent status
        job_dict("weird", status="paused"),
    ]
    write_state(state.path, entries)
    assert ws.restore_jobs() == 1
    assert sorted(ws.JOBS) == ["dup"]
    assert drain(state.queue) == ["dup"]


def test_restore_does_not_override_live_job(state, _ws_module):
    ws = _ws_module
    live = job_dict("L1", status="running", progress=77)
    ws.JOBS["L1"] = live
    write_state(state.path, [job_dict("L1", status="queued")])
    assert ws.restore_jobs() == 0
    assert ws.JOBS["L1"] is live and live["progress"] == 77


def test_restore_twice_does_not_double_enqueue(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("q1", status="queued")])
    assert ws.restore_jobs() == 1
    assert ws.restore_jobs() == 0
    assert drain(state.queue) == ["q1"]


def test_restore_order_running_first_then_by_creation(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [
        job_dict("q_late", status="queued", created="2026-11-30T10:05:00"),
        job_dict("r_second", status="running", started="2026-11-30T10:02:00", created="2026-11-30T10:02:00"),
        job_dict("q_early", status="queued", created="2026-11-30T10:01:00"),
        job_dict("r_first", status="running", started="2026-11-30T10:00:00", created="2026-11-30T10:00:00"),
    ])
    ws.restore_jobs()
    assert drain(state.queue) == ["r_first", "r_second", "q_early", "q_late"]


def test_restore_keeps_batched_flag_and_resume_state(state, _ws_module):
    ws = _ws_module
    resume = {"done": ["1|u"], "written": [], "used": [], "dur": 3.0, "shares": {}}
    write_state(state.path, [url_job_dict("u7", status="running", batched=True, resume=resume,
                                          started="2026-11-30T10:00:00")])
    ws.restore_jobs()
    j = ws.JOBS["u7"]
    assert j["batched"] is True and j["resume"] == resume and j["resumed"] == 1


def test_roundtrip_enqueue_save_restart_restore(state, _ws_module, tmp_path):
    """Full cycle: queueing through the API, a "restart" (JOBS empty), restoring from the file."""
    ws = _ws_module
    f = tmp_path / "lecture.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f), "batched": True})
    jid = r["json"]["jobs"][0]["id"]
    assert drain(state.queue) == [jid]
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1
    assert ws.JOBS[jid]["batched"] is True and ws.JOBS[jid]["path"] == str(f.resolve())


def test_delete_queued_job_removes_it_from_file(state, _ws_module):
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    ws.JOBS["q2"] = job_dict("q2")
    store.save_jobs()
    assert ws.delete_job("q1") == {"ok": True, "removed": "q1", "was": "queued", "deleted": 0}
    assert [j["id"] for j in read_state(state.path)["jobs"]] == ["q2"]


def test_delete_running_job_is_pending_and_saved_to_file(state, _ws_module):
    ws = _ws_module
    ws.JOBS["r1"] = job_dict("r1", status="running")
    store.save_jobs()
    assert ws.delete_job("r1") == {"ok": True, "removed": "r1", "was": "running", "pending": True}
    saved = {j["id"]: j for j in read_state(state.path)["jobs"]}
    assert saved["r1"]["pending_delete"] == {"files": False}
    assert saved["r1"]["status"] == "running"


def test_prune_keeps_newest_finished_and_all_active(state, _ws_module, monkeypatch):
    ws = _ws_module
    monkeypatch.setattr(config, "MAX_JOBS_KEPT", 2)
    for i in range(4):
        ws.JOBS[f"d{i}"] = job_dict(f"d{i}", status="done", created=f"2026-11-30T10:0{i}:00")
    ws.JOBS["r"] = job_dict("r", status="running", created="2026-11-30T09:00:00")
    ws.prune_jobs()
    assert sorted(ws.JOBS) == ["d3", "r"]  # of 5 jobs (limit 2) the 3 oldest finished ones are removed
    assert sorted(j["id"] for j in read_state(state.path)["jobs"]) == ["d3", "r"]


def test_public_hides_resume_in_get_and_list(state, _ws_module):
    ws = _ws_module
    ws.JOBS["u1"] = url_job_dict("u1", status="running", resume={"done": ["x"]}, resumed=2)
    r = asgi_call(ws, "GET", "/v1/jobs/u1")
    assert r["status"] == 200 and "resume" not in r["json"] and r["json"]["resumed"] == 2
    r = asgi_call(ws, "GET", "/v1/jobs")
    assert r["status"] == 200 and all("resume" not in j for j in r["json"])
    assert ws.JOBS["u1"]["resume"] == {"done": ["x"]}  # stays in memory and on disk


def test_public_helper_is_copy_without_resume(_ws_module):
    src = {"id": "z", "resume": {"a": 1}, "status": "queued"}
    out = _ws_module.public(src)
    assert out == {"id": "z", "status": "queued"} and "resume" in src


# ================================================================ 5. run_local_job on resume

def _local_env(state, monkeypatch, tmp_path, ws):
    seen = {"load": 0, "tr": 0}
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: (seen.__setitem__("load", seen["load"] + 1) or AUDIO))

    def fake_tr(audio, *a, **kw):
        seen["tr"] += 1
        return [SimpleNamespace(start=0.0, end=2.0, text="Текст")], SimpleNamespace(duration=2.0, language="ru")

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_tr)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return seen, out


def _touch(p, ago_s=0.0):
    p.write_text("готово", encoding="utf-8")
    t = time.time() - ago_s
    os.utime(p, (t, t))


def test_resumed_job_with_fresh_outputs_marked_done_without_transcribing(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    started = time.time() - 120
    started_iso = datetime.fromtimestamp(started).isoformat(timespec="seconds")
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict("res1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out),
                   resumed=1, started=started_iso, status="queued")
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done" and job["progress"] == 100
    assert sorted(Path(p).name for p in job["outputs"]) == ["lecture.md", "lecture.srt"]
    assert seen == {"load": 0, "tr": 0}


def test_resumed_job_with_stale_outputs_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=3600)  # from the previous run, older than the start of this job
    _touch(out / "lecture.srt", ago_s=3600)
    job = job_dict("res2", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1,
                   started=(datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds"))
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1 and job["status"] == "done"


def test_resumed_job_with_one_format_missing_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")  # the srt did not get written
    job = job_dict("res3", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1,
                   started=(datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds"))
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1


def test_not_resumed_job_ignores_existing_outputs(state, _ws_module, monkeypatch, tmp_path):
    """A plain (non-resumed) job: existing files are not taken as the result, and the name gets a date."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict("fresh1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=0,
                   started=None)
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert any("lecture_" in Path(p).name for p in job["outputs"])  # not overwritten, but with a suffix


def test_resumed_job_without_started_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict("res4", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1, started=None)
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1


def test_resumed_job_with_suffixed_outputs_is_not_transcribed_again(state, _ws_module, monkeypatch, tmp_path):
    """A failure after writing files with a date suffix (the old lecture.md already existed). Before writing, the job
    remembers planned_outputs, so on resume it finds exactly them and does not transcribe again."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=86400)
    _touch(out / "lecture.srt", ago_s=86400)
    started = datetime.now() - timedelta(minutes=5)
    planned = [out / "lecture_20261130-100000.md", out / "lecture_20261130-100000.srt"]
    for x in planned:
        _touch(x)
    job = job_dict("bug1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1,
                   started=started.isoformat(timespec="seconds"),
                   planned_outputs=[str(x) for x in planned])
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 0
    assert job["status"] == "done" and job["outputs"] == [str(x) for x in planned]


def test_local_job_records_planned_outputs_before_writing(state, _ws_module, monkeypatch, tmp_path):
    """planned_outputs are saved before writing the files and do not appear in the API response."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=86400)
    job = job_dict("plan1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out))
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert job["planned_outputs"] == job["outputs"]
    assert "_20" in Path(job["outputs"][0]).name  # the old lecture.md is not overwritten
    assert "planned_outputs" not in ws.public(job)



# ================================================================ 6. run_url_job: retries, resume

def live_url(*a, **kw):
    """A job that save_jobs sees (as in the real queue: JOBS contains the job)."""
    job = url_job_dict(*a, **kw)
    _WS.JOBS[job["id"]] = job
    return job


class FakeWeb:
    """Link source stub: file list, download, transcription with failure points."""

    def __init__(self, items, title="Курс 1/2"):
        self.items = items
        self.title = title
        self.transcribed = []
        self.downloads = []
        self.fail_download = {}   # rel -> list of exceptions (one per download attempt)
        self.fail_transcribe = {}  # rel -> list of exceptions (one per transcription)
        self.crash_on = None      # rel: raise Crash once during transcription
        self.listing_failures = 0
        self.batched_flags = []


ITEMS = [
    {"rel": "Лекции/01 Вступление.mp3", "url": "https://x.example/1", "title": "Вступление", "id": "1"},
    {"rel": "Лекции/02 Модели.mp3", "url": "https://x.example/2", "title": "Модели", "id": "2"},
    {"rel": "Лекции/03 Итоги.m4a", "url": "https://x.example/3", "title": "Итоги", "id": "3"},
    {"rel": "Лекции/04 Вопросы.mp3", "url": "https://x.example/4", "title": "Вопросы", "id": "4"},
]


@pytest.fixture
def web(state, _ws_module, monkeypatch):
    ws = _ws_module
    w = FakeWeb([dict(i) for i in ITEMS])
    sleeps = []

    def list_url_items(url):
        if w.listing_failures:
            w.listing_failures -= 1
            raise ConnectionError("reset by peer")
        return w.title, list(w.items)

    def item_audio(item):
        w.downloads.append(item["rel"])
        errs = w.fail_download.get(item["rel"])
        if errs:
            raise errs.pop(0)
        return AUDIO

    def transcribe(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
                   temperature=None, progress=None, label="", hotwords=None, batched=False, should_stop=None):
        rel = next(i["rel"] for i in w.items if label.endswith(i["rel"]))
        if w.crash_on == rel:
            w.crash_on = None
            raise Crash("питание пропало")
        errs = w.fail_transcribe.get(rel)
        if errs:
            raise errs.pop(0)
        w.transcribed.append(rel)
        w.batched_flags.append(batched)
        if progress:
            progress(50)
        segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
                SimpleNamespace(start=2.0, end=4.0, text="hello world")]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30.0)
    monkeypatch.setattr(retries, "time", TimeProxy(sleeps))
    monkeypatch.setattr(retries, "retry_pause", lambda job, d: sleeps.append(d))  # the whole pause, without steps
    w.sleeps = sleeps
    return w


def test_playlist_full_run_builds_zip_with_folder_structure(web, _ws_module, state):
    job = live_url("p1")
    ORIG_RUN_URL(job)
    assert job["status"] == "done" and job["items_done"] == 4 and job["items_total"] == 4
    assert len(job["outputs"]) == 1 and job["outputs"][0].endswith(".zip")
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == sorted(f"Лекции/{stem}{ext}" for stem in
                           ["01 Вступление", "02 Модели", "03 Итоги", "04 Вопросы"]
                           for ext in (".md", ".srt"))
    assert job["title"] == "Курс 1/2"
    assert job["duration"] == 16.0 and job["language"] == "ru"


def test_single_item_writes_files_without_zip(web, _ws_module, state):
    web.items = [{"rel": "Вступление.mp3", "url": "https://x.example/1"}]
    job = live_url("s1", title=None)
    ORIG_RUN_URL(job)
    assert job["status"] == "done"
    assert sorted(Path(p).suffix for p in job["outputs"]) == [".md", ".srt"]
    assert all(Path(p).parent == Path(job["output_dir"]) for p in job["outputs"])
    assert not any(Path(p).suffix == ".zip" for p in job["outputs"])


def test_empty_listing_raises(web, _ws_module, state):
    web.items = []
    with pytest.raises(RuntimeError, match="не найдено"):
        ORIG_RUN_URL(live_url("e0"))


def test_listing_retries_with_growing_delay(web, _ws_module, state):
    web.listing_failures = 2
    job = live_url("l1")
    ORIG_RUN_URL(job)
    assert job["status"] == "done"
    assert web.sleeps == [30.0, 60.0]  # URL_RETRY_DELAY * (attempt + 1)


def test_item_download_retried_once_then_succeeds(web, _ws_module, state):
    web.fail_download["Лекции/02 Модели.mp3"] = [ConnectionError("reset")]
    job = live_url("d1")
    ORIG_RUN_URL(job)
    assert job["items_done"] == 4 and job["errors"] == []
    assert web.sleeps == [30.0]
    assert web.downloads.count("Лекции/02 Модели.mp3") == 2


def test_download_retries_exhausted_becomes_item_error_in_zip(web, _ws_module, state):
    retries = config.URL_RETRIES
    web.fail_download["Лекции/02 Модели.mp3"] = [ConnectionError("down")] * (retries + 5)
    job = live_url("d2")
    ORIG_RUN_URL(job)
    assert job["status"] is not None and job["items_done"] == 3
    assert web.downloads.count("Лекции/02 Модели.mp3") == retries + 1
    assert web.sleeps == [30.0 * (k + 1) for k in range(retries)]  # 30, 60, 90
    assert len(job["errors"]) == 1 and job["errors"][0].startswith("Лекции/02 Модели.mp3")
    with zipfile.ZipFile(job["outputs"][0]) as z:
        assert "_errors.txt" in z.namelist()
        assert "Лекции/02 Модели.md" not in z.namelist()


def test_single_item_download_failure_raises_after_retries(web, _ws_module, state):
    web.items = [ITEMS[0]]
    web.fail_download[ITEMS[0]["rel"]] = [ConnectionError("x")] * 10
    with pytest.raises(ConnectionError):
        ORIG_RUN_URL(live_url("sf"))


def test_all_items_failing_raises_with_first_errors(web, _ws_module, state):
    for it in ITEMS:
        web.fail_transcribe[it["rel"]] = [ValueError("битый звук")] * 2
    with pytest.raises(RuntimeError, match="Ни один файл не распознан"):
        ORIG_RUN_URL(live_url("allfail"))


def test_duplicate_stems_in_playlist_get_numbered(web, _ws_module, state):
    web.items = [{"rel": "Видео/a.mp3", "url": "u1"}, {"rel": "Видео/a.wav", "url": "u2"}]
    job = live_url("dup")
    ORIG_RUN_URL(job)
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == ["Видео/a (2).md", "Видео/a (2).srt", "Видео/a.md", "Видео/a.srt"]


def test_crash_mid_folder_then_restart_transcribes_only_remaining(web, _ws_module, state):
    ws = _ws_module
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("crash1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    assert web.transcribed == [ITEMS[0]["rel"], ITEMS[1]["rel"]]
    assert len(job["resume"]["done"]) == 2
    root_before = job["output_dir"]

    # restart: the job is back in memory from the state file
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1
    restored = ws.JOBS["crash1"]
    assert restored["status"] == "queued" and restored["resumed"] == 1
    web.transcribed, web.downloads = [], []
    ORIG_RUN_URL(restored)

    assert web.transcribed == [ITEMS[2]["rel"], ITEMS[3]["rel"]]  # finished ones are not transcribed
    assert web.downloads == [ITEMS[2]["rel"], ITEMS[3]["rel"]]    # and not downloaded
    assert restored["status"] == "done" and restored["items_done"] == 4
    assert restored["output_dir"] == root_before                  # the same results folder
    assert restored["duration"] == 16.0                           # total duration since the first run
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        names = z.namelist()
    assert len([n for n in names if n.endswith(".md")]) == 4
    assert "_errors.txt" not in names


def test_resume_retries_previously_failed_item(web, _ws_module, state):
    ws = _ws_module
    web.fail_transcribe[ITEMS[1]["rel"]] = [ValueError("временно")]  # one failure, no download retry
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("retry1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    assert job["errors"] and job["errors"][0].startswith(ITEMS[1]["rel"])
    assert ITEMS[1]["rel"] not in job["resume"]["done"]

    ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["retry1"]
    web.transcribed = []
    ORIG_RUN_URL(restored)
    assert web.transcribed == [ITEMS[1]["rel"], ITEMS[2]["rel"], ITEMS[3]["rel"]]
    assert restored["errors"] == []
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert "_errors.txt" not in z.namelist()
        assert "Лекции/02 Модели.md" in z.namelist()


def test_resume_keeps_items_written_before_crash_even_if_checkpoint_is_old(web, _ws_module, state):
    """Edge case: the state is saved after each file — so after a restart
    exactly the files written before the failure go into the zip, without transcribing again."""
    ws = _ws_module
    web.crash_on = ITEMS[1]["rel"]
    job = live_url("chk1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    ws.restore_jobs()
    web.transcribed = []
    restored = ws.JOBS["chk1"]
    ORIG_RUN_URL(restored)
    assert web.transcribed == [ITEMS[1]["rel"], ITEMS[2]["rel"], ITEMS[3]["rel"]]
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert "Лекции/01 Вступление.md" in z.namelist()


def test_file_deleted_between_runs_is_transcribed_again(web, _ws_module, state):
    """A file written before the failure, then deleted by hand: on resume its item is transcribed
    again and goes into the zip again."""
    ws = _ws_module
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("gone1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    written_first = Path(job["resume"]["written"][0])
    written_first.unlink()
    ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["gone1"]
    ORIG_RUN_URL(restored)
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert f"Лекции/{written_first.name}" in z.namelist()


def test_batched_flag_applies_to_every_item(web, _ws_module, state):
    ORIG_RUN_URL(live_url("bat", batched=True))
    assert web.batched_flags == [True] * 4


# ---- pure functions for names and links

@pytest.mark.parametrize("raw, expected", [
    ("Курс: 1?", "Курс_ 1_"),
    ("   ", "audio"),
    ("...", "audio"),
    ("", "audio"),
    ("name.  ", "name"),
    ("a<b>c|d*e", "a_b_c_d_e"),
])
def test_safe_name_replaces_windows_forbidden_chars(_ws_module, raw, expected):
    assert _ws_module.safe_name(raw) == expected


def test_part_truncates_long_titles(_ws_module):
    assert len(_ws_module.name_part("я" * 300)) == 120


@pytest.mark.xfail(reason="BUG: safe_name() берёт Path(name).name, поэтому «/» в заголовке "
                          "отбрасывает всё до слеша: «Курс 1/2» -> «2» (whisper_server.py:817)",
                   strict=True)
def test_BUG_title_with_slash_keeps_its_text(_ws_module):
    assert _ws_module.safe_name("Курс 1/2") == "Курс 1_2"


@pytest.mark.xfail(reason="BUG: зарезервированные имена Windows (CON, NUL, COM1) не экранируются "
                          "в safe_name/name_part (app/sources/link_items.py)", strict=True)
def test_BUG_windows_reserved_device_names_not_sanitized(_ws_module):
    """A folder "CON" or "NUL" cannot be created on Windows (reserved device names)."""
    for reserved in ("CON", "nul", "COM1"):
        assert _ws_module.name_part(reserved).upper() not in ("CON", "NUL", "COM1")


@pytest.mark.parametrize("rel, expected", [
    ("Папка/Подпапка/Доклад.mp4", ("Папка/Подпапка", "Доклад")),
    ("Доклад.mp3", ("", "Доклад")),
    ("a/b/readme.txt", ("a/b", "readme.txt")),  # not media: the extension stays
])
def test_split_rel(_ws_module, rel, expected):
    assert _ws_module.split_rel(rel) == expected


def test_item_key_prefers_rel_and_url(_ws_module):
    assert _ws_module._item_key({"rel": "a.mp3", "url": "https://h/x"}) == "a.mp3|https://h/x"
    assert _ws_module._item_key({"rel": "a.mp3", "id": "7"}) == "a.mp3|7"
    assert _ws_module._item_key({"rel": "a.mp3"}) == "a.mp3|"


def test_with_retries_does_not_retry_base_exceptions(_ws_module, monkeypatch):
    calls = []

    def fn():
        calls.append(1)
        raise Crash("stop")

    with pytest.raises(Crash):
        _ws_module.with_retries(fn, {"id": "x"}, "тест")
    assert calls == [1]


def test_with_retries_gives_up_after_limit(_ws_module, monkeypatch):
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 0.0)
    calls = []

    def fn():
        calls.append(1)
        raise ConnectionError("нет связи")

    with pytest.raises(ConnectionError):
        _ws_module.with_retries(fn, {"id": "x"}, "тест")
    assert len(calls) == config.URL_RETRIES + 1


def test_url_endpoint_rejects_empty_and_non_http(state, _ws_module):
    ws = _ws_module
    for bad in ("", "   ", "ftp://example.com/a", "example.com/video"):
        r = asgi_call(ws, "POST", "/v1/url/transcribe", {"url": bad})
        assert r["status"] == 400, bad
    assert ws.JOBS == {}


def test_url_endpoint_accepts_encoded_cyrillic_and_splits_lines(state, _ws_module):
    ws = _ws_module
    enc = "https://disk.yandex.ru/d/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C?x=1#frag"
    r = asgi_call(ws, "POST", "/v1/url/transcribe",
                  {"url": f"{enc}\n  https://www.youtube.com/watch?v=abc&t=10  "})
    assert r["status"] == 200
    assert [j["path"] for j in r["json"]["jobs"]] == [enc, "https://www.youtube.com/watch?v=abc&t=10"]


def test_duplicate_url_requests_create_separate_jobs(state, _ws_module):
    ws = _ws_module
    body = {"url": "https://www.youtube.com/watch?v=same"}
    ids = [asgi_call(ws, "POST", "/v1/url/transcribe", body)["json"]["jobs"][0]["id"] for _ in range(2)]
    assert ids[0] != ids[1] and len(ws.JOBS) == 2


# ================================================================ 7. web page: mode and tags (node)

RUNNER_JS = r"""
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const els = {};
function mk() {
  const el = { value: '', textContent: '', innerHTML: '', title: '', files: [], disabled: false,
               onclick: null, onchange: null, _cls: {} };
  el.classList = {
    toggle(n, f) { const v = f === undefined ? !el._cls[n] : !!f; el._cls[n] = v; return v; },
    add(n) { el._cls[n] = true; }, remove(n) { el._cls[n] = false; },
    contains(n) { return !!el._cls[n]; },
  };
  return el;
}
const $ = (id) => (els[id] || (els[id] = mk()));
const store = Object.assign({ whisperLang: 'ru' }, input.storage || {});  // проверки на русских подписях
const ls = {
  getItem: (k) => { if (input.failStorage) throw new Error('denied'); return k in store ? store[k] : null; },
  setItem: (k, v) => { if (input.failStorage) throw new Error('denied'); store[k] = String(v); },
};
const rec = { fetch: [], forms: [], xhr: [], alerts: [] };
class FD { constructor() { this.items = []; }
  append(k, v) { this.items.push([k, typeof v === 'string' ? v : 'file:' + v.name]); } }
const fetchFn = async (url, opts = {}) => {
  rec.fetch.push({ url, method: opts.method || 'GET', body: opts.body || null });
  return { ok: true, status: 200, json: async () => input.jobs || [], text: async () => '' };
};
class XHR {
  constructor() { this.upload = {}; this.headers = {}; }
  open(m, u) { this.m = m; this.u = u; }
  setRequestHeader(k, v) { this.headers[k] = v; }
  send(fd) { rec.xhr.push({ url: this.u, items: fd.items });
    setTimeout(() => { this.status = 200; this.responseText = ''; if (this.onload) this.onload(); }, 0); }
}
const doc = { title: 'Whisper', getElementById: $ };
const api = new Function('document', 'fetch', 'FormData', 'XMLHttpRequest', 'localStorage', 'alert',
  'setInterval', input.body + '\nreturn { poll, sendUrls, upload };')(
  doc, fetchFn, FD, XHR, ls, (m) => rec.alerts.push(m), () => 0);
const wait = () => new Promise((r) => setTimeout(r, 15));
(async () => {
  for (const [k, v] of Object.entries(input.dom || {})) {
    if (k === 'files') $('files').files = v.map((n) => ({ name: n })); else $(k).value = v;
  }
  if (input.action === 'go') { $('go').onclick(); await wait(); await wait(); }
  if (input.action === 'poll') { await api.poll(); }
  if (input.action === 'mode') { $('mode').value = input.newMode; $('mode').onchange(); }
  process.stdout.write(JSON.stringify({
    rec, store, mode: $('mode').value, jobsHtml: $('jobs').innerHTML, ul: $('ul').textContent,
    up: $('up').textContent,
  }));
})();
"""


def _page_body(ws):
    page = ws.WEB_PAGE
    script = page[page.index("<script>") + len("<script>"): page.index("</script>")]
    return script[: script.index("poll(); setInterval(poll,4000);")]


def _run(ws, **case):
    payload = dict(body=_page_body(ws), **case)
    res = subprocess.run([NODE, "-e", RUNNER_JS], input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         capture_output=True, timeout=60)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


needs_node = pytest.mark.skipif(NODE is None, reason="node не найден — JS-проверки пропущены")


def test_page_mode_select_has_two_options(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '<select id="mode"' in page
    assert '<option value="" data-i18n="modeSeq">пофайлово' in page
    assert '<option value="batch" data-i18n="modeBatch">пакетно' in page


@needs_node
@pytest.mark.parametrize("mode, sent", [("", False), ("batch", True)])
def test_js_url_request_sends_batched_only_in_batch_mode(_ws_module, mode, sent):
    out = _run(_ws_module, action="go", dom={"urls": "https://www.youtube.com/watch?v=a", "mode": mode,
                                             "fmt": "md"})
    body = json.loads(out["rec"]["fetch"][0]["body"])
    assert body["url"] == "https://www.youtube.com/watch?v=a"
    assert ("batched" in body) is sent
    if sent:
        assert body["batched"] is True  # a JSON boolean, not a string


@needs_node
@pytest.mark.parametrize("mode, sent", [("", False), ("batch", True)])
def test_js_upload_sends_batched_form_field_only_in_batch_mode(_ws_module, mode, sent):
    out = _run(_ws_module, action="go", dom={"files": ["clip.mp3"], "mode": mode, "fmt": "md"})
    fields = out["rec"]["xhr"][0]["items"]
    assert (["batched", "true"] in fields) is sent
    assert out["rec"]["xhr"][0]["url"] == "/v1/upload"


@needs_node
def test_js_mode_restored_from_localstorage_and_used_for_request(_ws_module):
    out = _run(_ws_module, action="go", storage={"whisperMode": "batch"},
               dom={"urls": "https://example.com/a"})
    assert out["mode"] == "batch"
    assert json.loads(out["rec"]["fetch"][0]["body"])["batched"] is True


@needs_node
def test_js_unknown_stored_mode_sends_no_batched(_ws_module):
    out = _run(_ws_module, action="go", storage={"whisperMode": "turbo"}, dom={"urls": "https://example.com/a"})
    assert "batched" not in json.loads(out["rec"]["fetch"][0]["body"])


@needs_node
def test_js_mode_change_persists_to_localstorage(_ws_module):
    out = _run(_ws_module, action="mode", newMode="batch")
    assert out["store"]["whisperMode"] == "batch"
    out = _run(_ws_module, action="mode", newMode="", storage={"whisperMode": "batch"})
    assert out["store"]["whisperMode"] == ""


@needs_node
def test_js_broken_localstorage_does_not_break_page(_ws_module):
    out = _run(_ws_module, action="go", failStorage=True, dom={"urls": "https://example.com/a", "mode": "batch"})
    assert out["rec"]["fetch"], "запрос всё равно уходит"
    assert json.loads(out["rec"]["fetch"][0]["body"])["batched"] is True


@needs_node
def test_js_job_list_shows_batched_and_resumed_tags(_ws_module):
    jobs = [
        {"id": "aa11", "kind": "local", "path": "C:\\\\x\\\\a.mp3", "status": "queued", "progress": 0,
         "stage": "", "batched": True, "resumed": 1, "outputs": [], "errors": []},
        {"id": "bb22", "kind": "local", "path": "C:\\\\x\\\\b.mp3", "status": "done", "progress": 100,
         "stage": "", "batched": False, "resumed": 0, "outputs": [], "errors": [], "language": "ru",
         "duration": 60},
    ]
    out = _run(_ws_module, action="poll", jobs=jobs)
    html = out["jobsHtml"]
    assert "пакетно" in html and "продолжена после перезапуска" in html
    assert html.count("продолжена после перезапуска") == 1
    assert html.count("пакетно") == 1
    assert "a.mp3" in html and "b.mp3" in html  # both rows rendered


@needs_node
def test_js_tags_absent_for_plain_jobs(_ws_module):
    jobs = [{"id": "cc33", "kind": "local", "path": "C:\\\\x\\\\c.mp3", "status": "queued", "progress": 0,
             "stage": "", "outputs": [], "errors": []}]
    out = _run(_ws_module, action="poll", jobs=jobs)
    assert "пакетно" not in out["jobsHtml"] and "продолжена" not in out["jobsHtml"]


# ---- review fixes

def test_permanent_error_is_not_retried(web, _ws_module, state):
    """A deleted video / unsupported link — straight to errors, without the 30+60+90 s pauses."""
    web.fail_download[ITEMS[1]["rel"]] = [RuntimeError("yt-dlp/ffmpeg: ERROR: Video unavailable")]
    job = live_url("perm1")
    ORIG_RUN_URL(job)
    assert web.sleeps == []
    assert web.downloads.count(ITEMS[1]["rel"]) == 1
    assert job["status"] == "done" and len(job["errors"]) == 1


@pytest.mark.parametrize("err", [
    ConnectionError("x"), TimeoutError("x"),
    RuntimeError("ffmpeg: Connection timed out"), RuntimeError("HTTP Error 503: Service Unavailable"),
    RuntimeError("[WinError 10054] удалённый хост принудительно разорвал соединение"),
])
def test_network_errors_are_recognized(_ws_module, err):
    assert _ws_module.is_network_error(err)


@pytest.mark.parametrize("err", [
    RuntimeError("По ссылке не найдено аудио или видео"), RuntimeError("Нет звука: x"),
    RuntimeError("Для ссылок нужен ffmpeg (FFMPEG_PATH или PATH)"), ValueError("bad"),
])
def test_permanent_errors_are_not_network(_ws_module, err):
    assert not _ws_module.is_network_error(err)


def test_interrupts_reset_after_progress(web, _ws_module, state, monkeypatch):
    """MAX_RESUMES counts interruptions in a row: the counter resets after each finished file of a folder."""
    ws = _ws_module
    monkeypatch.setattr(config, "MAX_RESUMES", 1)
    web.crash_on = ITEMS[1]["rel"]
    job = live_url("int1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1          # 1st interruption: within the limit
    j = ws.JOBS["int1"]
    web.crash_on = ITEMS[3]["rel"]
    with pytest.raises(Crash):
        ORIG_RUN_URL(j)                    # progress made (files 2 and 3), then another failure
    assert j["interrupts"] == 0
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1          # 1 in a row again, not 2 — the job continues
    j = ws.JOBS["int1"]
    assert j["status"] == "queued" and j["resumed"] == 2 and j["interrupts"] == 1


def test_give_up_drops_internal_state(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [url_job_dict("g1", status="running", resumed=config.MAX_RESUMES,
                                          resume={"done": ["x"]}, planned_outputs=["a"])])
    ws.restore_jobs()
    j = ws.JOBS["g1"]
    assert j["status"] == "error" and "resume" not in j and "planned_outputs" not in j


def test_case_insensitive_stems_survive_restart(web, _ws_module, state):
    """"Intro" and "intro" in one folder: after a restart the second does not overwrite the first."""
    ws = _ws_module
    web.items = [{"rel": "V/Intro.mp3", "url": "https://x.example/a"},
                 {"rel": "V/intro.mp3", "url": "https://x.example/b"}]
    web.crash_on = "V/intro.mp3"
    job = live_url("case1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    ws.restore_jobs()
    j = ws.JOBS["case1"]
    ORIG_RUN_URL(j)
    with zipfile.ZipFile(j["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == ["V/Intro.md", "V/Intro.srt", "V/intro (2).md", "V/intro (2).srt"]


def test_partial_outputs_of_interrupted_run_are_replaced(state, _ws_module, monkeypatch, tmp_path):
    """A failure mid-write: the partial file is deleted, the result is written under the same name, no duplicate."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    started = datetime.now() - timedelta(minutes=5)
    partial = out / "lecture.md"
    _touch(partial)  # the .srt did not get written
    job = job_dict("part1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1,
                   started=started.isoformat(timespec="seconds"),
                   planned_outputs=[str(partial), str(out / "lecture.srt")])
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert sorted(Path(x).name for x in job["outputs"]) == ["lecture.md", "lecture.srt"]
    assert sorted(x.name for x in out.iterdir()) == ["lecture.md", "lecture.srt"]


def test_public_copies_job_before_filtering(_ws_module):
    job = {"id": "x", "resume": {}, "planned_outputs": [], "status": "done"}
    pub = _ws_module.public(job)
    assert pub == {"id": "x", "status": "done"} and "resume" in job


def test_batched_keeps_segment_timestamps(_ws_module, monkeypatch):
    """Batched mode asks for timestamps inside chunks (otherwise SRT gets 30 s blocks)."""
    ws = _ws_module
    calls = []

    class FakePipe:
        def __init__(self, model):
            pass

        def transcribe(self, audio, **kw):
            calls.append(kw)
            return iter([]), SimpleNamespace(duration=1.0, language="ru")

    slot = {"model": object(), "batched": None}
    monkeypatch.setattr(models_mod.manager, "acquire", lambda name: slot)
    monkeypatch.setattr(models_mod.manager, "release", lambda s: None)
    monkeypatch.setattr(transcribe_mod, "pick_language", lambda m, a, l: "ru")
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", FakePipe)
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True)
    assert calls[0]["without_timestamps"] is False and calls[0]["vad_filter"] is True
