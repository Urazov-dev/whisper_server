"""Summary through the local text model (llama-server, profile qwen-text) and its integration.

Offline and fast: llama-server is replaced by an HTTP server on 127.0.0.1 (random port, no system
proxy), the PowerShell start and stop scripts by the TextLLM._script stub, Whisper, yt-dlp and network
by stubs. Ports 8080 / 9000 / 9100 are not touched, no model is loaded, the GPU is not used.
httpx is not installed: endpoints are checked through ASGI directly (the asgi_call helper)."""
import asyncio
import importlib
import itertools
import json
import random
import re
import shutil
import socket
import subprocess
import threading
import warnings
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from app.transcription import models as models_mod
import app.summary.llm as llm_mod
import app.summary.summarize as summ
from app import config
from app import api
from app.transcription import audio as audio_mod
from app.jobs import runners, url_job
from app.jobs import store
from app.jobs import summary_step
from app.transcription import transcribe as transcribe_mod
from app.jobs import worker as worker_mod

_WS = importlib.import_module("whisper_server")
ORIG_RUN_LOCAL = runners.run_local_job
ORIG_RUN_URL = url_job.run_url_job
ORIG_RUN_MD = importlib.import_module("app.jobs.md_summary").run_md_job

AUDIO = np.zeros(16000, dtype=np.float32)
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node не найден — тесты страницы пропущены")

META = {"model": "large-v3", "task": "transcribe", "source": "lec.mp3", "language_mode": None,
        "prompt_source": None, "hotwords_source": None}


def _segs():
    return [SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
            SimpleNamespace(start=2.0, end=4.0, text="hello world")]


# ============================================================ fake llama-server

class FakeLLM:
    """llama-server behaviour: which profiles are up, busy state, streamed answer, errors."""

    def __init__(self):
        self.models = ["qwen-text"]    # None: the server does not answer (503)
        self.n_ctx = 8192              # None: the /v1/models response has no n_ctx
        self.busy = False
        self.busy_seq = []             # /slots answers in turn, then self.busy
        self.slots_code = 200
        self.reply = ["Тезисы", " готовы"]
        self.chat_code = 200
        self.before_stream = None      # called in the server thread before the answer
        self.after_reply = []          # lines after the last chunk, before [DONE]
        self.after_done = []           # lines after [DONE] — the client must not read them
        self.requests = []             # (path, body) of every POST
        self.start_code, self.start_text = 0, ""
        self.start_loads = True        # the start script brings up qwen-text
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
        if self.path == "/v1/models":
            if st.models is None:
                return self._json(503, {"error": "unavailable"})
            meta = {"n_ctx": st.n_ctx} if st.n_ctx else {}
            return self._json(200, {"data": [{"id": m, "meta": meta} for m in st.models]})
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


def sleep_in_this_thread(monkeypatch):
    """Patch time.sleep for the test's own thread only and return the list of its pauses. Background threads
    (the job worker, the retry loop, model reapers) keep the real sleep: with a global no-op they spun and filled
    the list with their own 0.5 / 5 s pauses (195666 entries instead of 2 in one full run)."""
    real, me, calls = time.sleep, threading.current_thread(), []

    def sleep(s):
        if threading.current_thread() is me:
            calls.append(s)
        else:
            real(s)

    monkeypatch.setattr(time, "sleep", sleep)
    return calls


def settle_llm(timeout=10):
    """Wait until no request of an earlier test is still inside llm.using()/chat() (a worker thread may finish
    a moment after the test ends), then start from 0. Plain assignment on purpose: monkeypatching the counter
    would restore a value taken while such a thread was inside, and leave active=1 for every later test."""
    deadline = time.time() + timeout
    while llm_mod.llm.active > 0 and time.time() < deadline:
        time.sleep(0.02)
    if llm_mod.llm.active > 0:
        warnings.warn(f"llm.active={llm_mod.llm.active} after {timeout} s: a thread of an earlier test is stuck in the LLM")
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
    monkeypatch.setattr(urllib.request, "_opener",
                        urllib.request.build_opener(urllib.request.ProxyHandler({})))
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


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ============================================================ job and endpoint helpers

class FakeManager:
    """ModelManager stub: only a counter of Whisper unloads."""

    def __init__(self):
        self.unloads = 0

    def unload(self, *a, **kw):
        self.unloads += 1
        return []

    def status(self):
        return {}


def make_job(ws, out_dir=None, formats=("md",), lang="en", **kw):
    """A job for job_summary / run_* (a dict as from enqueue_*)."""
    job = {"id": uuid.uuid4().hex[:8], "status": "running", "formats": list(formats), "summary": True,
           "summary_lang": lang, "summary_outputs": [], "stage": "", "output_dir": str(out_dir or ""),
           "path": "C:\\media\\lec.mp3", "kind": None}
    job.update(kw)
    return job


def put_job(ws, **kw):
    """A ready entry in JOBS (the state the job would reach by itself)."""
    base = {"id": uuid.uuid4().hex[:8], "path": "C:\\media\\lec.mp3", "status": "done", "progress": 100,
            "model": "large-v3", "language": "ru", "task": "transcribe", "prompt": None, "prompt_source": None,
            "hotwords": None, "hotwords_source": None, "vad_filter": True, "formats": ["md"],
            "output_dir": None, "overwrite": False, "outputs": [], "duration": 1.0, "error": None,
            "created": "2026-12-01T10:00:00", "started": None, "finished": None, "source": "local",
            "batched": False, "resumed": 0, "summary": False, "summary_lang": "en", "summary_outputs": [],
            "stage": ""}
    base.update(kw)
    with ws.JOBS_LOCK:
        ws.JOBS[base["id"]] = base
    return base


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
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": raw_path, "raw_path": raw_path.encode(), "root_path": "",
             "query_string": qs.encode(), "headers": headers, "client": ("127.0.0.1", 5555),
             "server": ("testserver", 80)}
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


def multipart(fields=None, files=()):
    """files: (field name, file name, bytes). Returns (body, content-type)."""
    b = "----whisperSummaryBoundary"
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    for field, fname, data in files:
        parts.append((f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{fname}"\r\n'
                      "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8") + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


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


def fake_transcribe(gates=None, calls=None):
    """transcribe_audio stub. gates: {job label substring: Event} — wait before transcribing."""
    def fake(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
             progress=None, label="", hotwords=None, batched=False, should_stop=None, **kw):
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
    mgr = FakeManager()
    monkeypatch.setattr(models_mod, "manager", mgr)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    env = SimpleNamespace(mgr=mgr, unloads=unloads, llm=llm_srv, tmp=tmp_path, calls=[], gates={})
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe(env.gates, env.calls))
    return env


def enqueue_local(ws, env, name, summary=True, lang="en", formats=("md",)):
    job, ev = ws.enqueue_job(env.tmp / name, env.tmp / "out", "large-v3", list(formats), "ru", "transcribe",
                             None, None, None, None, summary=summary, summary_lang=lang)
    return job, ev


@pytest.fixture
def url_env(ws, real_runners, llm_srv, monkeypatch, tmp_path):
    """Links: item list and download are stubs; Whisper and unloads are stubs."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    mgr = FakeManager()
    monkeypatch.setattr(models_mod, "manager", mgr)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    env = SimpleNamespace(mgr=mgr, unloads=unloads, llm=llm_srv, tmp=tmp_path, items=[], title="Курс")

    def list_url_items(url):
        return env.title, [dict(i) for i in env.items]

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    return env


def day_dir(ws):
    return Path(config.INBOX_DIR) / time.strftime("%Y-%m-%d")


# ============================================================ 1. TextLLM.ensure

def test_ensure_model_loaded_sends_nothing(ws, llm_srv):
    llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_server_down_starts_profile(ws, llm_srv):
    llm_srv.models = None
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.START]  # nothing to stop
    assert llm_srv.models == ["qwen-text"]


def test_ensure_empty_profile_list_starts_without_stop(ws, llm_srv):
    llm_srv.models = []
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.START]


def test_ensure_start_failure_reports_code_and_tail(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 3
    llm_srv.start_text = "x" * 1000 + " CUDA out of memory"
    with pytest.raises(RuntimeError) as e:
        llm_mod.llm.ensure()
    assert "код 3" in str(e.value)
    assert "CUDA out of memory" in str(e.value)
    assert len(str(e.value)) < 500  # only the tail of the output goes into the error


def test_ensure_start_ok_but_model_missing_raises(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_loads = False  # the script returned 0, but qwen-text did not appear on the port
    with pytest.raises(RuntimeError, match="не удалось запустить qwen-text"):
        llm_mod.llm.ensure()


def test_ensure_other_profile_is_refused_untouched(ws, llm_srv):
    llm_srv.models = ["qwen-coder"]
    with pytest.raises(RuntimeError, match="qwen-coder"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_mixed_with_foreign_profile_is_refused(ws, llm_srv):
    llm_srv.models = ["qwen-vision", "qwen-coder"]
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []  # vision is not stopped: another profile is next to it


def test_ensure_idle_switchable_profile_is_stopped_then_started(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    llm_srv.busy = False
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    assert llm_srv.models == ["qwen-text"]


def test_ensure_busy_switchable_profile_is_refused(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    llm_srv.busy = True
    with pytest.raises(RuntimeError, match="занят работой"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_custom_switchable_list(ws, llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_SWITCHABLE", ["qwen-x"])
    llm_srv.models = ["qwen-x"]
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    llm_srv.models = ["qwen-vision"]  # no longer in the list — left alone
    llm_srv.scripts.clear()
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


# ============================================================ 2. TextLLM.chat

def test_chat_joins_deltas_and_strips(ws, llm_srv):
    llm_srv.reply = ["  Привет", ", мир  "]
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "Привет, мир"


def test_chat_ignores_noise_lines(ws, llm_srv):
    llm_srv.reply = ["Ответ"]
    llm_srv.after_reply = [": keep-alive", "event: ping", "data: {не json", 'data: {"choices": []}',
                           'data: {"choices": [{"delta": null}]}', 'data: {"choices": [{"delta": {"content": null}}]}',
                           ""]
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "Ответ"


def test_chat_stops_reading_at_done_marker(ws, llm_srv):
    llm_srv.reply = ["конец"]
    llm_srv.after_done = ['data: {"choices": [{"delta": {"content": " ЛИШНЕЕ"}}]}']
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "конец"


def test_chat_request_body_fields(ws, llm_srv):
    msgs = [{"role": "system", "content": "сис"}, {"role": "user", "content": "Текст «кавычки» 2–4"}]
    llm_mod.llm.chat(msgs)
    path, body = llm_srv.requests[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == llm_mod.LLM_MODEL and body["stream"] is True
    assert body["max_tokens"] == llm_mod.LLM_MAX_TOKENS
    assert body["messages"] == msgs  # Cyrillic and special characters in full


def test_chat_stop_before_request_sends_nothing(ws, llm_srv):
    with pytest.raises(ws.JobStopped):
        llm_mod.llm.chat([{"role": "user", "content": "x"}], should_stop=lambda: True)
    assert llm_srv.requests == []
    assert llm_mod.llm.active == 0


def test_chat_stop_mid_stream_raises_and_releases(ws, llm_srv):
    llm_srv.reply = ["a", "b", "c", "d"]
    calls = itertools.count()
    with pytest.raises(ws.JobStopped):
        # 1st call — before the request (no), then per line; stop on the second line
        llm_mod.llm.chat([{"role": "user", "content": "x"}], should_stop=lambda: next(calls) >= 2)
    assert llm_mod.llm.active == 0


def test_chat_http_error_propagates_and_releases(ws, llm_srv):
    llm_srv.chat_code = 500
    with pytest.raises(urllib.error.HTTPError):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert llm_mod.llm.active == 0


def test_chat_connection_refused_propagates_and_releases(ws, monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(urllib.request.ProxyHandler({})))
    monkeypatch.setattr(llm_mod, "LLM_URL", f"http://127.0.0.1:{closed_port()}")
    settle_llm()
    with pytest.raises(OSError):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert llm_mod.llm.active == 0


def test_chat_counts_active_while_streaming(ws, llm_srv):
    seen = {}

    def during():
        seen["active"] = llm_mod.llm.active
        seen["unload"] = llm_mod.llm.unload_if_idle()  # from the same server thread: the client waits for the answer

    llm_srv.before_stream = during
    llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert seen == {"active": 1, "unload": False}
    assert llm_srv.scripts == []  # the unload did not touch a model someone is using


def test_chat_concurrent_calls_all_answer_and_counter_returns_to_zero(ws, llm_srv):
    results, errors = [], []

    def worker(i):
        try:
            results.append(llm_mod.llm.chat([{"role": "user", "content": f"запрос {i}"}]))
        except Exception as e:  # pragma: no cover - ends up in the assert below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert results == ["Тезисы готовы"] * 6
    assert len(llm_srv.requests) == 6
    assert llm_mod.llm.active == 0


# ============================================================ 3. TextLLM.unload_if_idle

def test_unload_idle_qwen_text_runs_stop_script(ws, llm_srv):
    assert llm_mod.llm.unload_if_idle() is True
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_other_profile_only_is_not_touched(ws, llm_srv):
    llm_srv.models = ["qwen-coder"]
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_switchable_profile_is_not_touched(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_server_down_is_noop(ws, llm_srv):
    llm_srv.models = None
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_refused_while_our_request_active(ws, llm_srv):
    llm_mod.llm.active = 1
    try:
        assert llm_mod.llm.unload_if_idle() is False
    finally:
        llm_mod.llm.active = 0
    assert llm_srv.scripts == []


def test_unload_waits_while_other_client_busy_then_unloads(ws, llm_srv, monkeypatch):
    sleeps = sleep_in_this_thread(monkeypatch)
    llm_srv.busy_seq = [True, True]  # busy twice, then free
    assert llm_mod.llm.unload_if_idle() is True
    assert len(sleeps) == 2
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_gives_up_when_busy_all_the_time(ws, llm_srv, monkeypatch):
    sleeps = sleep_in_this_thread(monkeypatch)
    llm_srv.busy = True
    assert llm_mod.llm.unload_if_idle() is False
    assert len(sleeps) == 10  # no more than five seconds of waiting
    assert llm_srv.scripts == []


def test_unload_stop_script_failure_returns_false(ws, llm_srv):
    llm_srv.stop_code = 1
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_async_swallows_exceptions(ws, monkeypatch):
    done = threading.Event()

    def boom():
        done.set()
        raise RuntimeError("stop script exploded")

    monkeypatch.setattr(llm_mod.llm, "unload_if_idle", boom)
    worker_mod.unload_llm_async()
    assert done.wait(5), "фоновая выгрузка не запустилась"


# ============================================================ 4. splitting and summarize_md

def test_chunk_short_text_is_one_part(ws):
    assert summ._chunk_text("короткий текст", 100) == ["короткий текст"]


def test_chunk_empty_text_gives_no_parts(ws):
    assert summ._chunk_text("", 100) == []


def test_chunk_packs_paragraphs_under_limit_without_losing_any(ws):
    paras = [f"абзац {i} " + "я" * 21 for i in range(6)]  # 30 characters each
    chunks = summ._chunk_text("\n\n".join(paras), 100)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 2                        # three paragraphs per part: 30+2+30+2+30 = 94
    assert [p for c in chunks for p in c.split("\n\n")] == paras


def test_chunk_oversized_paragraph_is_hard_split(ws):
    para = "а" * 250
    chunks = summ._chunk_text(para, 100)
    assert [len(c) for c in chunks] == [100, 100, 50]
    assert "".join(chunks) == para


def test_chunk_oversized_paragraph_flushes_previous_part_first(ws):
    big = "б" * 250
    chunks = summ._chunk_text("short\n\n" + big, 100)
    assert chunks[0] == "short"
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks[1:]) == big


def test_chunk_paragraph_exactly_at_limit_not_split(ws):
    para = "в" * 100
    assert summ._chunk_text(para, 100) == [para]
    assert summ._chunk_text(para + "\n\nx", 100) == [para, "x"]


def test_chunk_property_no_text_lost_for_many_limits(ws):
    rng = random.Random(7)
    paras = ["".join(rng.choice("абвгд ab.,") for _ in range(rng.randint(1, 300))) for _ in range(120)]
    text = "\n\n".join(paras)
    norm = re.sub(r"\s", "", text)
    for limit in (50, 97, 500, 5000):
        chunks = summ._chunk_text(text, limit)
        assert all(len(c) <= limit for c in chunks), limit
        assert re.sub(r"\s", "", "".join(chunks)) == norm, limit


def test_summarize_single_part_one_request_en(ws, llm_srv):
    out = ws.summarize_md("# Расшифровка\n\n[00:00:01] Привет", "en")
    assert out == "Тезисы готовы"
    assert len(llm_srv.requests) == 1
    msgs = llm_srv.requests[0][1]["messages"]
    assert msgs[0]["role"] == "system" and "always write the summary in English" in msgs[0]["content"]
    assert "[00:00:01] Привет" in msgs[1]["content"]


def test_summarize_ru_prompt_and_other_lang_gets_english_prompt_with_language(ws, llm_srv):
    ws.summarize_md("текст", "ru")
    assert "конспект всегда пиши по-русски" in llm_srv.requests[-1][1]["messages"][0]["content"]
    ws.summarize_md("текст", "fr")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in the transcript's language (ISO code 'fr')" in sys_msg
    assert "always write the summary in English" not in sys_msg


def test_summarize_multi_part_map_then_merge(ws, llm_srv, monkeypatch):
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 200)
    llm_srv.n_ctx = None  # the limit is SUMMARY_CHUNK_CHARS as is
    md = "\n\n".join(f"абзац {i:02d} " + "ж" * 81 for i in range(5))  # 90 characters each
    out = ws.summarize_md(md, "en")
    assert out.count("Тезисы готовы") == 4         # shared sections + three parts, nothing lost
    reqs = [b["messages"][1]["content"] for _, b in llm_srv.requests]
    assert len(reqs) == 4                          # 3 parts of 2+2+1 paragraphs and a merge
    assert "This is part 1 of 3" in reqs[0] and "This is part 3 of 3" in reqs[2]
    merge = reqs[3]
    assert merge.startswith(summ.SUMMARY_PROMPTS["en"]["merge"])
    assert merge.count("Тезисы готовы") == 3


def test_summarize_limit_from_n_ctx(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 8192
    ws.summarize_md("коротко")
    assert seen == [int((8192 - llm_mod.LLM_MAX_TOKENS - 1500) * 2.5)]  # (8192 - 4096 - 1500) * 2.5 = 6490 with the default settings


def test_summarize_small_n_ctx_has_floor_of_4000(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 2048
    ws.summarize_md("коротко")
    assert seen == [4000]


def test_summarize_huge_n_ctx_capped_by_chunk_chars(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = 1_000_000
    ws.summarize_md("коротко")
    assert seen == [summ.SUMMARY_CHUNK_CHARS]


def test_summarize_missing_n_ctx_uses_default_limit(ws, llm_srv, monkeypatch):
    seen = []
    real = summ._chunk_text
    monkeypatch.setattr(summ, "_chunk_text", lambda text, limit: (seen.append(limit), real(text, limit))[1])
    llm_srv.n_ctx = None
    ws.summarize_md("коротко")
    assert seen == [summ.SUMMARY_CHUNK_CHARS]


def test_summarize_ensure_failure_sends_no_chat(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 2
    with pytest.raises(RuntimeError):
        ws.summarize_md("текст")
    assert llm_srv.requests == []


def test_summarize_long_transcript_maps_every_part(ws, llm_srv):
    paras = [f"[00:{i // 60:02d}:{i % 60:02d}] маркер M{i:04d} " + "т" * 80 for i in range(2600)]
    md = "\n\n".join(paras)  # ~260k characters: several parts of 60k
    ws.summarize_md(md, "ru")
    part_reqs = [b["messages"][1]["content"] for _, b in llm_srv.requests[:-1]]
    merge_req = llm_srv.requests[-1][1]["messages"][1]["content"]
    assert len(part_reqs) >= 4
    assert all(len(p) < summ.SUMMARY_CHUNK_CHARS + 1000 for p in part_reqs)
    joined = "\n".join(part_reqs)
    missing = [i for i in range(2600) if f"M{i:04d}" not in joined]
    assert missing == []
    assert merge_req.startswith(summ.SUMMARY_PROMPTS["ru"]["merge"])


def test_summarize_empty_transcript_still_one_request(ws, llm_srv):
    assert ws.summarize_md("", "en") == "Тезисы готовы"
    assert len(llm_srv.requests) == 1


# ============================================================ 5. write_summary

def test_write_three_formats_en(ws, tmp_path):
    paths = ws.write_summary("Тезис 1\n- пункт", tmp_path, "lec", ["md", "txt", "json"], "en", "lec.mp3")
    names = sorted(Path(p).name for p in paths)
    assert names == ["summary_lec.json", "summary_lec.md", "summary_lec.txt"]
    md = (tmp_path / "summary_lec.md").read_text(encoding="utf-8")
    assert md.startswith("# Summary: lec.mp3\n\n") and "Тезис 1" in md
    assert (tmp_path / "summary_lec.txt").read_text(encoding="utf-8") == "Тезис 1\n- пункт\n"
    data = json.loads((tmp_path / "summary_lec.json").read_text(encoding="utf-8"))
    assert data == {"source": "lec.mp3", "language": "en", "summary": "Тезис 1\n- пункт"}


def test_write_ru_title_and_raw_cyrillic_in_json(ws, tmp_path):
    ws.write_summary("Итог", tmp_path, "лекция", ["md", "json"], "ru", "Лекция.mp3")
    assert (tmp_path / "summary_лекция.md").read_text(encoding="utf-8").startswith("# Саммари: Лекция.mp3")
    raw = (tmp_path / "summary_лекция.json").read_text(encoding="utf-8")
    assert "Итог" in raw and "\\u" not in raw  # ensure_ascii=False


def test_write_srt_vtt_only_falls_back_to_md(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", ["srt", "vtt"], "en", "a.mp3")
    assert [Path(p).name for p in paths] == ["summary_a.md"]


def test_write_empty_formats_falls_back_to_md(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", [], "en", "a.mp3")
    assert [Path(p).name for p in paths] == ["summary_a.md"]


def test_write_skips_subtitle_formats_in_mixed_list(ws, tmp_path):
    paths = ws.write_summary("x", tmp_path, "a", ["srt", "md", "json"], "en", "a.mp3")
    assert sorted(Path(p).name for p in paths) == ["summary_a.json", "summary_a.md"]


def test_write_stem_with_spaces_cyrillic_and_parentheses(ws, tmp_path):
    stem = "Лекция 1 (часть 2) final"
    paths = ws.write_summary("x", tmp_path, stem, ["md"], "en", "src")
    assert Path(paths[0]).name == f"summary_{stem}.md"
    assert Path(paths[0]).is_file()


def test_write_overwrites_previous_summary(ws, tmp_path):
    ws.write_summary("старый текст", tmp_path, "a", ["txt"], "en", "a.mp3")
    ws.write_summary("новый", tmp_path, "a", ["txt"], "en", "a.mp3")
    assert (tmp_path / "summary_a.txt").read_text(encoding="utf-8") == "новый\n"


def test_write_windows_source_path_kept_in_json(ws, tmp_path):
    src = "C:\\media\\лекции\\день 1.mp4"
    ws.write_summary("x", tmp_path, "a", ["json"], "en", src)
    assert json.loads((tmp_path / "summary_a.json").read_text(encoding="utf-8"))["source"] == src


def test_write_one_megabyte_summary(ws, tmp_path):
    text = "тезис " * 170_000  # ~1 MB
    paths = ws.write_summary(text, tmp_path, "big", ["md"], "en", "big.mp3")
    assert Path(paths[0]).stat().st_size > 1_000_000


# ============================================================ 6. job_summary

def test_job_summary_success_returns_files_and_sets_stage(ws, llm_srv, tmp_path):
    job = make_job(ws, tmp_path, formats=("md", "srt"), lang="ru")
    paths = summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec",
                           "lec.mp3")
    assert [Path(p).name for p in paths] == ["summary_lec.md"]
    assert "summary_error" not in job
    assert job["stage"] == "делаю саммари: lec.mp3"


def test_job_summary_empty_answer_is_error_not_exception(ws, llm_srv, tmp_path):
    llm_srv.reply = ["   "]
    job = make_job(ws, tmp_path)
    paths = summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert paths == []
    assert job["summary_error"] == "модель вернула пустой ответ"
    assert not list(tmp_path.glob("summary_*"))


def test_job_summary_llm_error_keeps_job_running(ws, llm_srv, tmp_path):
    llm_srv.chat_code = 500
    job = make_job(ws, tmp_path)
    paths = summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert paths == [] and job["summary_error"]


def test_job_summary_start_failure_message_reaches_job(ws, llm_srv, tmp_path):
    llm_srv.models = None
    llm_srv.start_code = 5
    job = make_job(ws, tmp_path)
    summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert "код 5" in job["summary_error"]


def test_job_summary_stop_during_llm_error_becomes_jobstopped(ws, llm_srv, tmp_path):
    llm_srv.chat_code = 500
    job = make_job(ws, tmp_path, stop_requested=True)
    with pytest.raises(ws.JobStopped):
        summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert "summary_error" not in job


def test_job_summary_stop_in_stream_propagates(ws, llm_srv, tmp_path):
    job = make_job(ws, tmp_path)
    llm_srv.before_stream = lambda: job.__setitem__("stop_requested", True)
    with pytest.raises(ws.JobStopped):
        summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert "summary_error" not in job


# ============================================================ 7. file jobs (worker and run_local_job)

def test_local_summary_success_writes_transcript_and_summary(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", lang="en")
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    out = local_env.tmp / "out"
    assert (out / "lec.md").is_file()
    summ = out / "summary_lec.md"
    assert summ.is_file() and "Тезисы готовы" in summ.read_text(encoding="utf-8")
    assert job["summary_outputs"] == [str(summ)]
    assert str(out / "lec.md") in job["outputs"] and str(summ) in job["outputs"]
    assert "summary_error" not in job
    assert local_env.unloads == [1]  # the last job with a summary — the model is unloaded


def test_local_summary_llm_error_keeps_transcript(ws, local_env):
    local_env.llm.chat_code = 500
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert job["status"] == "done"
    assert (local_env.tmp / "out" / "lec.md").is_file()
    assert job["summary_outputs"] == []
    assert job["summary_error"]
    assert all(not Path(o).name.startswith("summary_") for o in job["outputs"])


def test_local_summary_start_failure_keeps_transcript(ws, local_env):
    local_env.llm.models = None
    local_env.llm.start_code = 1
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert job["status"] == "done"
    assert "не удалось запустить" in job["summary_error"]


def test_local_summary_ru_title_and_lang(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", lang="ru")
    assert ev.wait(10)
    text = (local_env.tmp / "out" / "summary_lec.md").read_text(encoding="utf-8")
    assert text.startswith("# Саммари: lec.mp3")
    assert "конспект всегда пиши по-русски" in local_env.llm.requests[0][1]["messages"][0]["content"]


def test_local_summary_with_srt_only_output_gives_md_summary(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", formats=("srt",))
    assert ev.wait(10)
    assert job["status"] == "done"
    assert [Path(o).name for o in job["summary_outputs"]] == ["summary_lec.md"]


def test_local_job_without_summary_never_calls_llm(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", summary=False)
    assert ev.wait(10)
    assert job["status"] == "done"
    assert local_env.llm.requests == [] and local_env.llm.scripts == []
    assert local_env.unloads == []  # without a summary there is nothing to unload


def test_local_stop_during_summary_stops_unloads_both_models(ws, local_env):
    bind = stop_when_chatting(local_env.llm)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    bind(job)
    assert ev.wait(10)
    assert job["status"] == "stopped"
    assert local_env.mgr.unloads == 1       # Whisper unloaded
    assert local_env.unloads == [1]         # and the text model too
    assert llm_mod.llm.active == 0
    assert "summary_error" not in job


def _idle_worker(ws):
    # the shared worker may still be finishing the previous test's job — its unload does not belong here
    for _ in range(200):
        if not any(j["status"] in ("running", "queued") for j in ws.JOBS.values()):
            break
        time.sleep(0.05)


def test_local_batch_summaries_after_all_transcripts(ws, local_env, wait_for):
    """Batch (variant A): the first job's summary waits until the second is transcribed; before the summary
    Whisper is unloaded, the text model is restarted fully on the GPU; the LLM unload comes after the last one."""
    _idle_worker(ws)
    local_env.unloads.clear()
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"first.mp3": ev1, "second.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "first.mp3")
    j2, e2 = enqueue_local(ws, local_env, "second.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    assert j1["progress"] == 50 and j1["outputs"] and j1["transcript_done"]
    assert not e1.is_set() and local_env.llm.requests == []    # the summary has not started yet
    assert local_env.mgr.unloads == 0                          # the second job needs Whisper
    ev2.set()
    assert e1.wait(10) and j1["status"] == "done", j1.get("error")
    assert local_env.unloads == []                              # the second still waits for its summary
    assert e2.wait(10) and j2["status"] == "done", j2.get("error")
    assert local_env.unloads == [1]
    assert local_env.mgr.unloads >= 1                           # Whisper unloaded before the summary
    assert local_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]  # restart fully on the GPU — once
    assert "summary_deferred" not in j1 and "summary_deferred" not in j2
    assert any(Path(x).name.startswith("summary_") for x in j1["outputs"])


def test_local_single_summary_not_deferred_and_no_gpu_restart(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "summary_deferred" not in job
    assert local_env.mgr.unloads == 0 and local_env.llm.start_args == []


def test_local_deferred_job_stopped_in_queue_reruns_summary_only(ws, local_env, wait_for):
    _idle_worker(ws)
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"a.mp3": ev1, "b.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "a.mp3")
    j2, e2 = enqueue_local(ws, local_env, "b.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    worker_mod.stop(j1["id"])
    assert j1["status"] == "stopped"
    ev2.set()
    assert e2.wait(10) and j2["status"] == "done", j2.get("error")
    calls = len(local_env.calls)
    worker_mod.rerun(j1["id"])
    wait_for(lambda: j1["status"] in ("done", "error"), timeout=10)
    assert j1["status"] == "done", j1.get("error")
    assert len(local_env.calls) == calls                        # not transcribed again
    assert any(Path(x).name.startswith("summary_") for x in j1["outputs"])


def test_local_failed_summary_still_releases_model_after_job(ws, local_env):
    local_env.llm.chat_code = 500
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert local_env.unloads == [1]


def test_local_restart_mid_summary_must_not_drop_summary(ws, local_env):
    """A crash/restart during the summary: the transcript is already on disk, on resume run_local_job
    considers the job done and exits without the summary. Expected: the summary is made anyway."""
    out = local_env.tmp / "out"
    out.mkdir(parents=True)
    job = make_job(ws, out, formats=("md",), lang="en", id="resume1", resumed=1, path=str(local_env.tmp / "lec.mp3"),
                   model="large-v3", language="ru", task="transcribe", prompt=None, prompt_source=None,
                   hotwords=None, hotwords_source=None, vad_filter=True, overwrite=False, batched=False,
                   output_dir=str(out), status="queued")
    job["started"] = ws.now_iso()
    (out / "lec.md").write_text("# транскрипт\n", encoding="utf-8")  # written after the run started
    job["planned_outputs"] = [str(out / "lec.md")]
    runners.run_local_job(job)
    assert job["status"] == "done"
    assert (out / "summary_lec.md").is_file()
    assert job["summary_outputs"]


def test_stop_then_rerun_duplicates_transcript(ws, local_env, wait_for):
    """A stop during the summary: the transcript is already written. "Run again" transcribes the file again,
    sees the old transcript and writes a second copy with a time stamp. Expected: no duplicate."""
    bind = stop_when_chatting(local_env.llm)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    local_env.llm.before_stream = None
    ws.rerun_job(job["id"])
    wait_for(lambda: job["status"] == "done", msg="повторный запуск")
    names = sorted(p.name for p in (local_env.tmp / "out").glob("lec*.md"))
    assert names == ["lec.md"]


# ============================================================ 8. links (run_url_job)

def url_items(*rels):
    return [{"rel": r, "kind": "yt", "url": f"https://example.com/v/{i}"} for i, r in enumerate(rels)]


def test_url_single_summary_success(ws, url_env):
    url_env.items = url_items("Лекция 1.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    summ = day_dir(ws) / "summary_Лекция 1.md"
    assert summ.is_file()
    assert job["summary_outputs"] == [str(summ)]
    assert summ.read_text(encoding="utf-8").startswith("# Саммари: Лекция 1.mp4")


def test_url_single_summary_error_keeps_transcript(ws, url_env):
    url_env.items = url_items("lec.mp4")
    url_env.llm.chat_code = 500
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    assert ev.wait(10)
    assert job["status"] == "done"
    assert (day_dir(ws) / "lec.md").is_file()
    assert job["summary_error"] and job["summary_outputs"] == []


def test_url_multi_summary_error_goes_to_errors_txt_in_zip(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    url_env.llm.chat_code = 500
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    assert "summary_error" not in job            # in a multi-file job — only in _errors.txt
    assert len(job["errors"]) == 2 and all("summary:" in e for e in job["errors"])
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = z.namelist()
        assert "Курс/a.md" in names and "Курс/b.md" in names
        errs = z.read("_errors.txt").decode("utf-8")
    assert "a.mp4: summary:" in errs and "b.mp4: summary:" in errs


def test_url_multi_success_zip_contains_summaries(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True, summary_lang="en")
    assert ev.wait(10)
    assert job["status"] == "done"
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = set(z.namelist())
    assert {"Курс/a.md", "Курс/b.md", "Курс/summary_a.md", "Курс/summary_b.md"} <= names
    assert "_errors.txt" not in names


def test_url_summary_lang_ru_in_multi_zip(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10)
    with zipfile.ZipFile(job["outputs"][0]) as z:
        assert z.read("Курс/summary_a.md").decode("utf-8").startswith("# Саммари:")


def test_url_stop_during_summary_stops_and_unloads(ws, url_env):
    url_env.items = url_items("lec.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    bind(job)
    assert ev.wait(10)
    assert job["status"] == "stopped"
    assert url_env.mgr.unloads == 1 and url_env.unloads == [1]


def test_url_without_summary_has_no_summary_outputs(ws, url_env):
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False)
    assert ev.wait(10)
    assert job["status"] == "done" and job["summary_outputs"] == []
    assert url_env.llm.requests == []


# ============================================================ 9. LLM between jobs: a race

def test_unload_between_ensure_and_chat_must_not_kill_summary(ws, llm_srv, monkeypatch, tmp_path):
    """A job with a summary passed ensure(), and before the first request (n_ctx) a background unload for a neighbouring
    stopped job stops qwen-text. Expected: the summary is made anyway."""
    real_n_ctx = llm_mod.llm.n_ctx

    def n_ctx_with_neighbour_unload():
        llm_mod.llm.unload_if_idle()          # the background unload slipped in between ensure() and chat()
        return real_n_ctx()

    monkeypatch.setattr(llm_mod.llm, "n_ctx", n_ctx_with_neighbour_unload)
    job = make_job(ws, tmp_path)
    paths = summary_step.job_summary(job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x")
    assert "summary_error" not in job
    assert [Path(p).name for p in paths] == ["summary_lec.md"]


# ============================================================ 10. endpoints (ASGI)

@pytest.mark.parametrize("extra,summary,lang", [
    ({"summary": True, "summary_lang": "ru"}, True, "ru"),
    ({"summary": True, "summary_lang": "fr"}, True, "en"),
    ({"summary": True}, True, "en"),
    ({"summary": True, "summary_lang": "RU"}, True, "en"),   # only exact en | ru
    ({"summary_lang": "ru"}, False, "ru"),                    # without the flag no summary is made
    ({}, False, "en"),
])
def test_url_endpoint_summary_fields(ws, extra, summary, lang):
    body = {"url": "https://example.com/a", **extra}
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body=body)
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is summary
    assert job["summary_lang"] == lang


def test_url_endpoint_summary_lang_null_is_422(ws):
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body={"url": "https://example.com/a", "summary": True,
                                                               "summary_lang": None})
    assert r["status"] == 422


def test_local_endpoint_summary_fields(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "check_allowed_path", lambda p: None)
    f = tmp_path / "lec.mp3"
    f.write_bytes(b"ID3")
    r = asgi_call(ws, "POST", "/v1/local/transcribe",
                  json_body={"path": str(f), "formats": "md", "summary": True, "summary_lang": "ru"})
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is True and job["summary_lang"] == "ru"


def test_upload_endpoint_summary_fields_and_cyrillic_name(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"summary": "true", "summary_lang": "ru", "formats": "md"},
                            files=[("files", "Лекция 1.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is True and job["summary_lang"] == "ru"
    assert job["path"].endswith("Лекция 1.mp3")
    assert any(p.name == "Лекция 1.mp3" for p in (tmp_path / "inbox").rglob("*.mp3"))


def test_upload_endpoint_without_summary_fields(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"formats": "md"}, files=[("files", "a.mp3", b"ID3")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200
    assert r["json"]["jobs"][0]["summary"] is False


def make_done_summary_job(ws, tmp_path, summary_error=None):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    tr, sm = out / "lec.md", out / "summary_lec.md"
    tr.write_text("ТРАНСКРИПТ", encoding="utf-8")
    sm.write_text("САММАРИ", encoding="utf-8")
    return put_job(ws, id=uuid.uuid4().hex[:8], summary=True, summary_lang="ru", output_dir=str(out),
                   outputs=[str(tr), str(sm)], summary_outputs=[str(sm)], summary_error=summary_error)


def test_result_summary_download_and_transcript_separation(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    jid = job["id"]
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "САММАРИ"
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result?fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "ТРАНСКРИПТ"  # the summary does not replace the transcript
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result")
    assert r["body"].decode("utf-8") == "ТРАНСКРИПТ"                       # fmt default — md


@pytest.mark.parametrize("path", [
    "/v1/jobs/{jid}/result?summary=1&fmt=srt",   # no summary in srt
    "/v1/jobs/{jid}/result?summary=1&fmt=json",  # no json summary
    "/v1/jobs/{jid}/result?summary=1&fmt=zip",
    "/v1/jobs/{jid}/result?fmt=json",            # no json transcript
])
def test_result_404_for_missing_kinds(ws, tmp_path, path):
    job = make_done_summary_job(ws, tmp_path)
    r = asgi_call(ws, "GET", path.format(jid=job["id"]))
    assert r["status"] == 404


def test_result_summary_404_when_job_has_no_summary(ws, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "lec.md").write_text("T", encoding="utf-8")
    job = put_job(ws, id="nosum", summary=False, output_dir=str(out), outputs=[str(out / "lec.md")])
    r = asgi_call(ws, "GET", "/v1/jobs/nosum/result?summary=1&fmt=md")
    assert r["status"] == 404
    assert asgi_call(ws, "GET", "/v1/jobs/nosum/result?fmt=md")["status"] == 200


def test_result_summary_404_while_not_done(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    with ws.JOBS_LOCK:
        ws.JOBS[job["id"]]["status"] = "running"
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 404


def test_result_unknown_job_404(ws):
    assert asgi_call(ws, "GET", "/v1/jobs/nope0000/result?summary=1&fmt=md")["status"] == 404


def test_result_summary_file_deleted_from_disk_404(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    Path(job["summary_outputs"][0]).unlink()
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")["status"] == 404


def test_summary_fields_survive_restart(ws, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    job = make_done_summary_job(ws, tmp_path)
    store.save_jobs()
    saved = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    rec = next(j for j in saved["jobs"] if j["id"] == job["id"])
    assert rec["summary"] is True and rec["summary_lang"] == "ru" and rec["summary_outputs"] == job["summary_outputs"]
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert ws.restore_jobs() == 0                # a finished job is not queued
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "САММАРИ"


def test_rerun_clears_summary_error(ws):
    put_job(ws, id="rr1", status="stopped", summary=True, summary_error="старая ошибка")
    r = asgi_call(ws, "POST", "/v1/jobs/rr1/rerun")
    assert r["status"] == 200
    assert "summary_error" not in ws.JOBS["rr1"]


def test_rerun_of_queued_summary_job_is_409(ws):
    put_job(ws, id="rq1", status="queued", summary=True)
    assert asgi_call(ws, "POST", "/v1/jobs/rq1/rerun")["status"] == 409


def _wait_worker_idle(ws):
    """The shared worker may still be finishing the previous test's job — wait so it has no effect."""
    for _ in range(200):
        if not any(j["status"] in ("running", "queued") for j in ws.JOBS.values()):
            break
        time.sleep(0.05)
    time.sleep(0.3)  # the worker may have marked the job done but not yet reached the unload in finally


def test_stop_all_without_running_job_unloads_llm(ws, monkeypatch):
    _wait_worker_idle(ws)
    mgr = FakeManager()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sq1", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopped"] == ["sq1"] and r["json"]["stopping"] == []
    assert calls == [1]
    assert mgr.unloads == 1


def test_stop_all_with_running_job_defers_unload_to_worker(ws, monkeypatch):
    mgr = FakeManager()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sr1", status="running", summary=True, stage="делаю саммари: x")
    put_job(ws, id="sq2", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["json"]["stopping"] == ["sr1"] and r["json"]["stopped"] == ["sq2"]
    assert ws.JOBS["sr1"]["stop_requested"] is True
    assert calls == [] and mgr.unloads == 0  # the worker unloads when it stops the summary


# ============================================================ 11. page (node)

RUNNER_JS = r"""
const fs = require('fs'); const vm = require('vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {fetches: [], xhr: [], alerts: [], errors: []};
const store = Object.assign({}, input.storage || {});
const localStorage = {
  getItem: (k) => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
};
function mkEl(spec) {
  return { id: spec.id || '', value: spec.value !== undefined ? spec.value : '', textContent: '', innerHTML: '',
           title: '', placeholder: '', disabled: false, onclick: null, onchange: null, files: [],
           dataset: spec.dataset || {}, classList: { toggle() {} } };
}
const allEls = input.elements.map(mkEl);
const byId = {};
for (const el of allEls) if (el.id) byId[el.id] = el;
for (const [id, v] of Object.entries(input.values || {})) {
  byId[id] = byId[id] || mkEl({id});
  byId[id].value = v;
}
byId.files = byId.files || mkEl({id: 'files'});
byId.files.files = (input.files || []).map((n) => new File(['x'], n));
function getById(id) { if (!byId[id]) byId[id] = mkEl({id}); return byId[id]; }
const document = {
  title: 'Whisper', documentElement: { lang: 'ru' }, getElementById: getById,
  querySelectorAll(sel) {
    const key = {'[data-i18n]': 'i18n', '[data-i18n-title]': 'i18nTitle', '[data-i18n-ph]': 'i18nPh'}[sel];
    return allEls.filter((e) => e.dataset[key] !== undefined);
  },
};
function resp(status, text) {
  return { ok: status < 400, status, text: async () => text, json: async () => JSON.parse(text) };
}
async function fetch(url, opts) {
  opts = opts || {};
  out.fetches.push({url, method: opts.method || 'GET', headers: opts.headers || {},
                    body: opts.body === undefined ? null : opts.body});
  if (input.netFail) throw new Error('offline');
  if (url === '/v1/jobs') return resp(200, JSON.stringify(input.jobs || []));
  return resp(input.postStatus || 200, input.postText || '{"ok":true}');
}
function XHR() { this.upload = {}; this.headers = {}; this.status = 0; this.responseText = ''; }
XHR.prototype.open = function (m, u) { this.m = m; this.u = u; };
XHR.prototype.setRequestHeader = function (k, v) { this.headers[k] = v; };
XHR.prototype.send = function (body) {
  const form = [];
  if (body && body.entries) for (const [k, v] of body.entries()) form.push([k, typeof v === 'string' ? v : 'file:' + v.name]);
  out.xhr.push({url: this.u, method: this.m, headers: this.headers, form});
  this.status = 200;
  const self = this;
  Promise.resolve().then(() => self.onload && self.onload());
};
const sandbox = {
  document, localStorage, fetch, XMLHttpRequest: XHR, FormData, AbortController, setTimeout, clearTimeout,
  setInterval: () => 0, alert: (m) => out.alerts.push(String(m)),
  console: { log() {}, warn() {}, error: (...a) => out.errors.push(String(a[0] && a[0].message || a[0])) },
  __api: {},
};
vm.createContext(sandbox);
sandbox.__api.all = allEls;
sandbox.__api.byId = byId;
sandbox.__api.store = store;
const tick = () => new Promise((r) => setTimeout(r, 30));
(async () => {
  const code = input.script + '\n;__api.t = (k) => t(k); __api.tStage = (s) => tStage(s);' +
    ' __api.setLang = (l) => setLang(l); __api.submit = (s) => submit(s);' +
    ' __api.I18N = I18N; __api.LANG = () => LANG;';
  vm.runInContext(code, sandbox, {filename: 'page.js'});
  await tick();
  if (input.pre) { vm.runInContext(input.pre, sandbox); await tick(); }
  out.result = vm.runInContext(input.expr, sandbox);
  out.store = store;
  process.stdout.write(JSON.stringify(out));
})().catch((e) => process.stdout.write(JSON.stringify({fatal: String(e && e.stack || e)})));
"""


class _Elements(HTMLParser):
    """Page elements with id or data-i18n attributes (for the mini-DOM in node)."""

    def __init__(self):
        super().__init__()
        self.out = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a or any(k.startswith("data-i18n") for k in a):
            ds = {}
            for k, v in a.items():
                if k.startswith("data-"):
                    parts = k[5:].split("-")
                    ds[parts[0] + "".join(p.capitalize() for p in parts[1:])] = v or ""
            self.out.append({"id": a.get("id") or "", "dataset": ds})


def page_script(html_src):
    scripts = re.findall(r"<script>(.*?)</script>", html_src, re.S)
    assert len(scripts) == 1
    return scripts[0]


def run_page(ws, expr="JSON.stringify(null)", pre="", storage=None, values=None, files=(), jobs=(), **extra):
    p = _Elements()
    p.feed(ws.WEB_PAGE)
    payload = {"script": page_script(ws.WEB_PAGE), "elements": p.out, "storage": storage or {},
               "values": values or {}, "files": list(files), "jobs": list(jobs), "expr": expr, "pre": pre}
    payload.update(extra)
    proc = subprocess.run([NODE, "-e", RUNNER_JS], input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    out = json.loads(proc.stdout.decode("utf-8"))
    assert "fatal" not in out, out.get("fatal")
    return out


def i18n_text(key):
    return f"__api.all.find((e) => e.dataset.i18n === {json.dumps(key)}).textContent"


TEXTS_EXPR = ("JSON.stringify({h1: %s, sum: %s, go: %s, stopall: %s, lang: document.documentElement.lang,"
              " uilang: __api.byId.uilang.value})") % (i18n_text("h1"), i18n_text("sum"), i18n_text("go"),
                                                     i18n_text("stopAll"))

JOB_OK = {"id": "a1", "kind": "local", "path": "C:\\media\\lec.mp4", "status": "done", "progress": 100,
          "outputs": ["C:\\in\\lec.md", "C:\\in\\summary_lec.md"], "summary_outputs": ["C:\\in\\summary_lec.md"],
          "summary": True, "summary_error": None, "language": "ru", "duration": 600, "errors": [],
          "items_total": None, "items_done": 0, "batched": False, "resumed": 0, "reruns": 0,
          "created": "2026-12-06T10:00:00"}
JOB_ERR = {"id": "b2", "kind": "local", "path": "C:\\media\\x.mp4", "status": "done", "progress": 100,
           "outputs": ["C:\\in\\x.md"], "summary_outputs": [], "summary": True, "summary_error": "model down",
           "language": "en", "duration": 60, "errors": [], "items_total": None, "items_done": 0,
           "batched": False, "resumed": 0, "reruns": 0, "created": "2026-12-06T09:00:00"}


@needs_node
def test_page_default_language_is_english(ws):
    out = json.loads(run_page(ws, expr=TEXTS_EXPR)["result"])
    assert out == {"h1": "Whisper — speech to text", "sum": "Summary", "go": "Transcribe",
                   "stopall": "■ Stop all", "lang": "en", "uilang": "en"}


@needs_node
def test_page_stored_ru_renders_russian(ws):
    out = json.loads(run_page(ws, expr=TEXTS_EXPR, storage={"whisperLang": "ru"})["result"])
    assert out == {"h1": "Whisper — распознавание речи", "sum": "Саммари", "go": "Распознать",
                   "stopall": "■ Остановить все", "lang": "ru", "uilang": "ru"}


@needs_node
def test_page_switch_to_ru_and_back_rerenders(ws):
    res = run_page(ws, pre='__api.setLang("ru")', expr=TEXTS_EXPR)
    out = json.loads(res["result"])
    assert out["h1"].startswith("Whisper — распознавание") and out["sum"] == "Саммари"
    assert res["store"]["whisperLang"] == "ru"
    res = run_page(ws, pre='__api.setLang("ru"); __api.setLang("en")', expr=TEXTS_EXPR)
    assert json.loads(res["result"])["sum"] == "Summary"
    assert res["store"]["whisperLang"] == "en"


@needs_node
def test_page_unknown_stored_language_falls_back_to_en(ws):
    res = run_page(ws, expr="JSON.stringify({lang: __api.LANG(), h1: %s})" % i18n_text("h1"),
                   storage={"whisperLang": "de"})
    assert json.loads(res["result"]) == {"lang": "en", "h1": "Whisper — speech to text"}


@needs_node
def test_page_setlang_unknown_code_becomes_en(ws):
    res = run_page(ws, pre='__api.setLang("fr")', expr="JSON.stringify({lang: __api.LANG()})", storage={"whisperLang": "ru"})
    assert json.loads(res["result"]) == {"lang": "en"}


@needs_node
def test_page_t_returns_key_for_unknown_and_translates_known(ws):
    res = run_page(ws, expr='JSON.stringify({u: __api.t("noSuchKey"), k: __api.t("sumTip")})')
    out = json.loads(res["result"])
    assert out["u"] == "noSuchKey"
    assert out["k"].startswith("Transcribe and make a thesis-style summary")


@needs_node
@pytest.mark.parametrize("lang,expect", [
    ("en", {"sum": "Summary", "pick": "Choose files or paste links"}),
    ("ru", {"sum": "Саммари", "pick": "Выберите файлы или вставьте ссылки"}),
])
def test_page_sum_with_nothing_picked_shows_message_and_sends_nothing(ws, lang, expect):
    res = run_page(ws, pre="__api.submit(true)", expr='JSON.stringify({up: __api.byId.up.textContent})',
                   storage={"whisperLang": lang})
    assert json.loads(res["result"])["up"] == expect["pick"]
    assert [f for f in res["fetches"] if f["method"] == "POST"] == []
    assert res["xhr"] == []


@needs_node
@pytest.mark.parametrize("lang", ["en", "ru"])
def test_page_sum_button_sends_summary_flag_only_for_links(ws, lang):
    """The summary language is the recording language (Whisper); the page does not send it — even when the UI is switched."""
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", storage={"whisperLang": lang},
                   values={"urls": "https://example.com/v/1"})
    posts = [f for f in res["fetches"] if f["url"] == "/v1/url/transcribe"]
    assert len(posts) == 1
    body = json.loads(posts[0]["body"])
    assert body["url"] == "https://example.com/v/1"
    assert body["summary"] is True and "summary_lang" not in body


@needs_node
def test_page_go_button_sends_no_summary_fields(ws):
    res = run_page(ws, pre="__api.submit(false)", expr="JSON.stringify(null)",
                   values={"urls": "https://example.com/v/1"})
    body = json.loads([f for f in res["fetches"] if f["url"] == "/v1/url/transcribe"][0]["body"])
    assert "summary" not in body and "summary_lang" not in body


@needs_node
def test_page_sum_upload_formdata_has_summary_flag_no_lang(ws):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", storage={"whisperLang": "ru"},
                   files=["лекция.mp4"])
    assert len(res["xhr"]) == 1
    form = res["xhr"][0]["form"]
    assert ["files", "file:лекция.mp4"] in form
    assert ["summary", "true"] in form
    assert "summary_lang" not in [k for k, _ in form]


@needs_node
def test_page_go_upload_has_no_summary_fields(ws):
    res = run_page(ws, pre="__api.submit(false)", expr="JSON.stringify(null)", files=["a.mp4"])
    keys = [k for k, _ in res["xhr"][0]["form"]]
    assert "summary" not in keys and "summary_lang" not in keys


@needs_node
def test_page_stage_translation_en_and_ru(ws):
    cases = [("делаю саммари: lec.mp4", "summarizing: lec.mp4"), ("распознаю: 2/3 x", "transcribing: 2/3 x"),
             ("останавливаю…", "stopping…"), ("скачиваю звук: a.mp3", "downloading audio: a.mp3"),
             ("упаковываю zip", "packing zip"), ("что-то новое", "что-то новое")]
    expr = "JSON.stringify(%s.map((s) => __api.tStage(s)))" % json.dumps([c[0] for c in cases])
    en = json.loads(run_page(ws, expr=expr)["result"])
    assert en == [c[1] for c in cases]
    ru = json.loads(run_page(ws, expr=expr, storage={"whisperLang": "ru"})["result"])
    assert ru == [c[0] for c in cases]


@needs_node
def test_page_stage_translation_keeps_empty_values(ws):
    res = run_page(ws, expr='JSON.stringify([__api.tStage(""), __api.tStage(null), __api.tStage(undefined)])')
    assert json.loads(res["result"]) == ["", None, None]


@needs_node
def test_page_job_rows_show_summary_links_tag_and_error(ws):
    res = run_page(ws, jobs=[JOB_OK, JOB_ERR], expr="JSON.stringify({jobs: __api.byId.jobs.innerHTML})")
    html_rows = json.loads(res["result"])["jobs"]
    assert html_rows.count("result?summary=1&fmt=md") == 1
    assert html_rows.count("result?fmt=md") == 2  # one transcript per line
    assert "summary.md" in html_rows
    assert " · with summary" in html_rows
    assert "summary failed: model down" in html_rows
    assert res["errors"] == []


@needs_node
def test_page_job_rows_russian_labels(ws):
    res = run_page(ws, jobs=[JOB_OK, JOB_ERR], storage={"whisperLang": "ru"},
                   expr="JSON.stringify({jobs: __api.byId.jobs.innerHTML})")
    html_rows = json.loads(res["result"])["jobs"]
    assert "саммари.md" in html_rows and " · с саммари" in html_rows
    assert "саммари не сделано: model down" in html_rows


@needs_node
def test_page_stopall_error_alert_is_translated(ws):
    res = run_page(ws, pre='__api.byId.stopall.onclick()', expr="JSON.stringify(null)", postStatus=500,
                   postText="nope")
    assert res["alerts"] == ["Error 500: nope"]


@needs_node
def test_page_stopall_network_error_alert_is_translated(ws):
    res = run_page(ws, pre='__api.byId.stopall.onclick()', expr="JSON.stringify(null)", netFail=True,
                   storage={"whisperLang": "ru"})
    assert "Ошибка сети" in res["alerts"]


@needs_node
def test_page_every_i18n_key_exists_in_both_languages(ws):
    res = run_page(ws, expr="JSON.stringify({en: Object.keys(__api.I18N.en), ru: Object.keys(__api.I18N.ru)})")
    keys = json.loads(res["result"])
    assert sorted(keys["en"]) == sorted(keys["ru"])
    used = set(re.findall(r'data-i18n(?:-title|-ph)?="(\w+)"', ws.WEB_PAGE))
    assert used <= set(keys["en"])


@needs_node
def test_page_script_calls_to_t_have_english_text(ws):
    script = page_script(ws.WEB_PAGE)
    called = set(re.findall(r'\bt\("(\w+)"\)', script))
    res = run_page(ws, expr="JSON.stringify(Object.keys(__api.I18N.en))")
    assert called <= set(json.loads(res["result"]))


def test_page_sum_button_sits_between_go_and_stopall(ws):
    page = ws.WEB_PAGE
    go, sm, stop = page.index('id="go"'), page.index('id="sum"'), page.index('id="stopall"')
    assert go < sm < stop
    assert 'data-i18n="sum"' in page and 'data-i18n-title="sumTip"' in page


def test_page_default_html_language_and_switcher(ws):
    page = ws.WEB_PAGE
    assert '<select id=uilang' in page
    assert '<option value=en>EN</option><option value=ru>RU</option>' in page
    assert 'localStorage.getItem("whisperLang")||"en"' in page


def test_chat_raises_on_stream_error(ws, llm_srv):
    """A llama-server error mid-stream — RuntimeError with its text, not "empty answer"."""
    llm_srv.reply = ["a"]
    llm_srv.after_reply = ['data: {"error": {"message": "ctx full"}}']
    with pytest.raises(RuntimeError, match="ctx full"):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])

# ============================================================ review: other profiles and URL resume

def test_ensure_slots_unavailable_does_not_stop_vision(ws, llm_srv):
    """/slots did not answer — busy state unknown: someone else's vision is not stopped."""
    llm_srv.models = ["qwen-vision"]
    llm_srv.slots_code = 501
    with pytest.raises(RuntimeError, match="занят работой"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_unload_skipped_when_slots_unavailable(ws, llm_srv):
    llm_srv.slots_code = 503
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_rechecks_profile_before_stop(ws, llm_srv, monkeypatch):
    """While waiting for a free slot another profile came up on the port — the stop script is not run."""
    llm_srv.busy_seq = [True]
    orig = llm_mod.llm.busy

    def busy_then_switch():
        r = orig()
        llm_srv.models = ["qwen-vision"]
        return r
    monkeypatch.setattr(llm_mod.llm, "busy", busy_then_switch)
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_url_stop_during_summary_then_rerun_does_only_summary(ws, url_env, wait_for):
    """A single link: a stop during the summary → "Run again" does not transcribe the file again (no duplicate),
    it only makes the summary from the ready .md."""
    url_env.items = url_items("lec.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    url_env.llm.before_stream = None
    out_dir = Path(job["output_dir"])
    before = sorted(p.name for p in out_dir.rglob("*.md"))
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"))
    assert job["status"] == "done", job.get("error")
    after = sorted(p.name for p in out_dir.rglob("*.md"))
    transcripts = [n for n in after if not n.startswith("summary_")]
    assert transcripts == [n for n in before if not n.startswith("summary_")]  # no duplicate
    assert any(n.startswith("summary_") for n in after)
    assert job["summary_outputs"]


# ============================================================ batch: transcription first, then summaries (variant A)

def _order_spy(monkeypatch, env):
    """Order of steps: ("tr", label) — transcription, ("sum", file) — summary, ("whisper_unload",)."""
    order = []
    fake = fake_transcribe()

    def tr(audio, *a, label="", **kw):
        order.append(("tr", label))
        return fake(audio, *a, label=label, **kw)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", tr)
    real_js = summary_step.job_summary

    def js(job, md_text, out_dir, stem, where, **kw):
        order.append(("sum", where))
        return real_js(job, md_text, out_dir, stem, where, **kw)
    monkeypatch.setattr(summary_step, "job_summary", js)
    real_unload = env.mgr.unload

    def unload(*a, **kw):
        order.append(("whisper_unload",))
        return real_unload(*a, **kw)
    monkeypatch.setattr(env.mgr, "unload", unload)
    return order


def test_url_batch_transcribes_all_then_summaries_on_full_gpu(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4", "c.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    kinds = [o[0] for o in order]
    assert kinds[:3] == ["tr", "tr", "tr"]                     # all transcriptions first
    assert kinds[3] == "whisper_unload"                         # then Whisper is unloaded
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4", "c.mp4"]
    assert url_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]   # the model is restarted fully on the GPU
    assert "resume" not in job                                  # done: the resume state is cleared
    names = sorted(zipfile.ZipFile(job["outputs"][0]).namelist())
    assert sum(n.split("/")[-1].startswith("summary_") for n in names) == 3


def test_url_single_item_summary_keeps_whisper_and_mode(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [o[0] for o in order] == ["tr", "sum"]               # a single file: as before
    assert url_env.llm.start_args == []


def test_url_batch_stop_during_summaries_rerun_does_only_remaining(ws, url_env, monkeypatch, wait_for):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    assert job["resume"]["sum_todo"]                            # summaries still needed — saved
    url_env.llm.before_stream = None
    order.clear()
    worker_mod.rerun(job["id"])
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10)
    assert job["status"] == "done", job.get("error")
    assert [o[0] for o in order if o[0] == "tr"] == []          # not transcribed again
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4"]


def test_url_resume_old_state_sum_pending_still_summarized(ws, url_env, monkeypatch):
    """State of an older version (sum_pending) after an update: the summary is made anyway."""
    url_env.items = url_items("a.mp4", "b.mp4")
    out = url_env.tmp / "inbox" / "old"
    out.mkdir(parents=True)
    md = out / "a.md"
    md.write_text("# a\n\nтекст\n", encoding="utf-8")
    key = "a.mp4|https://example.com/v/0"
    job = make_job(ws, out, formats=("md",), lang="ru", kind="url", path="https://example.com/list",
                   model="large-v3", language="ru", task="transcribe", prompt=None, prompt_source=None,
                   hotwords=None, hotwords_source=None, vad_filter=True, batched=False, resumed=1)
    job["output_dir"] = str(out)
    job["resume"] = {"done": [key], "written": [str(md)], "used": [["", "a"]], "files": {key: [str(md)]},
                     "stems": {key: ["", "a"]}, "dur": 4.0, "shares": {"ru": 4.0}, "sum_pending": key}
    order = _order_spy(monkeypatch, url_env)
    ORIG_RUN_URL(job)
    assert job["status"] == "done", job.get("error")
    assert [o[0] for o in order].count("tr") == 1               # only b.mp4 is transcribed
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4"]


# ------------------------------------------------------------ the "fully on GPU" mode of the LLM client

def test_ensure_full_gpu_restarts_idle_model_once(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    assert llm_srv.start_args == [llm_mod.LLM_BATCH_ARGS] and llm_mod.llm.full_gpu
    llm_mod.llm.ensure(full_gpu=True)
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]     # already in the right mode — no restarts


def test_ensure_full_gpu_does_not_restart_busy_model(llm_srv):
    llm_srv.busy = True
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == [] and not llm_mod.llm.full_gpu


def test_ensure_full_gpu_disabled_by_empty_args(llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_BATCH_ARGS", [])
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == []


def test_ensure_plain_start_has_no_extra_args(llm_srv):
    llm_srv.models = None
    llm_mod.llm.ensure()
    assert llm_srv.start_args == [[]] and not llm_mod.llm.full_gpu


def test_free_vram_for_whisper_unloads_only_full_gpu_model(llm_srv):
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == []                                # normal mode: both models fit
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu


def test_free_vram_for_whisper_busy_model_logs_and_keeps_flag(llm_srv, caplog, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_TIMEOUT", 0.3)  # waits for the model to be free no longer than LLM_TIMEOUT
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.busy = True
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [] and llm_mod.llm.full_gpu
    assert "may run out of VRAM" in caplog.text
