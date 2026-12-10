"""Stop and delete while link audio is downloading: _killable (killing the process tree,
JobStopped, the time label in the stage), decode_url / decode_ytdlp_pipe (yt-dlp temp folder),
the fallback chain (JobStopped does not go into fallbacks and is not retried), download() in run_url_job,
the stop / stop-all / delete / rerun endpoints and the real job_worker.

Offline and fast: harmless python processes (sleep, PCM output) run instead of yt-dlp and ffmpeg.
subprocess inside whisper_server is replaced with a proxy: a "python -m yt_dlp" call is rewritten to
a stub script. Network, Whisper, the real cookies.txt and the real jobs_state.json are never touched."""
import importlib
import json
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from app.transcription import models as models_mod
import yt_dlp
from app import config
from app.jobs import retries, runners, url_job
from app.jobs import store
from app.transcription import transcribe as transcribe_mod
from app.jobs import worker as worker_mod
from app.sources import cloud, download as src_download, youtube as src_youtube

WS = importlib.import_module("whisper_server")
REAL_RUN_URL = url_job.run_url_job  # before the conftest fixtures: conftest replaces run_url_job with a stub
JobStopped = WS.JobStopped
AUDIO = np.zeros(16000, dtype=np.float32)

ITEM = {"rel": "Лекция 1.mp4", "title": "Лекция 1", "kind": "ytdlp", "url": "https://example.com/v1"}


# ---------------------------------------------------------------- stub scripts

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
PASS_THROUGH = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"


@pytest.fixture(scope="session")
def scripts(tmp_path_factory):
    d = tmp_path_factory.mktemp("dl_scripts")
    paths = {"sleeper": d / "sleeper.py", "ok": d / "ok_ytdlp.py", "fail": d / "fail_ytdlp.py",
             "tree": d / "tree_parent.py", "hb": d / "heartbeat.py"}
    for k, src in (("sleeper", SLEEPER), ("ok", OK_YTDLP), ("fail", FAIL_YTDLP),
                   ("tree", TREE_PARENT), ("hb", HEARTBEAT)):
        paths[k].write_text(src, encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


class SubprocessProxy:
    """A stand-in for the subprocess module inside whisper_server: "python -m yt_dlp" -> stub, the rest as is."""

    def __init__(self, real, rewrite):
        self._real, self._rewrite = real, rewrite
        self.cwds = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def Popen(self, args, **kw):
        if "cwd" in kw:
            self.cwds.append(kw["cwd"])
        return self._real.Popen(self._rewrite(list(args)), **kw)


class FakeClock:
    """A stand-in for the time module inside whisper_server: time.time() is shifted by offset (for "10 s" without waiting)."""

    def __init__(self, real):
        self._real, self.offset = real, 0.0

    def time(self):
        return self._real.time() + self.offset

    def __getattr__(self, name):
        return getattr(self._real, name)


# ---------------------------------------------------------------- fixtures and helpers

@pytest.fixture(autouse=True)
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
def worker(monkeypatch):
    """The real job_worker on its own queue (the global queue is not touched)."""
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(url_job, "run_url_job", REAL_RUN_URL)  # conftest replaces it with a stub (done without downloading)
    threading.Thread(target=WS.job_worker, args=(q,), daemon=True).start()
    return q


@pytest.fixture
def proc_tools(monkeypatch, scripts):
    """subprocess proxy: the yt_dlp stub is chosen via MODE['m'] (sleep | ok | fail)."""
    mode = {"m": "sleep"}

    def rewrite(args):
        if len(args) > 2 and args[1] == "-m" and args[2] == "yt_dlp":
            if mode["m"] == "sleep":
                return [sys.executable, scripts["sleeper"], "60", "frag"]
            if mode["m"] == "ok":
                return [sys.executable, scripts["ok"]]
            return [sys.executable, scripts["fail"]]
        return args

    proxy = SubprocessProxy(subprocess, rewrite)
    monkeypatch.setattr(src_youtube, "subprocess", proxy)
    monkeypatch.setattr(src_download, "subprocess", proxy)
    return SimpleNamespace(mode=mode, proxy=proxy)


def set_ff(monkeypatch, argv):
    monkeypatch.setattr(src_youtube, "_ffmpeg_cmd", lambda inp, headers=None: list(argv))
    monkeypatch.setattr(src_download, "_ffmpeg_cmd", lambda inp, headers=None: list(argv))


def ff_sleep(scripts):
    return [sys.executable, scripts["sleeper"], "60"]


def ff_pcm():
    return [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes(16000 * 4))"]


def ff_pass():
    return [sys.executable, "-c", PASS_THROUGH]


def spawn_sleep(seconds=60):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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
    raise AssertionError(f"timeout waiting for {msg}: "
                         f"{[(k, v.get('status'), v.get('stage')) for k, v in list(WS.JOBS.items())]}")


def dl_job(jid="dl1", **kw):
    base = {"id": jid, "stage": "скачиваю звук: Лекция 1.mp4", "status": "running"}
    base.update(kw)
    return base


def make_url_job(jid="u1", **kw):
    base = {"id": jid, "path": "https://example.com/course", "kind": "url", "status": "queued",
            "progress": 0, "model": "large-v3", "language": "ru", "task": "transcribe", "prompt": None,
            "prompt_source": None, "hotwords": None, "hotwords_source": None, "vad_filter": True,
            "formats": ["md"], "output_dir": None, "outputs": [], "duration": None, "error": None,
            "created": "2026-12-01T10:00:00", "started": None, "finished": None, "source": "url",
            "batched": False, "resumed": 0, "stage": "", "title": None, "items_total": None,
            "items_done": 0, "errors": []}
    base.update(kw)
    return base


def fake_transcribe(ws_calls=None):
    def transcribe(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
                   temperature=None, progress=None, label="", hotwords=None, batched=False, should_stop=None):
        if should_stop and should_stop():
            raise JobStopped()
        if ws_calls is not None:
            ws_calls.append(label)
        segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир")]
        return segs, SimpleNamespace(duration=2.0, language="ru")
    return transcribe


def sleep_download(monkeypatch, scripts):
    """item_audio stub: the real _killable over a real child process (waits until stopped)."""
    seen = {}

    def item_audio(item):
        p = spawn_sleep(60)
        seen["proc"] = p
        with src_download._killable(p):
            p.wait()
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    return seen


# ================================================================ 1. _killable with real processes

def test_stop_kills_sleeping_child_quickly():
    job = dl_job()
    src_download._DL.job = job
    p = spawn_sleep(60)
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        with src_download._killable(p):
            p.wait()
    assert time.monotonic() - t0 < 5
    assert p.poll() is not None and p.returncode != 0


def test_stop_kills_grandchild_too(scripts, tmp_path):
    hb = tmp_path / "heartbeat.txt"
    job = dl_job()
    src_download._DL.job = job
    parent = subprocess.Popen([sys.executable, scripts["tree"], str(hb), scripts["hb"]],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until(lambda: hb.exists() and hb.stat().st_size > 3, msg="grandchild heartbeat")
        stop_later(job, 0.2)
        with pytest.raises(JobStopped):
            with src_download._killable(parent):
                parent.wait()
        size1 = hb.stat().st_size
        time.sleep(0.6)
        assert hb.stat().st_size == size1, "grandchild still writes after stop: tree not killed"
        assert parent.poll() is not None
    finally:
        if parent.poll() is None:
            parent.kill()


def test_stop_kills_every_given_process():
    job = dl_job()
    src_download._DL.job = job
    a, b = spawn_sleep(60), spawn_sleep(60)
    stop_later(job, 0.3)
    with pytest.raises(JobStopped):
        with src_download._killable(a, b):
            a.wait()
            b.wait()
    assert a.poll() is not None and b.poll() is not None


def test_stop_during_process_end_is_JobStopped_not_returncode_error():
    """The process is killed right at the end: the body returns normally, but a non-zero code must not become an error."""
    job = dl_job()
    src_download._DL.job = job
    p = spawn_sleep(60)
    stop_later(job, 0.2)
    with pytest.raises(JobStopped):
        with src_download._killable(p):
            p.wait()
    assert p.returncode != 0  # killed, not finished by itself


def test_stop_after_process_ended_normally_still_JobStopped():
    job = dl_job()
    src_download._DL.job = job
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    with pytest.raises(JobStopped):
        with src_download._killable(p):
            p.wait()
            assert p.returncode == 0
            job["stop_requested"] = True  # the stop arrived right after the process ended


def test_stop_flag_set_before_entry_kills_within_seconds():
    job = dl_job(stop_requested=True)
    src_download._DL.job = job
    p = spawn_sleep(60)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        with src_download._killable(p):
            p.wait()
    assert time.monotonic() - t0 < 5
    assert p.poll() is not None


def test_normal_success_restores_stage_and_leaves_no_watcher():
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    with src_download._killable(p):
        p.wait()
    assert p.returncode == 0
    assert job["stage"] == base
    assert not [t for t in threading.enumerate() if t.name.endswith("(watch)") and t.is_alive()]


def test_without_job_context_is_plain_passthrough():
    src_download._DL.job = None
    p = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    with src_download._killable(p):  # not a link download: the context does nothing
        p.wait()
    assert p.returncode == 3


def test_body_exception_propagates_unchanged_without_stop():
    job = dl_job()
    src_download._DL.job = job
    with pytest.raises(RuntimeError, match="boom"):
        with src_download._killable(spawn_sleep(0)):
            raise RuntimeError("boom")


# ---------------------------------------------------------------- 2. the time label in the stage

@pytest.fixture
def fake_clock(monkeypatch):
    clock = FakeClock(time)
    monkeypatch.setattr(src_download, "time", clock)
    return clock


def test_no_elapsed_suffix_before_ten_seconds(scripts):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, scripts["sleeper"], "1.5"])
    with src_download._killable(p):
        time.sleep(1.2)
        assert job["stage"] == base
        p.wait()


def test_elapsed_suffix_appears_after_ten_seconds(fake_clock, scripts):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, scripts["sleeper"], "30"])
    try:
        with src_download._killable(p):
            fake_clock.offset = 11.0
            wait_until(lambda: job["stage"] != base, msg="elapsed suffix")
            assert job["stage"] == f"{base} · 0:11"
            p.kill()
            p.wait()
    finally:
        if p.poll() is None:
            p.kill()


def test_elapsed_suffix_minutes_format(fake_clock):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    with src_download._killable(p):
        fake_clock.offset = 75.0
        wait_until(lambda: job["stage"] != base, msg="elapsed suffix")
        m = re.search(r" · (\d+):(\d\d)$", job["stage"])
        assert m, job["stage"]
        assert 75 <= int(m.group(1)) * 60 + int(m.group(2)) <= 80
        assert m.group(2).isdigit() and len(m.group(2)) == 2
        p.wait()


def test_stopping_stage_is_not_overwritten_by_elapsed(fake_clock):
    job = dl_job(stage="останавливаю…", stop_requested=True)
    src_download._DL.job = job
    p = spawn_sleep(60)
    with pytest.raises(JobStopped):
        with src_download._killable(p):
            fake_clock.offset = 30.0
            p.wait()
    assert job["stage"] == "останавливаю…"


def test_elapsed_suffix_restored_to_base_after_success(fake_clock):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    with src_download._killable(p):
        fake_clock.offset = 11.0
        wait_until(lambda: " · " in job["stage"], msg="elapsed suffix")
        p.wait()
    assert job["stage"] == base


def test_stage_restored_after_body_error(fake_clock):
    """Regression: on an exception in the body _killable does not restore the stage: "· 0:11" stays in the error status."""
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    with pytest.raises(RuntimeError):
        with src_download._killable(subprocess.Popen([sys.executable, "-c", "pass"])):
            fake_clock.offset = 11.0
            wait_until(lambda: " · " in job["stage"], msg="elapsed suffix")
            raise RuntimeError("ffmpeg: сбой")
    assert job["stage"] == base


# ================================================================ 3. decode_url and decode_ytdlp_pipe

def dl_ctx(job=None):
    job = job or dl_job()
    src_download._DL.job = job
    return job


def test_decode_url_stop_kills_ffmpeg_quickly(monkeypatch, scripts):
    job = dl_ctx()
    set_ff(monkeypatch, ff_sleep(scripts))
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")
    assert time.monotonic() - t0 < 5


def test_decode_url_success_returns_pcm(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, ff_pcm())
    audio = src_download.decode_url("https://example.com/a.mp4")
    assert audio.dtype == np.float32 and audio.size == 16000
    assert src_download._DL.job["stage"] == "скачиваю звук: Лекция 1.mp4"


def test_decode_url_ffmpeg_error_is_runtime_error(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(1)"])
    with pytest.raises(RuntimeError, match="ffmpeg: boom"):
        src_download.decode_url("https://example.com/a.mp4")


def test_decode_url_error_with_stop_is_JobStopped(monkeypatch):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.exit(1)"])
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")


def test_decode_url_tiny_output_is_no_audio(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes(100))"])
    with pytest.raises(RuntimeError, match="Нет звука"):
        src_download.decode_url("https://example.com/a.mp4")


def test_stop_before_spawn_gives_JobStopped_and_no_audio(monkeypatch):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, ff_pcm())
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")


def test_pipe_stop_kills_yt_dlp_and_ffmpeg_and_removes_temp_dir(monkeypatch, scripts, proc_tools):
    job = dl_ctx()
    set_ff(monkeypatch, ff_sleep(scripts))
    proc_tools.mode["m"] = "sleep"
    stop_later(job, 0.8)  # yt-dlp manages to create --Frag1 in its folder
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert time.monotonic() - t0 < 6
    cwd = proc_tools.proxy.cwds[0]
    assert cwd is not None
    assert not Path(cwd).exists(), "временная папка yt-dlp осталась после остановки"


def test_pipe_success_returns_audio_and_removes_temp_dir(monkeypatch, scripts, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    audio = src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert audio.size == 16000
    assert not Path(proc_tools.proxy.cwds[0]).exists()


def test_pipe_error_removes_temp_dir_and_reports_stderr(monkeypatch, scripts, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "fail"
    with pytest.raises(RuntimeError, match="boom"):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert not Path(proc_tools.proxy.cwds[0]).exists()


def test_pipe_each_call_gets_own_temp_dir(monkeypatch, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    a, b = proc_tools.proxy.cwds
    assert a and b and a != b


def test_pipe_stop_already_set_gives_JobStopped_after_success(monkeypatch, proc_tools):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    with pytest.raises(JobStopped):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert not Path(proc_tools.proxy.cwds[0]).exists()


# ================================================================ 4. fallback: JobStopped does not go to the fallback

def test_pipe_JobStopped_skips_direct_fallback(monkeypatch):
    dl_ctx()
    calls = []

    def pipe(url, fmt, cookies=None):
        raise JobStopped()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: calls.append(a) or AUDIO)
    with pytest.raises(JobStopped):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)
    assert calls == []


def test_direct_JobStopped_is_not_wrapped_in_runtime_error(monkeypatch):
    dl_ctx()

    def pipe(url, fmt, cookies=None):
        raise RuntimeError("pipe broke")

    def direct(url, fmt, cookies=None):
        raise JobStopped()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", direct)
    with pytest.raises(JobStopped):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)


def test_plain_pipe_error_still_falls_back_to_direct(monkeypatch):
    dl_ctx()

    def pipe(url, fmt, cookies=None):
        raise RuntimeError("pipe broke")
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: AUDIO)
    assert src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None) is AUDIO


def test_both_paths_failing_reports_both_messages(monkeypatch):
    dl_ctx()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("P")))
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("D")))
    with pytest.raises(RuntimeError, match=r"P; direct: D"):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)


def test_gdrive_video_JobStopped_not_swallowed(monkeypatch):
    dl_ctx()
    direct_called = []
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(JobStopped()))
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: direct_called.append(fid))
    with pytest.raises(JobStopped):
        WS.gdrive_audio({"id": "f1", "mime": "video/mp4", "url": "https://drive.google.com/file/d/f1"})
    assert direct_called == []


def test_gdrive_video_plain_error_uses_source_file(monkeypatch):
    dl_ctx()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: ("https://x/direct", "f.mp4", {}))
    monkeypatch.setattr(src_download, "decode_url", lambda u, h=None: AUDIO)
    assert WS.gdrive_audio({"id": "f1", "mime": "video/mp4", "url": "u"}) is AUDIO


# ================================================================ 5. with_retries and pauses

def test_with_retries_never_retries_JobStopped(monkeypatch):
    job = dl_job()
    calls = []

    def fn():
        calls.append(1)
        raise JobStopped()
    monkeypatch.setattr(retries, "retry_pause", lambda *a: (_ for _ in ()).throw(AssertionError("pause")))
    with pytest.raises(JobStopped):
        WS.with_retries(fn, job, "x")
    assert len(calls) == 1


def test_with_retries_network_error_then_success(monkeypatch):
    job = dl_job()
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] == 1:
            raise ConnectionError("connection reset")
        return "ok"
    assert WS.with_retries(fn, job, "x") == "ok"
    assert state["n"] == 2


def test_retry_pause_stop_is_quick(monkeypatch):
    job = dl_job(stop_requested=False)
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        retries.retry_pause(job, 30)
    assert time.monotonic() - t0 < 3


def test_stop_during_retry_pause_is_JobStopped_without_second_attempt(monkeypatch):
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30.0)
    job = dl_job()
    calls = []

    def fn():
        calls.append(1)
        raise ConnectionError("timed out")
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        WS.with_retries(fn, job, "x")
    assert time.monotonic() - t0 < 4
    assert len(calls) == 1


# ================================================================ 6. download() in run_url_job

def test_download_sets_and_clears_DL_job(monkeypatch):
    seen = {}
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))

    def item_audio(item):
        seen["dl"] = getattr(src_download._DL, "job", None)
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert seen["dl"] is job
    assert src_download._DL.job is None
    assert job["status"] == "done"


def test_DL_cleared_after_download_error(monkeypatch):
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(url_job, "item_audio", lambda item: (_ for _ in ()).throw(RuntimeError("видео удалено")))
    job = make_url_job()
    with pytest.raises(RuntimeError, match="видео удалено"):
        REAL_RUN_URL(job)
    assert src_download._DL.job is None


def test_stop_during_download_raises_JobStopped_and_clears_DL(monkeypatch, scripts):
    sleep_download(monkeypatch, scripts)
    job = make_url_job()
    stop_later(job, 0.4)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert time.monotonic() - t0 < 6
    assert src_download._DL.job is None


def test_error_while_stop_requested_becomes_JobStopped(monkeypatch):
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))

    def item_audio(item):
        src_download._DL.job["stop_requested"] = True  # aborted because of the stop
        raise RuntimeError("read error")
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    job = make_url_job()
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert src_download._DL.job is None


def test_stop_before_download_never_calls_item_audio(monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(url_job, "item_audio", lambda item: calls.append(1) or AUDIO)
    job = make_url_job(stop_requested=True)
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert calls == []


def test_retry_resets_stage_to_download_label(monkeypatch):
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    stages = []
    state = {"n": 0}

    def item_audio(item):
        state["n"] += 1
        stages.append(job["stage"])
        if state["n"] == 1:
            raise ConnectionError("connection reset")
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert state["n"] == 2
    assert stages[1] == "скачиваю звук: Лекция 1.mp4"
    assert job["status"] == "done"


def test_post_live_stage_prefix(monkeypatch):
    seen = []
    monkeypatch.setattr(url_job, "list_url_items",
                        lambda url: ("Стрим", [dict(ITEM, live_status="post_live")]))

    def item_audio(item):
        seen.append(job["stage"])
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert seen == ["скачиваю звук недавнего стрима (медленно): Лекция 1.mp4"]


def test_plain_video_stage_has_no_slow_label(monkeypatch):
    seen = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Видео", [dict(ITEM, live_status=None)]))

    def item_audio(item):
        seen.append(job["stage"])
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert seen == ["скачиваю звук: Лекция 1.mp4"]


def test_multi_item_one_error_other_success_is_done_with_errors(monkeypatch):
    items = [dict(ITEM, rel="A.mp4", url="https://example.com/a"),
             dict(ITEM, rel="B.mp4", url="https://example.com/b")]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", items))

    def item_audio(item):
        if item["rel"] == "A.mp4":
            raise RuntimeError("удалено")
        return AUDIO
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert job["status"] == "done"
    assert any("A.mp4" in e for e in job["errors"])
    assert src_download._DL.job is None


# ================================================================ 7. cookies: the copy is deleted on stop

@pytest.fixture
def yt_cookies(tmp_path, monkeypatch):
    src = tmp_path / "cookies.txt"
    src.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time.time() + 600)  # with cookies right away
    return src


def test_cookie_copy_removed_after_stop(yt_cookies, tmp_path):
    job = dl_ctx()
    stop_later(job, 0.3)
    seen = {}

    def fn2(cookies):
        seen["cookie"] = cookies
        p = spawn_sleep(60)
        with src_download._killable(p):
            p.wait()
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        WS.yt_call("https://www.youtube.com/watch?v=abc", fn2)
    assert time.monotonic() - t0 < 6
    assert seen["cookie"] and seen["cookie"] != str(yt_cookies)
    assert not Path(seen["cookie"]).exists()
    assert list(tmp_path.glob("cookies.txt.*.use")) == []
    assert yt_cookies.read_text(encoding="utf-8").startswith("# Netscape")


def test_cookie_copy_removed_after_error(yt_cookies, tmp_path):
    dl_ctx()
    seen = {}

    def fn(cookies):
        seen["cookie"] = cookies
        raise RuntimeError("сбой")
    with pytest.raises(RuntimeError, match="сбой"):
        WS.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert not Path(seen["cookie"]).exists()
    assert list(tmp_path.glob("cookies.txt.*.use")) == []


# ================================================================ 8. endpoints and the real job_worker

def wait_status(jid, statuses, timeout=15.0):
    wait_until(lambda: (WS.JOBS.get(jid) or {}).get("status") in statuses or jid not in WS.JOBS,
               timeout=timeout, msg=f"status {statuses}")
    return WS.JOBS.get(jid, {}).get("status")


def test_real_chain_stop_marks_job_stopped_fast(worker, monkeypatch, scripts, proc_tools, isolated):
    """The real item_audio -> decode_ytdlp -> decode_ytdlp_pipe; yt-dlp and ffmpeg are stub processes."""
    set_ff(monkeypatch, ff_sleep(scripts))
    proc_tools.mode["m"] = "sleep"
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job("real1", status="queued")
    WS.JOBS["real1"] = job
    worker.put("real1")
    wait_until(lambda: WS.JOBS["real1"]["status"] == "running" and "скачиваю" in WS.JOBS["real1"]["stage"],
               msg="download started")
    t0 = time.monotonic()
    r = WS.stop_job("real1")
    assert r["was"] == "running"
    assert wait_status("real1", ("stopped",)) == "stopped"
    assert time.monotonic() - t0 < 8
    assert WS.JOBS["real1"]["stage"] == ""
    # the "stopped" status is set before the last save: wait until the worker writes the file
    def saved_job():
        try:
            state = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return next((j for j in state["jobs"] if j["id"] == "real1"), None)
    wait_until(lambda: (saved_job() or {}).get("status") == "stopped", msg="stopped saved")
    saved = saved_job()
    assert "stop_requested" not in saved and "pending_delete" not in saved


def test_delete_running_with_files_removes_job_and_files(worker, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "inbox" / "old" / "result.md"
    out.parent.mkdir(parents=True)
    out.write_text("old", encoding="utf-8")
    job = make_url_job("d1", status="queued", outputs=[str(out)])
    WS.JOBS["d1"] = job
    worker.put("d1")
    wait_until(lambda: "proc" in seen, msg="download started")
    r = WS.delete_job("d1", files=True)
    assert r["pending"] is True
    assert wait_status("d1", ("removed",)) is None
    assert "d1" not in WS.JOBS
    wait_until(lambda: not out.exists(), msg="result file deleted")  # files — after removal from the list
    assert seen["proc"].poll() is not None


def test_delete_running_without_files_keeps_files(worker, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "keep.md"
    out.write_text("keep", encoding="utf-8")
    WS.JOBS["d2"] = make_url_job("d2", status="queued", outputs=[str(out)])
    worker.put("d2")
    wait_until(lambda: "proc" in seen, msg="download started")
    assert WS.delete_job("d2", files=False)["pending"] is True
    wait_until(lambda: "d2" not in WS.JOBS, msg="job removed")
    assert out.exists()


def test_double_delete_does_not_cancel_files_flag(worker, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "twice.md"
    out.write_text("x", encoding="utf-8")
    WS.JOBS["d3"] = make_url_job("d3", status="queued", outputs=[str(out)])
    worker.put("d3")
    wait_until(lambda: "proc" in seen, msg="download started")
    WS.delete_job("d3", files=True)
    WS.delete_job("d3", files=False)  # a second click without the checkbox does not cancel "with files"
    wait_until(lambda: not out.exists(), msg="result file deleted")


def test_delete_queued_job_is_immediate_no_pending(isolated):
    WS.JOBS["q9"] = make_url_job("q9", status="queued")
    r = WS.delete_job("q9", files=False)
    assert not r.get("pending") and "q9" not in WS.JOBS  # the response has no pending key


def test_stop_done_job_is_409():
    WS.JOBS["dn"] = make_url_job("dn", status="done")
    with pytest.raises(WS.HTTPException) as e:
        WS.stop_job("dn")
    assert e.value.status_code == 409


def test_stop_queued_twice_second_is_409():
    WS.JOBS["qq"] = make_url_job("qq", status="queued")
    assert WS.stop_job("qq")["was"] == "queued"
    with pytest.raises(WS.HTTPException) as e:
        WS.stop_job("qq")
    assert e.value.status_code == 409


def test_stop_unknown_job_is_404():
    with pytest.raises(WS.HTTPException) as e:
        WS.stop_job("nope")
    assert e.value.status_code == 404


def test_stop_running_twice_is_harmless(worker, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rr"] = make_url_job("rr", status="queued")
    worker.put("rr")
    wait_until(lambda: "proc" in seen, msg="download started")
    assert WS.stop_job("rr")["was"] == "running"
    assert WS.stop_job("rr")["was"] == "running"
    assert wait_status("rr", ("stopped",)) == "stopped"


def test_stop_all_stops_queued_and_running(worker, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["run1"] = make_url_job("run1", status="queued")
    WS.JOBS["wait1"] = make_url_job("wait1", status="queued", path="https://example.com/other")
    worker.put("run1")
    wait_until(lambda: "proc" in seen, msg="download started")
    r = WS.stop_all_jobs()
    assert "wait1" in r["stopped"] and "run1" in r["stopping"]
    assert WS.JOBS["wait1"]["status"] == "stopped"
    assert wait_status("run1", ("stopped",)) == "stopped"


def test_rerun_after_stopped_download_completes_in_same_folder(worker, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rs"] = make_url_job("rs", status="queued")
    worker.put("rs")
    wait_until(lambda: "proc" in seen, msg="download started")
    WS.stop_job("rs")
    assert wait_status("rs", ("stopped",)) == "stopped"
    # the worker clears stop_requested in its finally block, a moment after the status
    wait_until(lambda: "stop_requested" not in WS.JOBS["rs"], msg="stop flag cleared")
    folder = WS.JOBS["rs"].get("output_dir")

    # second run: the audio downloads normally
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    WS.rerun_job("rs")
    assert wait_status("rs", ("done",)) == "done"
    assert WS.JOBS["rs"]["reruns"] == 1
    assert WS.JOBS["rs"]["output_dir"] == folder  # the same results folder
    assert (Path(folder) / "Лекция 1.md").exists()


def test_rerun_of_running_job_is_409():
    WS.JOBS["rn"] = make_url_job("rn", status="running")
    with pytest.raises(WS.HTTPException) as e:
        WS.rerun_job("rn")
    assert e.value.status_code == 409


def test_state_file_has_no_stop_flags_after_stop(worker, monkeypatch, scripts):
    """After the job is removed the last snapshot on disk holds no internal stop flags.
    The file is read right after the worker writes it (from the same thread): a parallel read disturbs os.replace on Windows."""
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["sf"] = make_url_job("sf", status="queued")
    written = threading.Event()
    real_save = store.save_jobs

    def spy_save():
        real_save()
        if "sf" not in WS.JOBS and not written.is_set():
            written.set()
    monkeypatch.setattr(store, "save_jobs", spy_save)
    worker.put("sf")
    wait_until(lambda: "proc" in seen, msg="download started")
    WS.delete_job("sf", files=False)  # pending_delete together with stop_requested
    assert written.wait(10), "state was not saved after the job was removed"
    text = Path(config.STATE_FILE).read_text(encoding="utf-8")
    assert '"sf"' not in text
    assert "stop_requested" not in text and "pending_delete" not in text


# ================================================================ 9. YouTube list and the page

def test_ytdlp_list_single_video_keeps_live_status(monkeypatch):
    info = {"id": "v1", "title": "Стрим", "live_status": "post_live", "webpage_url": "https://www.youtube.com/watch?v=v1"}

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return info
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    _title, items = src_youtube._ytdlp_list("https://www.youtube.com/watch?v=v1", None)
    assert items[0]["live_status"] == "post_live"
    assert items[0]["url"] == "https://www.youtube.com/watch?v=v1"


def test_ytdlp_list_playlist_entries_keep_live_status(monkeypatch):
    """Regression: whisper_server.py:2042 (walk) — playlist items lose live_status, so
    post_live videos in a playlist do not get the "(slow)" label."""
    info = {"_type": "playlist", "title": "Канал", "id": "pl",
            "entries": [{"id": "a", "title": "Live A", "url": "https://www.youtube.com/watch?v=a",
                         "ie_key": "Youtube", "live_status": "post_live"}]}

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return info
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    _title, items = src_youtube._ytdlp_list("https://www.youtube.com/playlist?list=pl", None)
    assert items[0].get("live_status") == "post_live"


def test_page_has_english_stage_for_post_live():
    page = WS.WEB_PAGE
    assert '"скачиваю звук недавнего стрима (медленно):"' in page
    assert '"downloading a recent stream (slow):"' in page
    # order: the long label comes before the short "downloading audio:" (otherwise the translation does not apply)
    assert page.index("скачиваю звук недавнего стрима") < page.index('["распознаю:"')
