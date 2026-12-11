"""app/sources/download.py: killable (process tree kill on stop, stage text), for_job, decode_url."""
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from app import config
from app.errors.job_errors import JobStopped
from app.jobs import store
from app.sources import download, download as src_download
from helpers import WS, dl_ctx, dl_job, ff_sleep, isolated, scripts, set_ff, spawn_sleep, stop_later, wait_until


class LockedRecorder(dict):
    """A job dict that records every item write together with the state of the lock at that moment."""

    def __init__(self, lock, **kwargs):
        super().__init__(**kwargs)
        self.lock = lock
        self.writes = []  # (key, value, lock was held)

    def __setitem__(self, key, value):
        self.writes.append((key, value, self.lock.locked()))
        super().__setitem__(key, value)


def _stage_writes(job):
    return [(value, held) for key, value, held in job.writes if key == "stage"]


class FakeClock:
    """A stand-in for the time module inside whisper_server: time.time() is shifted by offset (for "10 s" without waiting)."""

    def __init__(self, real):
        self._real, self.offset = real, 0.0

    def time(self):
        return self._real.time() + self.offset

    def __getattr__(self, name):
        return getattr(self._real, name)


def ff_pcm():
    return [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes(16000 * 4))"]


@pytest.fixture
def fake_clock(monkeypatch):
    clock = FakeClock(time)
    monkeypatch.setattr(src_download, "time", clock)
    return clock


# ---------------------------------------------------------------- jobs lock passed into the download adapter

def test_stage_restore_is_written_under_the_given_lock():
    lock = threading.Lock()
    job = LockedRecorder(lock, stage="распознаю")
    with src_download.for_job(job, lock):
        with src_download.killable(object()):
            pass
    assert _stage_writes(job) == [("распознаю", True)]


def test_stage_write_waits_for_the_given_lock():
    lock = threading.Lock()
    job = LockedRecorder(lock, stage="скачиваю")
    finished = threading.Event()

    def run():
        try:
            with src_download.for_job(job, lock):
                with src_download.killable(object()):
                    pass
        finally:
            finished.set()

    lock.acquire()
    try:
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        assert not finished.wait(0.5)  # blocked: the stage write needs the lock we hold
        assert job.writes == []
    finally:
        lock.release()
    assert finished.wait(5)
    worker.join(5)
    assert _stage_writes(job) == [("скачиваю", True)]


def test_no_lock_uses_private_fallback_and_not_jobs_lock():
    job = LockedRecorder(src_download._NO_LOCK, stage="s")
    result = {}

    def run():
        with src_download.for_job(job):  # no lock given
            with src_download.killable(object()):
                pass
        result["ok"] = True

    with store.JOBS_LOCK:  # if the adapter took JOBS_LOCK, the worker would hang here
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(5)
    assert result.get("ok") is True
    assert job.writes and all(held for _, _, held in job.writes)


def test_killable_without_a_job_yields_and_touches_no_lock():
    ran = []

    def run():
        with src_download.killable(object()):
            ran.append(1)

    with store.JOBS_LOCK:  # a held lock must not matter when there is no job
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(5)
    assert ran == [1]


def test_stop_during_download_kills_tree_and_raises_jobstopped(monkeypatch):
    killed = []
    monkeypatch.setattr(src_download, "_kill_tree", lambda p: killed.append(p))
    lock = threading.Lock()
    job = LockedRecorder(lock, stage="s")
    proc = object()
    with pytest.raises(JobStopped):
        with src_download.for_job(job, lock):
            job["stop_requested"] = True
            with src_download.killable(proc):
                time.sleep(1.2)  # the watch thread ticks every 0.5 s and kills the tree
    assert proc in killed
    assert job["stage"] == "s"  # the stage is not restored over a stop


def test_nested_for_job_restores_outer_job_and_lock():
    outer_lock, inner_lock = threading.Lock(), threading.Lock()
    outer, inner = {"stage": "outer"}, {"stage": "inner"}
    with src_download.for_job(outer, outer_lock):
        with src_download.for_job(inner, inner_lock):
            assert src_download._DL.job is inner
            assert src_download._DL.lock is inner_lock
        assert src_download._DL.job is outer
        assert src_download._DL.lock is outer_lock
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


def test_nested_for_job_without_lock_inside_locked_one_restores_lock():
    outer_lock = threading.Lock()
    with src_download.for_job({"stage": "o"}, outer_lock):
        with src_download.for_job({"stage": "i"}):
            assert src_download._DL.lock is None
        assert src_download._DL.lock is outer_lock


def test_for_job_restores_state_when_body_raises():
    lock = threading.Lock()
    with pytest.raises(RuntimeError):
        with src_download.for_job({"stage": "x"}, lock):
            raise RuntimeError("boom")
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


# ---------------------------------------------------------------- for_job per thread

def test_for_job_is_per_thread():
    job_a, job_b = {"id": "ta"}, {"id": "tb"}
    seen, ready, done = {}, threading.Event(), threading.Event()

    def other():
        with download.for_job(job_b):
            seen["other"] = download._DL.job
            ready.set()
            done.wait(5)
        seen["other_after"] = getattr(download._DL, "job", None)

    with download.for_job(job_a):
        t = threading.Thread(target=other)
        t.start()
        assert ready.wait(5)
        assert download._DL.job is job_a            # the other thread does not change this one
        done.set()
        t.join(5)
    assert seen == {"other": job_b, "other_after": None}


# ---------------------------------------------------------------- stop while a link downloads

@pytest.mark.usefixtures("isolated")
def test_stop_kills_sleeping_child_quickly():
    job = dl_job()
    src_download._DL.job = job
    p = spawn_sleep(60)
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        with src_download.killable(p):
            p.wait()
    assert time.monotonic() - t0 < 5
    assert p.poll() is not None and p.returncode != 0


@pytest.mark.usefixtures("isolated")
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
            with src_download.killable(parent):
                parent.wait()
        size1 = hb.stat().st_size
        time.sleep(0.6)
        assert hb.stat().st_size == size1, "grandchild still writes after stop: tree not killed"
        assert parent.poll() is not None
    finally:
        if parent.poll() is None:
            parent.kill()


@pytest.mark.usefixtures("isolated")
def test_stop_kills_every_given_process():
    job = dl_job()
    src_download._DL.job = job
    a, b = spawn_sleep(60), spawn_sleep(60)
    stop_later(job, 0.3)
    with pytest.raises(JobStopped):
        with src_download.killable(a, b):
            a.wait()
            b.wait()
    assert a.poll() is not None and b.poll() is not None


@pytest.mark.usefixtures("isolated")
def test_stop_during_process_end_is_JobStopped_not_returncode_error():
    """The process is killed right at the end: the body returns normally, but a non-zero code must not become an error."""
    job = dl_job()
    src_download._DL.job = job
    p = spawn_sleep(60)
    stop_later(job, 0.2)
    with pytest.raises(JobStopped):
        with src_download.killable(p):
            p.wait()
    assert p.returncode != 0  # killed, not finished by itself


@pytest.mark.usefixtures("isolated")
def test_stop_after_process_ended_normally_still_JobStopped():
    job = dl_job()
    src_download._DL.job = job
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    with pytest.raises(JobStopped):
        with src_download.killable(p):
            p.wait()
            assert p.returncode == 0
            job["stop_requested"] = True  # the stop arrived right after the process ended


@pytest.mark.usefixtures("isolated")
def test_stop_flag_set_before_entry_kills_within_seconds():
    job = dl_job(stop_requested=True)
    src_download._DL.job = job
    p = spawn_sleep(60)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        with src_download.killable(p):
            p.wait()
    assert time.monotonic() - t0 < 5
    assert p.poll() is not None


@pytest.mark.usefixtures("isolated")
def test_normal_success_restores_stage_and_leaves_no_watcher():
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    with src_download.killable(p):
        p.wait()
    assert p.returncode == 0
    assert job["stage"] == base
    assert not [t for t in threading.enumerate() if t.name.endswith("(watch)") and t.is_alive()]


@pytest.mark.usefixtures("isolated")
def test_body_exception_propagates_unchanged_without_stop():
    job = dl_job()
    src_download._DL.job = job
    with pytest.raises(RuntimeError, match="boom"):
        with src_download.killable(spawn_sleep(0)):
            raise RuntimeError("boom")


@pytest.mark.usefixtures("isolated")
def test_no_elapsed_suffix_before_ten_seconds(scripts):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, scripts["sleeper"], "1.5"])
    with src_download.killable(p):
        time.sleep(1.2)
        assert job["stage"] == base
        p.wait()


@pytest.mark.usefixtures("isolated")
def test_elapsed_suffix_appears_after_ten_seconds(fake_clock, scripts):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, scripts["sleeper"], "30"])
    try:
        with src_download.killable(p):
            fake_clock.offset = 11.0
            wait_until(lambda: job["stage"] != base, msg="elapsed suffix")
            assert job["stage"] == f"{base} · 0:11"
            p.kill()
            p.wait()
    finally:
        if p.poll() is None:
            p.kill()


@pytest.mark.usefixtures("isolated")
def test_elapsed_suffix_minutes_format(fake_clock):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    with src_download.killable(p):
        fake_clock.offset = 75.0
        wait_until(lambda: job["stage"] != base, msg="elapsed suffix")
        m = re.search(r" · (\d+):(\d\d)$", job["stage"])
        assert m, job["stage"]
        assert 75 <= int(m.group(1)) * 60 + int(m.group(2)) <= 80
        assert m.group(2).isdigit() and len(m.group(2)) == 2
        p.wait()


@pytest.mark.usefixtures("isolated")
def test_stopping_stage_is_not_overwritten_by_elapsed(fake_clock):
    job = dl_job(stage="останавливаю…", stop_requested=True)
    src_download._DL.job = job
    p = spawn_sleep(60)
    with pytest.raises(JobStopped):
        with src_download.killable(p):
            fake_clock.offset = 30.0
            p.wait()
    assert job["stage"] == "останавливаю…"


@pytest.mark.usefixtures("isolated")
def test_elapsed_suffix_restored_to_base_after_success(fake_clock):
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    with src_download.killable(p):
        fake_clock.offset = 11.0
        wait_until(lambda: " · " in job["stage"], msg="elapsed suffix")
        p.wait()
    assert job["stage"] == base


@pytest.mark.usefixtures("isolated")
def test_stage_restored_after_body_error(fake_clock):
    """Regression: on an exception in the body killable does not restore the stage: "· 0:11" stays in the error status."""
    job = dl_job()
    src_download._DL.job = job
    base = job["stage"]
    with pytest.raises(RuntimeError):
        with src_download.killable(subprocess.Popen([sys.executable, "-c", "pass"])):
            fake_clock.offset = 11.0
            wait_until(lambda: " · " in job["stage"], msg="elapsed suffix")
            raise RuntimeError("ffmpeg: сбой")
    assert job["stage"] == base


@pytest.mark.usefixtures("isolated")
def test_decode_url_stop_kills_ffmpeg_quickly(monkeypatch, scripts):
    job = dl_ctx()
    set_ff(monkeypatch, ff_sleep(scripts))
    stop_later(job, 0.3)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")
    assert time.monotonic() - t0 < 5


@pytest.mark.usefixtures("isolated")
def test_decode_url_success_returns_pcm(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, ff_pcm())
    audio = src_download.decode_url("https://example.com/a.mp4")
    assert audio.dtype == np.float32 and audio.size == 16000
    assert src_download._DL.job["stage"] == "скачиваю звук: Лекция 1.mp4"


@pytest.mark.usefixtures("isolated")
def test_decode_url_ffmpeg_error_is_runtime_error(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(1)"])
    with pytest.raises(RuntimeError, match="ffmpeg: boom"):
        src_download.decode_url("https://example.com/a.mp4")


@pytest.mark.usefixtures("isolated")
def test_decode_url_error_with_stop_is_JobStopped(monkeypatch):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.exit(1)"])
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")


@pytest.mark.usefixtures("isolated")
def test_decode_url_tiny_output_is_no_audio(monkeypatch):
    dl_ctx()
    set_ff(monkeypatch, [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes(100))"])
    with pytest.raises(RuntimeError, match="Нет звука"):
        src_download.decode_url("https://example.com/a.mp4")


@pytest.mark.usefixtures("isolated")
def test_stop_before_spawn_gives_JobStopped_and_no_audio(monkeypatch):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, ff_pcm())
    with pytest.raises(JobStopped):
        src_download.decode_url("https://example.com/a.mp4")


@pytest.mark.usefixtures("isolated")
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
