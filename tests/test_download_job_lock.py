"""The jobs lock is passed into the download adapter: sources.download.for_job(job, lock) stores the lock in the
thread-local _DL, killable writes the job stage under that lock, nested for_job restores the outer job and
lock, no lock falls back to a private lock (never JOBS_LOCK), and url_job passes the real JOBS_LOCK.

Offline and fast: no subprocess is started (the process objects are plain placeholders), no network.
The only sleeps are 0.5 s ticks of the watch thread (one stop test, about 1.5 s)."""
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest

from app.errors.job_errors import JobStopped
from app.jobs import store, url_job
from app.sources import download as src_download

ITEM = {"rel": "Лекция 1.mp4", "title": "Лекция 1", "kind": "ytdlp", "url": "https://example.com/v1"}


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


# ---------------------------------------------------------------- for_job + killable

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


# ---------------------------------------------------------------- url_job passes the real lock

def test_url_job_download_passes_real_jobs_lock(monkeypatch):
    calls = []

    @contextlib.contextmanager
    def spy_for_job(job, lock=None):
        calls.append((job, lock))
        yield

    monkeypatch.setattr(url_job.src_download, "for_job", spy_for_job)
    monkeypatch.setattr(url_job, "item_audio", lambda it: ("audio", it["rel"]))
    job = {"stage": "old"}
    out = url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "скачиваю")

    assert out == ("audio", ITEM["rel"])
    assert url_job.JOBS_LOCK is store.JOBS_LOCK
    assert len(calls) == 1
    assert calls[0][0] is job
    assert calls[0][1] is store.JOBS_LOCK
    assert job["stage"] == "скачиваю"


def test_url_job_download_sets_thread_marker_while_item_audio_runs(monkeypatch):
    seen = {}

    def fake_item_audio(it):
        seen["job"] = src_download._DL.job
        seen["lock"] = src_download._DL.lock
        return "ok"

    monkeypatch.setattr(url_job, "item_audio", fake_item_audio)
    job = {"stage": "s"}
    assert url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "d") == "ok"
    assert seen["job"] is job
    assert seen["lock"] is store.JOBS_LOCK
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


def test_url_job_download_clears_marker_when_item_audio_fails(monkeypatch):
    def failing_item_audio(it):
        raise RuntimeError("ffmpeg died")

    monkeypatch.setattr(url_job, "item_audio", failing_item_audio)
    with pytest.raises(RuntimeError):
        url_job._UrlRun.download(SimpleNamespace(job={"stage": "s"}), ITEM, "d")
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


def test_url_job_download_stop_before_start_does_not_enter_download(monkeypatch):
    entered = []

    @contextlib.contextmanager
    def spy_for_job(job, lock=None):
        entered.append(job)
        yield

    monkeypatch.setattr(url_job.src_download, "for_job", spy_for_job)
    monkeypatch.setattr(url_job, "item_audio", lambda it: "never")
    job = {"stage": "x", "stop_requested": True}
    with pytest.raises(JobStopped):
        url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "d")
    assert entered == []
    assert job["stage"] == "x"
