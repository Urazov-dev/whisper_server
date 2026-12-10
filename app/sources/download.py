"""Downloading audio from a URL: ffmpeg reads the URL, and the process can be killed at once on "Stop".
Layer: adapter (ffmpeg / yt-dlp processes). Known mix: killable writes job["stage"] under the jobs lock
(the job and the lock come from _DL, set through for_job by app.jobs.url_job for the time of one download).

Main: for_job (marks the thread's current download job), decode_url (ffmpeg reads the URL directly, the process is held by killable), killable (while a
download runs, "Stop"/✕ kill the process tree at once, and the job stage shows a growing time), _kill_tree,
_DL (thread-local: the job this thread downloads audio for), HTTP_TIMEOUT, BROWSER_UA (shared by the source adapters).
Depends on: app.transcription.audio (ffmpeg_cmd, pcm_audio), app.errors.job_errors (JobStopped). The jobs lock is passed in
through for_job, so this folder does not import app.jobs (no cycle between the jobs and sources folders).
Easy to break: tests patch _DL, subprocess, time and ffmpeg_cmd in THIS module; callers use download.decode_url
(patched here); url_job passes app.jobs.store.JOBS_LOCK itself (never a new lock), so the stage writes stay
under the one jobs lock; app.jobs.store must not import app.sources.
"""
import contextlib
import os
import subprocess
import threading
import time

from app.transcription.audio import ffmpeg_cmd, pcm_audio
from app.errors.job_errors import JobStopped

HTTP_TIMEOUT = 60
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


_DL = threading.local()  # .job, .lock — the job this thread is downloading audio for right now and the jobs lock
_NO_LOCK = threading.Lock()  # used only when for_job was given no lock (tests); real jobs pass JOBS_LOCK


def _kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":  # yt-dlp may have started its own ffmpeg/deno
        with contextlib.suppress(Exception):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)
    with contextlib.suppress(OSError):
        p.kill()


@contextlib.contextmanager
def killable(*procs):
    """While a download runs: "Stop" and ✕ kill the processes at once (otherwise they would wait for the download),
    and the job stage shows a growing time — so it is visibly not stuck."""
    job = getattr(_DL, "job", None)
    if job is None:
        yield
        return
    lock = getattr(_DL, "lock", None) or _NO_LOCK
    done, t0, base = threading.Event(), time.time(), job.get("stage") or ""

    def watch():
        while not done.wait(0.5):
            if job.get("stop_requested"):
                for p in procs:  # not killed — try again on the next step
                    _kill_tree(p)
                continue
            sec = int(time.time() - t0)
            if sec >= 10:
                with lock:  # do not overwrite "stopping…"
                    if not job.get("stop_requested") and not done.is_set():
                        job["stage"] = f"{base} · {sec // 60}:{sec % 60:02d}"

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(15)
        with lock:
            if not job.get("stop_requested"):
                job["stage"] = base
    if job.get("stop_requested"):
        raise JobStopped()


@contextlib.contextmanager
def for_job(job, lock=None):
    """Mark this thread as downloading audio for job: killable then kills the download on "Stop" and writes the
    job stage under lock (the caller passes JOBS_LOCK). On exit the previous marker and lock come back (None outside
    a download), so nested use keeps the outer job."""
    prev, prev_lock = getattr(_DL, "job", None), getattr(_DL, "lock", None)
    _DL.job, _DL.lock = job, lock
    try:
        yield
    finally:
        _DL.job, _DL.lock = prev, prev_lock


def decode_url(url, headers=None):
    p = subprocess.Popen(ffmpeg_cmd(url, headers), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with killable(p):
        out, err = p.communicate()
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + err.decode("utf-8", "replace").strip()[-500:])
    return pcm_audio(out, url)
