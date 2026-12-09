"""Shared code for link sources: safe names, ffmpeg from a URL, a "killable" download.
Layer: mixed (catch-all waiting to be split): pure name rules (service), process control
and ffmpeg from a URL (adapter), the JOBS_LOCK import (shared state). Add nothing new here.

Main: decode_url (ffmpeg reads the URL directly, the process is held by _killable), _killable (while a
download runs, "Stop"/✕ kill the process tree at once, and the job stage shows a growing time), _DL
(thread-local: the job this thread downloads audio for), JOBS_LOCK (the job store lock; lives in
app.jobs.store, imported here), _part/_safe_name/_is_media/_split_rel/_too_many, HTTP_TIMEOUT, BROWSER_UA.
Depends on: app.config, app.audio, app.errors, app.jobs.store (only JOBS_LOCK). Must not import whisper_server (cycle).
Easy to break: tests patch _DL, subprocess, time and _ffmpeg_cmd in THIS module, not in whisper_server;
JOBS_LOCK is the one object from app.jobs.store (never recreate it here); app.jobs.store must not import app.sources (cycle).
"""
import contextlib
import os
import subprocess
import threading
import time
from pathlib import Path

from app import config
from app.audio import _ffmpeg_cmd, _pcm
from app.errors import JobStopped
from app.jobs.store import JOBS_LOCK

HTTP_TIMEOUT = 60
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

def _safe_name(name):
    name = Path(name or "audio").name
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "audio"


def _part(name):
    """A safe Windows file/folder name, at most 120 characters."""
    return _safe_name(name)[:120].strip(" .") or "audio"


def _is_media(name, mime=""):
    return Path(name).suffix.lower() in config.AUDIO_EXTS or (mime or "").startswith(("audio/", "video/"))


def _split_rel(rel):
    """'Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk'); the extension is cut only if it is media."""
    parts = rel.split("/")
    name = parts[-1]
    stem = Path(name).stem if Path(name).suffix.lower() in config.AUDIO_EXTS else name
    return "/".join(parts[:-1]), stem or "audio"


def _too_many(items):
    if len(items) > config.URL_MAX_ITEMS:
        raise RuntimeError(f"Больше {config.URL_MAX_ITEMS} файлов по ссылке (URL_MAX_ITEMS)")


_DL = threading.local()  # .job — the job this thread is downloading audio for right now


def _kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":  # yt-dlp may have started its own ffmpeg/deno
        with contextlib.suppress(Exception):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)
    with contextlib.suppress(OSError):
        p.kill()


@contextlib.contextmanager
def _killable(*procs):
    """While a download runs: "Stop" and ✕ kill the processes at once (otherwise they would wait for the download),
    and the job stage shows a growing time — so it is visibly not stuck."""
    job = getattr(_DL, "job", None)
    if job is None:
        yield
        return
    done, t0, base = threading.Event(), time.time(), job.get("stage") or ""

    def watch():
        while not done.wait(0.5):
            if job.get("stop_requested"):
                for p in procs:  # not killed — try again on the next step
                    _kill_tree(p)
                continue
            sec = int(time.time() - t0)
            if sec >= 10:
                with JOBS_LOCK:  # do not overwrite "stopping…"
                    if not job.get("stop_requested") and not done.is_set():
                        job["stage"] = f"{base} · {sec // 60}:{sec % 60:02d}"

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(15)
        with JOBS_LOCK:
            if not job.get("stop_requested"):
                job["stage"] = base
    if job.get("stop_requested"):
        raise JobStopped()


def decode_url(url, headers=None):
    p = subprocess.Popen(_ffmpeg_cmd(url, headers), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with _killable(p):
        out, err = p.communicate()
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + err.decode("utf-8", "replace").strip()[-500:])
    return _pcm(out, url)
