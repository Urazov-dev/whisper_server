"""Общее для источников по ссылке: безопасные имена, ffmpeg по URL, «убиваемое» скачивание.

Главное: decode_url (ffmpeg читает URL напрямую, процесс держит _killable), _killable (пока идёт
скачивание, «Остановить»/✕ убивают дерево процессов сразу, а в этапе задачи растёт время), _DL
(thread-local: задача, для которой поток качает звук), JOBS_LOCK (замок хранилища задач; живёт в
app.jobs.store, тут импортируется), _part/_safe_name/_is_media/_split_rel/_too_many, HTTP_TIMEOUT, BROWSER_UA.
Зависимости: app.config, app.audio, app.errors, app.jobs.store (только JOBS_LOCK). whisper_server импортировать нельзя (цикл).
Легко сломать: _DL, subprocess, time и _ffmpeg_cmd тесты подменяют в ЭТОМ модуле, не в whisper_server;
JOBS_LOCK — один объект из app.jobs.store (здесь не создавать заново); app.jobs.store не должен импортировать app.sources (цикл).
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
    """Безопасное имя файла/папки для Windows, не длиннее 120 символов."""
    return _safe_name(name)[:120].strip(" .") or "audio"


def _is_media(name, mime=""):
    return Path(name).suffix.lower() in config.AUDIO_EXTS or (mime or "").startswith(("audio/", "video/"))


def _split_rel(rel):
    """'Папка/Подпапка/Доклад.mp4' -> ('Папка/Подпапка', 'Доклад'); расширение срезается, только если это медиа."""
    parts = rel.split("/")
    name = parts[-1]
    stem = Path(name).stem if Path(name).suffix.lower() in config.AUDIO_EXTS else name
    return "/".join(parts[:-1]), stem or "audio"


def _too_many(items):
    if len(items) > config.URL_MAX_ITEMS:
        raise RuntimeError(f"Больше {config.URL_MAX_ITEMS} файлов по ссылке (URL_MAX_ITEMS)")


_DL = threading.local()  # .job — задача, для которой этот поток сейчас скачивает звук


def _kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":  # yt-dlp мог запустить свои ffmpeg/deno
        with contextlib.suppress(Exception):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)
    with contextlib.suppress(OSError):
        p.kill()


@contextlib.contextmanager
def _killable(*procs):
    """Пока идёт скачивание: «Остановить» и ✕ убивают процессы сразу (иначе ждали бы конца скачивания),
    а в этапе задачи растёт время — видно, что она не зависла."""
    job = getattr(_DL, "job", None)
    if job is None:
        yield
        return
    done, t0, base = threading.Event(), time.time(), job.get("stage") or ""

    def watch():
        while not done.wait(0.5):
            if job.get("stop_requested"):
                for p in procs:  # не убился — ещё раз на следующем шаге
                    _kill_tree(p)
                continue
            sec = int(time.time() - t0)
            if sec >= 10:
                with JOBS_LOCK:  # не затереть «останавливаю…»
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
