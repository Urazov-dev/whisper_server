"""
Whisper server (faster-whisper + FastAPI). Мануал: MANUAL.md

Режимы:
  A) Файл или папка на диске сервера -> результаты (md/txt/srt/vtt/json) рядом с аудио:
     POST /v1/local/transcribe  (JSON), статус: GET /v1/jobs/{id}
  B) Загрузка файла по HTTP, результат в ответе (OpenAI-совместимо):
     POST /v1/audio/transcriptions (multipart)
  C) Ссылка: онлайн-видео/плейлист (yt-dlp), Google Drive, Яндекс Диск (файл или папка с подпапками).
     Медиа идёт потоком в ffmpeg, на диск не пишется; несколько файлов -> zip со структурой папок.
     POST /v1/url/transcribe (JSON)

Модель грузится при первом запросе, выгружается после IDLE_TIMEOUT секунд простоя.
"""
import gc
import html as htmllib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

BASE_DIR = Path(__file__).resolve().parent


# --- Настройки из whisper.env (KEY=VALUE) рядом со скриптом; переменные окружения имеют приоритет
def _load_env_file(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_env_file(Path(os.getenv("WHISPER_ENV_FILE", str(BASE_DIR / "whisper.env"))))


# --- Windows: подключаем CUDA DLL из pip-пакетов nvidia-cublas-cu12 / nvidia-cudnn-cu12
def _add_nvidia_dll_dirs():
    if os.name != "nt":
        return
    import site

    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for root in roots:
        nv = Path(root) / "nvidia"
        if not nv.is_dir():
            continue
        for bin_dir in nv.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dll_dirs()

import ctranslate2  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse  # noqa: E402
import numpy as np  # noqa: E402
from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio  # noqa: E402
from pydantic import BaseModel  # noqa: E402
import requests  # noqa: E402

# ---------------- CONFIG ----------------
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "9000"))
DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
ALLOWED_MODELS = [m.strip() for m in os.getenv(
    "ALLOWED_MODELS", "large-v3,large-v3-turbo,ivrit-ai/whisper-large-v3-turbo-ct2"
).split(",") if m.strip()]
LANGUAGES = [l.strip() for l in os.getenv("LANGUAGES", "ru,en,he").split(",") if l.strip()]
IDLE_TIMEOUT = int(os.getenv("IDLE_TIMEOUT", "1800"))
DEVICE = os.getenv("DEVICE", "auto")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "")
CPU_THREADS = int(os.getenv("CPU_THREADS", "0"))
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))
BATCH_SIZE = max(1, int(os.getenv("BATCH_SIZE", "16")))  # кусков за раз в пакетном режиме (batched=true)
MODEL_DIR = os.getenv("MODEL_DIR", str(BASE_DIR / "models"))
API_KEY = os.getenv("API_KEY", "")
# Папки, из которых режим A может читать аудио и куда писать результат. Через ';'. Пусто = любые.
ALLOWED_ROOTS = [os.path.normcase(str(Path(p.strip()).resolve()))
                 for p in os.getenv("ALLOWED_ROOTS", "").split(";") if p.strip()]
MAX_JOBS_KEPT = int(os.getenv("MAX_JOBS_KEPT", "200"))
# Очередь на диске: после перезапуска или отключения питания незаконченные задачи продолжаются.
STATE_FILE = os.getenv("STATE_FILE", str(BASE_DIR / "jobs_state.json"))  # пусто = не сохранять
MAX_RESUMES = int(os.getenv("MAX_RESUMES", "3"))  # столько раз подряд задача может прерваться, потом — ошибка
URL_RETRIES = int(os.getenv("URL_RETRIES", "3"))  # повторы при обрыве связи (ссылки, режим C)
URL_RETRY_DELAY = float(os.getenv("URL_RETRY_DELAY", "30"))  # пауза перед повтором, растёт: 30, 60, 90 с


def _storage_dir():
    """Всё, что сервер сохраняет сам (загрузки, результаты ссылок, временные файлы):
    INBOX_DIR, если задан; иначе D:\\Storage\\Whisper; если диска D: нет (или туда нельзя писать) — inbox рядом."""
    if os.getenv("INBOX_DIR"):
        return os.getenv("INBOX_DIR")
    if os.path.isdir("D:\\"):
        try:
            Path(r"D:\Storage\Whisper").mkdir(parents=True, exist_ok=True)
            return r"D:\Storage\Whisper"
        except OSError:
            pass
    return str(BASE_DIR / "inbox")


INBOX_DIR = _storage_dir()
TMP_DIR = Path(INBOX_DIR) / "_tmp"  # временные файлы режима B (удаляются сразу после декодирования)
URL_MAX_ITEMS = int(os.getenv("URL_MAX_ITEMS", "500"))  # максимум файлов по одной ссылке (папка/плейлист)
YTDLP_FORMAT = os.getenv("YTDLP_FORMAT", "bestaudio/best")  # формат yt-dlp: только звук, если сайт отдаёт
DEFAULT_FORMATS = os.getenv("DEFAULT_FORMATS", "md,srt")
MD_BLOCK_MINUTES = int(os.getenv("MD_BLOCK_MINUTES", "10"))  # размер блока в .md и строки индекса
MD_PARAGRAPH_GAP = float(os.getenv("MD_PARAGRAPH_GAP", "2.0"))  # пауза (с), после которой новый абзац
MD_PARAGRAPH_MAX = float(os.getenv("MD_PARAGRAPH_MAX", "60"))  # макс. длина абзаца (с)
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".webm",
              ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".amr", ".3gp"}

FFMPEG = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")

if DEVICE == "auto":
    DEVICE = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
if not COMPUTE_TYPE:
    COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

OUTPUT_FORMATS = {"md": ".md", "txt": ".txt", "srt": ".srt", "vtt": ".vtt", "json": ".json"}

LOG_FILE = os.getenv("LOG_FILE", str(BASE_DIR / "whisper.log"))  # пусто = только консоль
_handlers = [logging.StreamHandler()]
if LOG_FILE:
    from logging.handlers import RotatingFileHandler
    _handlers.append(RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5,
                                         encoding="utf-8"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=_handlers)
log = logging.getLogger("whisper")


class _QuietPolling(logging.Filter):
    """Не писать в лог частые опросы статуса (GET /v1/jobs, /health)."""
    def filter(self, record):
        msg = record.getMessage()
        return not ('"GET /v1/jobs' in msg or '"GET /health' in msg)


logging.getLogger("uvicorn.access").addFilter(_QuietPolling())


# ---------------- MODEL MANAGER ----------------
class ModelManager:
    def __init__(self):
        self._slots = {}
        self._lock = threading.Lock()
        self.infer_lock = threading.Lock()  # одна транскрипция за раз (бережём VRAM)
        threading.Thread(target=self._reaper, daemon=True).start()

    def acquire(self, name):
        with self._lock:
            slot = self._slots.setdefault(name, {
                "model": None, "batched": None, "last_used": time.time(), "active": 0,
                "load_lock": threading.Lock(),
            })
            slot["active"] += 1
            slot["last_used"] = time.time()
        try:
            with slot["load_lock"]:
                if slot["model"] is None:
                    log.info("Loading model %s on %s (%s)...", name, DEVICE, COMPUTE_TYPE)
                    t0 = time.time()
                    slot["model"] = WhisperModel(
                        name, device=DEVICE, compute_type=COMPUTE_TYPE,
                        cpu_threads=CPU_THREADS, download_root=MODEL_DIR,
                    )
                    log.info("Model %s loaded in %.1fs", name, time.time() - t0)
        except Exception:
            self.release(slot)
            raise
        return slot

    def release(self, slot):
        with self._lock:
            slot["active"] -= 1
            slot["last_used"] = time.time()

    def unload(self, name=None, only_idle=False):
        unloaded = []
        with self._lock:
            for n, s in self._slots.items():
                if name and n != name:
                    continue
                if s["model"] is None or s["active"] > 0:
                    continue
                if only_idle and time.time() - s["last_used"] < IDLE_TIMEOUT:
                    continue
                s["model"] = s["batched"] = None
                unloaded.append(n)
        if unloaded:
            gc.collect()
            log.info("Unloaded: %s", ", ".join(unloaded))
        return unloaded

    def _reaper(self):
        while True:
            time.sleep(30)
            try:
                self.unload(only_idle=True)
            except Exception:
                log.exception("Reaper error")

    def status(self):
        now = time.time()
        with self._lock:
            return {
                n: {"loaded": s["model"] is not None, "active_requests": s["active"],
                    "idle_seconds": int(now - s["last_used"])}
                for n, s in self._slots.items()
            }


manager = ModelManager()
app = FastAPI(title="Whisper server")


# ---------------- HELPERS ----------------
def check_auth(authorization):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "Invalid API key")


def resolve_model(name):
    if not name or name == "whisper-1":
        return DEFAULT_MODEL
    if ALLOWED_MODELS and name not in ALLOWED_MODELS and name != DEFAULT_MODEL:
        raise HTTPException(400, f"Model not allowed. Allowed: {ALLOWED_MODELS}")
    return name


def parse_formats(value):
    value = (value or DEFAULT_FORMATS).lower()
    fmts = list(OUTPUT_FORMATS) if value == "all" else [f.strip() for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in OUTPUT_FORMATS]
    if bad or not fmts:
        raise HTTPException(400, f"Unknown formats {bad}. Use: {list(OUTPUT_FORMATS)} or 'all'")
    return list(dict.fromkeys(fmts))


def check_allowed_path(p: Path):
    if not ALLOWED_ROOTS:
        return
    norm = os.path.normcase(str(p.resolve()))
    if not any(norm == r or norm.startswith(r.rstrip("\\/") + os.sep) for r in ALLOWED_ROOTS):
        raise HTTPException(403, f"Path is outside ALLOWED_ROOTS: {p}")


def pick_language(model, audio, requested):
    if requested == "multi":
        return None
    if requested:
        return requested
    try:
        lang, _prob, all_probs = model.detect_language(audio=audio)
    except Exception:
        return None
    allowed = [(l, p) for l, p in all_probs if l in LANGUAGES]
    return max(allowed, key=lambda x: x[1])[0] if allowed else lang


def load_audio(path):
    """Декодирует любой аудио/видеофайл в mono 16 kHz float32. ffmpeg, если есть; иначе PyAV."""
    if FFMPEG:
        cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg: " + r.stderr.decode("utf-8", "replace").strip()[-500:])
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    return decode_audio(str(path))


def ts(sec, sep):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def script_lang(text):
    """Язык фрагмента по алфавиту: кириллица -> ru, иврит -> he, латиница -> en."""
    cyr = sum("\u0400" <= c <= "\u04ff" for c in text)
    heb = sum("\u0590" <= c <= "\u05ff" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    m = max(cyr, heb, lat)
    if m == 0:
        return None
    return "ru" if m == cyr else ("he" if m == heb else "en")


def language_shares(segs):
    """{lang: доля длительности}, по убыванию."""
    tot = {}
    for s in segs:
        l = script_lang(s.text)
        if l:
            tot[l] = tot.get(l, 0) + (s.end - s.start)
    total = sum(tot.values()) or 1
    return dict(sorted(((l, v / total) for l, v in tot.items()), key=lambda x: -x[1]))


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def render_md(segs, info, meta):
    """Markdown для чтения людьми и LLM: frontmatter, индекс блоков по строкам, абзацы с таймкодами."""
    block = MD_BLOCK_MINUTES * 60
    shares = language_shares(segs)
    main_lang = next(iter(shares), info.language)
    # абзацы; новый абзац также при смене языка (по алфавиту)
    paras, cur, cur_lang = [], [], None
    for s in segs:
        sl = script_lang(s.text)
        lang_changed = sl is not None and cur_lang is not None and sl != cur_lang
        if cur and (lang_changed or s.start - cur[-1].end > MD_PARAGRAPH_GAP
                    or s.end - cur[0].start > MD_PARAGRAPH_MAX
                    or int(s.start // block) != int(cur[0].start // block)):
            paras.append(cur)
            cur, cur_lang = [], None
        cur.append(s)
        cur_lang = cur_lang or sl
    if cur:
        paras.append(cur)
    # тело по блокам
    body, heads = [], []  # heads: (индекс строки в body, заголовок)
    current_block = None
    for p in paras:
        b = int(p[0].start // block)
        if b != current_block:
            current_block = b
            end = min((b + 1) * block, info.duration or (b + 1) * block)
            title = f"{hms(b * block)}–{hms(end)}"
            if body:
                body.append("")
            heads.append((len(body), title))
            body += [f"## {title}", ""]
        text = " ".join(s.text.strip() for s in p)
        pl = script_lang(text)
        tag = f" [{pl}]" if pl and pl != main_lang else ""
        body += [f"**[{hms(p[0].start)}]{tag}** " + text, ""]
    src = meta.get("source") or ""
    head = [
        "---",
        f"source: {Path(src).name}" if src else "source: upload",
        f"source_path: {src}" if src and not meta.get("source_url") else None,
        f"source_url: {meta['source_url']}" if meta.get("source_url") else None,
        f"transcribed: {now_iso()}",
        f"duration: {hms(info.duration or 0)}",
        f"language: {main_lang}",
        ("languages: " + ", ".join(f"{l} {v:.0%}" for l, v in shares.items())) if len(shares) > 1 else None,
        f"language_mode: {meta.get('language_mode')}" if meta.get("language_mode") else None,
        f"model: {meta.get('model')}",
        f"task: {meta.get('task')}",
        f"prompt: {meta['prompt_source']}" if meta.get("prompt_source") else None,
        f"hotwords: {meta['hotwords_source']}" if meta.get("hotwords_source") else None,
        "---",
        "",
        f"# Транскрипция: {meta.get('title') or (Path(src).stem if src else 'upload')}",
        "",
        "<!-- INDEX:START -->",
        "## Индекс",
        "",
        f"Блоки по {MD_BLOCK_MINUTES} мин. Читай только нужные строки, не весь файл.",
        "Абзацы на языке, отличном от основного, помечены `[en]` / `[he]` / `[ru]`.",
        "",
        "| Строки | Время |",
        "|---|---|",
    ]
    head = [h for h in head if h is not None]
    prefix_len = len(head) + len(heads) + 2  # строки индекса + END + пустая
    total = prefix_len + len(body)
    rows = []
    for i, (pos, title) in enumerate(heads):
        start = prefix_len + pos + 1
        end = (prefix_len + heads[i + 1][0]) if i + 1 < len(heads) else total
        rows.append(f"| {start}–{end} | {title} |")
    return "\n".join(head + rows + ["<!-- INDEX:END -->", ""] + body) + "\n"


def render(fmt, segs, info, meta):
    model_name, task = meta.get("model"), meta.get("task")
    if fmt == "md":
        return render_md(segs, info, meta)
    if fmt == "txt":
        return "\n".join(s.text.strip() for s in segs) + "\n"
    if fmt == "srt":
        return "\n".join(f"{i}\n{ts(s.start, ',')} --> {ts(s.end, ',')}\n{s.text.strip()}\n"
                         for i, s in enumerate(segs, 1))
    if fmt == "vtt":
        return "WEBVTT\n\n" + "\n".join(f"{ts(s.start, '.')} --> {ts(s.end, '.')}\n{s.text.strip()}\n"
                                        for s in segs)
    if fmt == "json":
        return json.dumps({
            "task": task, "language": info.language, "duration": info.duration,
            "model": model_name, "text": " ".join(s.text.strip() for s in segs),
            "languages": {l: round(v, 3) for l, v in language_shares(segs).items()},
            "segments": [{"id": i, "start": round(s.start, 2), "end": round(s.end, 2),
                          "lang": script_lang(s.text), "text": s.text.strip()}
                         for i, s in enumerate(segs)],
        }, ensure_ascii=False, indent=2)
    raise ValueError(fmt)


class JobStopped(Exception):
    """Пользователь остановил задачу (POST /v1/jobs/{id}/stop) — не ошибка."""


def _decode_segments(engine, audio, kwargs, progress, label, should_stop=None):
    """Запуск транскрипции и сбор сегментов с прогрессом. Старый faster-whisper без hotwords/
    multilingual: параметр отбрасывается с предупреждением. should_stop() проверяется после каждого
    сегмента: True — JobStopped (генератор бросается, модель свободна)."""
    if should_stop and should_stop():
        raise JobStopped()
    while True:
        try:
            segments, info = engine.transcribe(audio, **kwargs)
            break
        except TypeError as e:
            bad = [k for k in ("hotwords", "multilingual") if k in kwargs and k in str(e)]
            if not bad:
                raise
            log.warning("faster-whisper does not support %s; upgrade it. Ignoring.", bad)
            for k in bad:
                kwargs.pop(k)
    log.info("Start %s: %.0fs audio, lang=%s, mode=%s", label, info.duration, info.language,
             f"batched x{kwargs['batch_size']}" if "batch_size" in kwargs else "sequential")
    segs, last_logged = [], 0
    for s in segments:
        if should_stop and should_stop():
            log.info("%s: stopped by user", label)
            raise JobStopped()
        segs.append(s)
        if info.duration:
            pct = min(99, int(s.end / info.duration * 100))
            if progress:
                progress(pct)
            if pct >= last_logged + 10:
                last_logged = pct - pct % 10
                log.info("  %s: %d%%", label, pct)
    return segs, info


def _is_oom(e):
    t = str(e).lower()
    return "out of memory" in t or "cudaerrormemoryallocation" in t


def transcribe_audio(audio, model_name, language=None, task="transcribe", prompt=None,
                     vad_filter=True, temperature=None, progress=None, label="", hotwords=None,
                     batched=False, should_stop=None):
    """batched=True — пакетный режим faster-whisper (BatchedInferencePipeline): запись режется по
    паузам (VAD) на куски до 30 с, на GPU идёт BATCH_SIZE кусков разом — в разы быстрее; куски
    распознаются независимо (без текста предыдущего). Не хватило видеопамяти — обычный режим."""
    if should_stop and should_stop():  # остановили, пока скачивался звук: модель не загружать
        raise JobStopped()
    slot = manager.acquire(model_name)
    try:
        with manager.infer_lock:
            m = slot["model"]
            lang = pick_language(m, audio, language)
            kwargs = dict(language=lang, task=task, beam_size=BEAM_SIZE,
                          vad_filter=vad_filter, initial_prompt=prompt or None)
            if language == "multi":
                kwargs["multilingual"] = True
            if temperature is not None:
                kwargs["temperature"] = temperature
            if hotwords:
                kwargs["hotwords"] = hotwords
            t0 = time.time()
            if batched:
                if slot["batched"] is None:
                    slot["batched"] = BatchedInferencePipeline(model=m)
                # без VAD пакетный режим не режет запись; without_timestamps=False — иначе один сегмент
                # на кусок до 30 с и крупные блоки в SRT/VTT
                bkw = dict(kwargs, vad_filter=True, batch_size=BATCH_SIZE, without_timestamps=False)
                try:
                    segs, info = _decode_segments(slot["batched"], audio, bkw, progress, label,
                                                  should_stop)
                except Exception as e:
                    if not _is_oom(e):
                        raise
                    log.warning("%s: not enough VRAM for batch_size=%d (%s), retrying sequentially",
                                label, BATCH_SIZE, str(e)[:200])
                    gc.collect()
                    segs, info = _decode_segments(m, audio, kwargs, progress, label, should_stop)
            else:
                segs, info = _decode_segments(m, audio, kwargs, progress, label, should_stop)
            log.info("Done %s in %.1fs", label, time.time() - t0)
    finally:
        manager.release(slot)
    return segs, info


# ---------------- MODE A: LOCAL FILE JOBS ----------------
JOBS = {}
JOB_EVENTS = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE = queue.Queue()


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ---- очередь на диске (STATE_FILE): переживает перезапуск службы и отключение питания
STATE_LOCK = threading.Lock()
PERSIST_STATUSES = ("queued", "running", "done", "error", "stopped")


def _stop_check(job):
    """Функция для transcribe_audio: пользователь нажал «Остановить»."""
    return lambda: bool(job.get("stop_requested"))


def public(job):
    """Задача для ответа API: без служебного состояния возобновления."""
    job = dict(job)  # снимок: воркер может добавлять ключи прямо сейчас
    return {k: v for k, v in job.items() if k not in ("resume", "planned_outputs", "stop_requested")}


def save_jobs():
    """Атомарно пишет список задач в STATE_FILE (tmp + replace). Не вызывать под JOBS_LOCK."""
    if not STATE_FILE:
        return
    with STATE_LOCK:  # снимок и запись под одним замком: более старый снимок не перезапишет новый
        with JOBS_LOCK:
            snap = [dict(j) for j in JOBS.values() if j.get("status") in PERSIST_STATUSES]
        try:
            data = json.dumps({"version": 1, "saved": now_iso(), "jobs": snap}, ensure_ascii=False)
            tmp = STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, STATE_FILE)
        except Exception:
            log.exception("Cannot save job state to %s", STATE_FILE)


def restore_jobs():
    """При старте: готовые задачи и ошибки — обратно в список (ссылки на результаты работают),
    незаконченные (в очереди / прерванные на ходу) — снова в очередь. Возвращает число возобновлённых."""
    if not STATE_FILE or not os.path.isfile(STATE_FILE):
        return 0
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            saved = json.load(f).get("jobs", [])
        if not isinstance(saved, list):
            raise ValueError("jobs is not a list")
    except Exception:
        log.exception("Cannot read job state %s, renaming it to .bad", STATE_FILE)
        try:
            os.replace(STATE_FILE, STATE_FILE + ".bad")
        except OSError:
            pass
        return 0
    resume = []
    with JOBS_LOCK:
        for j in saved:
            if not isinstance(j, dict) or not isinstance(j.get("id"), str) or j["id"] in JOBS:
                continue
            if j.get("status") not in PERSIST_STATUSES:
                continue
            if j["status"] == "running" and j.get("stop_requested"):  # остановка не успела завершиться
                j.update(status="stopped", stage="", finished=now_iso())
                j.pop("stop_requested", None)
                j.pop("planned_outputs", None)
            if j["status"] in ("queued", "running"):
                if j["status"] == "running":  # прервана на ходу: выключение, сбой, перезапуск
                    # resumed — всего (для списка), interrupts — подряд без продвижения (для MAX_RESUMES);
                    # у ссылки на папку interrupts обнуляется после каждого готового файла
                    j["interrupts"] = (j.get("interrupts", j.get("resumed")) or 0) + 1
                    j["resumed"] = (j.get("resumed") or 0) + 1
                if (j.get("interrupts", j.get("resumed")) or 0) > MAX_RESUMES:
                    j.update(status="error", stage="", finished=now_iso(),
                             error=f"задача прерывалась {j.get('interrupts', j['resumed'])} раз подряд — пропущена")
                    j.pop("resume", None)
                    j.pop("planned_outputs", None)
                else:
                    j.update(status="queued", stage="ждёт продолжения после перезапуска"
                             if j.get("resumed") else "")
                    resume.append(j)
            JOBS[j["id"]] = j
    # первыми — те, что шли (они раньше всех в очереди), дальше по времени постановки
    resume.sort(key=lambda j: (j.get("started") is None, j.get("created") or ""))
    for j in resume:
        JOB_QUEUE.put(j["id"])
    save_jobs()
    if saved:
        log.info("Restored %d job(s) from %s, %d resumed", len(saved), STATE_FILE, len(resume))
    return len(resume)


def _paths_after(paths, since_iso):
    """Все файлы есть и записаны не раньше since_iso — прерванный прогон успел их сохранить."""
    try:
        since = datetime.fromisoformat(since_iso).timestamp() - 2
        paths = [Path(x) for x in paths]
        if paths and all(p.is_file() and p.stat().st_mtime >= since for p in paths):
            return [str(x) for x in paths]
    except (TypeError, ValueError, OSError):
        pass
    return None


def _outputs_after(out_dir, stem, formats, since_iso):
    try:
        paths = [out_dir / f"{stem}{OUTPUT_FORMATS[f]}" for f in formats]
    except (TypeError, KeyError):
        return None
    return _paths_after(paths, since_iso)


def run_local_job(job):
    prev_started = job.get("started") if job.get("resumed") else None
    job.update(status="running", started=now_iso())
    src = Path(job["path"])
    if prev_started:
        planned = job.get("planned_outputs")
        done = (_paths_after(planned, prev_started) if planned
                else _outputs_after(Path(job["output_dir"]), src.stem, job["formats"], prev_started))
        if done:  # сбой случился между записью файлов и отметкой «готово»
            job.update(status="done", progress=100, outputs=done, stage="")
            return
        for x in planned or []:  # недописанные файлы прерванного прогона — иначе будет дубль с суффиксом
            try:
                if Path(x).is_file() and _paths_after([x], prev_started):
                    Path(x).unlink()
            except OSError:
                pass
    audio = load_audio(src)
    segs, info = transcribe_audio(
        audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
        progress=lambda p: job.__setitem__("progress", p), label=f"job {job['id']} {src.name}",
        hotwords=job["hotwords"], batched=job.get("batched", False), should_stop=_stop_check(job),
    )
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    if not job["overwrite"] and outputs_exist(out_dir, stem, job["formats"]):
        stem = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
    meta = {"model": job["model"], "task": job["task"], "source": str(src),
            "language_mode": "multi" if job["language"] == "multi" else None,
            "prompt_source": job["prompt_source"], "hotwords_source": job["hotwords_source"]}
    paths = [out_dir / f"{stem}{OUTPUT_FORMATS[f]}" for f in job["formats"]]
    job["planned_outputs"] = [str(x) for x in paths]  # имена могут быть с суффиксом даты —
    save_jobs()                                        # после сбоя возобновление найдёт именно их
    outputs = []
    for f, p in zip(job["formats"], paths):
        p.write_text(render(f, segs, info, meta), encoding="utf-8")
        outputs.append(str(p))
    shares = language_shares(segs)
    job.update(status="done", progress=100, outputs=outputs,
               language=next(iter(shares), info.language),
               languages={l: round(v, 3) for l, v in shares.items()},
               duration=round(info.duration, 1))


def job_worker():
    while True:
        job_id = JOB_QUEUE.get()
        with JOBS_LOCK:  # под замком: DELETE /v1/jobs не должен снять задачу, которую воркер уже взял
            job = JOBS.get(job_id)
            # снята из очереди, остановлена в очереди или устаревшая запись (задачу уже перезапускали)
            if job is None or job["status"] != "queued":
                continue
            job["status"] = "running"
            job.pop("stop_requested", None)
        save_jobs()
        stopped = False
        try:
            (run_url_job if job.get("kind") == "url" else run_local_job)(job)
        except JobStopped:
            stopped = True
            with JOBS_LOCK:
                job.update(status="stopped", stage="")
            log.info("Job %s stopped by user at %s%%", job_id, job.get("progress"))
        except Exception as e:
            log.exception("Job %s failed", job_id)
            with JOBS_LOCK:
                job.update(status="error", error=str(e))
        finally:
            with JOBS_LOCK:  # «Запустить снова» мог уже поставить задачу в очередь — её поля не трогать
                if job["status"] != "queued":
                    job["finished"] = now_iso()
                # остановку могли запросить на последнем сегменте: задача успела завершиться,
                # но видеопамять всё равно надо освободить
                unload = bool(job.pop("stop_requested", None)) or stopped
                if job["status"] == "done":
                    # у остановленной и упавшей состояние нужно: ▶ продолжит со следующего файла
                    job.pop("resume", None)
                job.pop("planned_outputs", None)
            save_jobs()
            if unload:  # остановка = сразу освободить видеопамять
                manager.unload()
            ev = JOB_EVENTS.pop(job_id, None)
            if ev:
                ev.set()


threading.Thread(target=job_worker, daemon=True).start()


def prune_jobs():
    with JOBS_LOCK:
        # остановленные не вычищаются: их ещё запустят снова
        finished = [j for j in JOBS.values() if j["status"] in ("done", "error")]
        for j in sorted(finished, key=lambda j: j["created"])[:max(0, len(JOBS) - MAX_JOBS_KEPT)]:
            JOBS.pop(j["id"], None)
    save_jobs()


PROMPT_FILE = os.getenv("PROMPT_FILE", "whisper_prompt.txt")
HOTWORDS_FILE = os.getenv("HOTWORDS_FILE", "whisper_hotwords.txt")


def find_hint(start_dir, stop_dir, filename):
    """Ищет файл-подсказку в папке аудио и выше, но не выше stop_dir (папки запроса)."""
    d = Path(start_dir)
    stop = Path(stop_dir) if stop_dir else d
    while True:
        f = d / filename
        if f.is_file():
            text = " ".join(f.read_text(encoding="utf-8-sig").split())
            return (text or None), str(f)
        if d == stop or d.parent == d:
            return None, None
        d = d.parent


def outputs_exist(out_dir, stem, formats):
    return any((out_dir / f"{stem}{OUTPUT_FORMATS[f]}").exists() for f in formats)


def enqueue_job(f, out_dir, model, formats, language, task, prompt, prompt_src, hotwords, hot_src,
                vad_filter=True, overwrite=False, source="local", batched=False):
    job = {
        "id": uuid.uuid4().hex[:8], "path": str(f), "status": "queued", "progress": 0,
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": prompt_src, "hotwords": hotwords, "hotwords_source": hot_src,
        "vad_filter": vad_filter, "formats": formats, "output_dir": str(out_dir),
        "overwrite": overwrite, "outputs": [], "duration": None, "error": None,
        "created": now_iso(), "started": None, "finished": None, "source": source,
        "batched": bool(batched), "resumed": 0,
    }
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    JOB_QUEUE.put(job["id"])
    log.info("Queued job %s: %s", job["id"], job["path"])
    return job, ev


class LocalRequest(BaseModel):
    path: str                          # файл ИЛИ папка на диске сервера
    language: Optional[str] = None
    model: Optional[str] = None
    formats: Optional[str] = None      # по умолчанию DEFAULT_FORMATS (md,srt)
    task: str = "transcribe"
    prompt: Optional[str] = None       # иначе берётся из whisper_prompt.txt рядом с аудио
    hotwords: Optional[str] = None     # иначе из whisper_hotwords.txt
    vad_filter: bool = True
    output_dir: Optional[str] = None
    overwrite: bool = False
    recursive: bool = False            # для папки: включая подпапки
    skip_existing: Optional[bool] = None  # по умолчанию: True для папки, False для файла
    batched: bool = False              # пакетный режим: в разы быстрее, куски распознаются независимо
    wait: bool = False


@app.post("/v1/local/transcribe")
def local_transcribe(req: LocalRequest, authorization: str = Header(None)):
    """Файл -> одна задача. Папка -> задача на каждый аудио/видеофайл. Ответ: {jobs, skipped}."""
    check_auth(authorization)
    src = Path(req.path)
    if not src.exists():
        raise HTTPException(404, f"Path not found on server: {req.path}")
    check_allowed_path(src)
    if req.output_dir:
        check_allowed_path(Path(req.output_dir))
    model = resolve_model(req.model)
    formats = parse_formats(req.formats)

    if src.is_dir():
        pattern = "**/*" if req.recursive else "*"
        files = sorted(p for p in src.glob(pattern) if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        if not files:
            raise HTTPException(404, f"No audio/video files in folder: {req.path}")
        base = src.resolve()
    else:
        files, base = [src], None
    skip_existing = (base is not None) if req.skip_existing is None else req.skip_existing
    if req.overwrite:
        skip_existing = False

    jobs, skipped, events = [], [], []
    for f in files:
        f = f.resolve()
        if req.output_dir:
            out_dir = Path(req.output_dir) / (f.parent.relative_to(base) if base else "")
        else:
            out_dir = f.parent
        if skip_existing and outputs_exist(out_dir, f.stem, formats):
            skipped.append(str(f))
            continue
        prompt, prompt_src = (req.prompt, "request") if req.prompt else find_hint(f.parent, base, PROMPT_FILE)
        hotwords, hot_src = (req.hotwords, "request") if req.hotwords else find_hint(f.parent, base, HOTWORDS_FILE)
        job, ev = enqueue_job(f, out_dir, model, formats, req.language, req.task, prompt, prompt_src,
                              hotwords, hot_src, req.vad_filter, req.overwrite, batched=req.batched)
        jobs.append(job)
        events.append(ev)
    prune_jobs()
    if skipped:
        log.info("Skipped %d file(s) with existing results", len(skipped))
    if req.wait:
        for ev in events:
            ev.wait()
    return {"jobs": [public(j) for j in jobs], "skipped": skipped}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, authorization: str = Header(None)):
    check_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return public(job)


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, authorization: str = Header(None)):
    """Убирает задачу из списка. В очереди — снимается (воркер её пропустит); идущую прервать нельзя.
    Файлы результатов на диске не удаляются."""
    check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if job["status"] == "running":
            raise HTTPException(409, "Задача уже выполняется — прервать её нельзя")
        was = job["status"]
        job["status"] = "removed"  # ответ wait=true покажет, что задачу сняли
        JOBS.pop(job_id)
    save_jobs()
    ev = JOB_EVENTS.pop(job_id, None)
    if ev:
        ev.set()
    log.info("Job %s removed from the list (%s)", job_id, was)
    return {"ok": True, "removed": job_id, "was": was}


@app.post("/v1/jobs/{job_id}/stop")
def stop_job(job_id: str, authorization: str = Header(None)):
    """Остановить задачу: в очереди — сразу, идущую — после текущего сегмента (обычно секунды),
    затем модель выгружается из видеопамяти. Задачу можно запустить снова: POST /v1/jobs/{id}/rerun
    (ссылка на папку продолжит со следующего непройденного файла, текущий файл — заново)."""
    check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        was = job["status"]
        if was == "queued":
            job.update(status="stopped", finished=now_iso(), stage="")
        elif was == "running":
            job["stop_requested"] = True
            job["stage"] = "останавливаю…"
        else:
            raise HTTPException(409, f"Задача не идёт и не в очереди (статус {was})")
    save_jobs()
    if was == "queued":
        ev = JOB_EVENTS.pop(job_id, None)
        if ev:
            ev.set()
    log.info("Job %s: stop requested (%s)", job_id, was)
    return {"ok": True, "id": job_id, "was": was}


@app.post("/v1/jobs/stop-all")
def stop_all_jobs(authorization: str = Header(None)):
    """«Остановить все»: очередь — сразу в stopped (следующая задача не загрузит модель снова),
    идущая — после текущего сегмента, затем модель выгружается. Если ничего не шло — выгрузка сразу."""
    check_auth(authorization)
    with JOBS_LOCK:  # под тем же замком, под которым воркер берёт задачу: новая не проскочит
        stopped = [j for j in JOBS.values() if j["status"] == "queued"]
        running = [j for j in JOBS.values() if j["status"] == "running"]
        for j in stopped:
            j.update(status="stopped", finished=now_iso(), stage="")
        for j in running:
            j["stop_requested"] = True
            j["stage"] = "останавливаю…"
    save_jobs()
    for j in stopped:
        ev = JOB_EVENTS.pop(j["id"], None)
        if ev:
            ev.set()
    unloaded = [] if running else manager.unload()  # идущая выгрузит модель сама, когда остановится
    log.info("Stop all: %d queued stopped, %d running stopping, unloaded %s",
             len(stopped), len(running), unloaded)
    return {"ok": True, "stopped": [j["id"] for j in stopped], "stopping": [j["id"] for j in running],
            "unloaded": unloaded}


@app.post("/v1/jobs/{job_id}/rerun")
def rerun_job(job_id: str, authorization: str = Header(None)):
    """Снова поставить в очередь остановленную задачу или задачу с ошибкой (в конец очереди)."""
    check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if job["status"] not in ("stopped", "error"):
            raise HTTPException(409, f"Запустить снова можно только остановленную задачу или с ошибкой "
                                     f"(статус {job['status']})")
        job.update(status="queued", error=None, stage="", finished=None, interrupts=0,
                   reruns=(job.get("reruns") or 0) + 1)
        if job.get("kind") != "url":
            job["progress"] = 0
        job.pop("stop_requested", None)
    JOB_QUEUE.put(job_id)
    save_jobs()
    log.info("Job %s re-queued by user", job_id)
    return {"ok": True, "job": public(job)}


@app.get("/v1/jobs")
def list_jobs(authorization: str = Header(None)):
    check_auth(authorization)
    return [public(j) for j in sorted(list(JOBS.values()), key=lambda j: j["created"], reverse=True)]


# ---------------- WEB: upload into inbox as background jobs, download results ----------------
def _safe_name(name):
    name = Path(name or "audio").name
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "audio"


@app.post("/v1/upload")
def upload(
    files: List[UploadFile] = File(...),
    language: str = Form(None),
    formats: str = Form(None),
    model: str = Form(None),
    prompt: str = Form(None),
    hotwords: str = Form(None),
    batched: bool = Form(False),
    authorization: str = Header(None),
):
    """Файлы с любого устройства -> INBOX_DIR/<дата>/ -> фоновые задачи; результаты рядом в inbox."""
    check_auth(authorization)
    name = resolve_model(model)
    fmts = parse_formats(formats)
    day_dir = Path(INBOX_DIR) / datetime.now().strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for uf in files:
        dst = day_dir / _safe_name(uf.filename)
        if dst.exists():
            dst = dst.with_name(f"{dst.stem}_{datetime.now():%H%M%S}{dst.suffix}")
        with open(dst, "wb") as out:
            shutil.copyfileobj(uf.file, out, 1024 * 1024)
        job, _ = enqueue_job(dst, day_dir, name, fmts, language or None, "transcribe",
                             prompt or None, "request" if prompt else None,
                             hotwords or None, "request" if hotwords else None, source="web",
                             batched=batched)
        jobs.append(job)
    prune_jobs()
    return {"jobs": [public(j) for j in jobs]}


@app.get("/v1/jobs/{job_id}/result")
def job_result(job_id: str, fmt: str = "md", authorization: str = Header(None), key: str = None):
    """Скачать результат задачи. key= — для ссылок из браузера, когда задан API_KEY."""
    check_auth(authorization or (f"Bearer {key}" if key else None))
    job = JOBS.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Result not ready")
    ext = ".zip" if fmt == "zip" else OUTPUT_FORMATS.get(fmt)
    path = next((o for o in job["outputs"] if ext and o.endswith(ext)), None)
    if not path or not Path(path).is_file():
        raise HTTPException(404, f"No {fmt} output for this job")
    if fmt == "zip":
        return FileResponse(path, media_type="application/zip", filename=Path(path).name)
    media = "text/markdown" if fmt == "md" else "application/json" if fmt == "json" else "text/plain"
    return FileResponse(path, media_type=media + "; charset=utf-8", filename=Path(path).name)


# ---------------- MODE C: BY LINK (online video, Google Drive, Yandex Disk) ----------------
# Медиа не сохраняется: поток идёт в ffmpeg (напрямую по URL или через pipe из yt-dlp),
# на выходе PCM в памяти. На диск пишутся только результаты (INBOX_DIR/<дата>/...).
HTTP_TIMEOUT = 60
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
GDRIVE_FOLDER_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders/|embeddedfolderview\?(?:[^#]*&)?id=)([\w-]{20,})")
GDRIVE_FILE_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:file/d/|open\?(?:[^#]*&)?id=|uc\?(?:[^#]*&)?id=)([\w-]{20,})"
    r"|drive\.usercontent\.google\.com/download\?(?:[^#]*&)?id=([\w-]{20,})")
YADISK_RE = re.compile(r"https?://(?:disk\.yandex\.[a-z]+|disk\.360\.yandex\.[a-z]+|yadi\.sk)/", re.I)
YADISK_API = "https://cloud-api.yandex.net/v1/disk/public/resources"
GDRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"


def _part(name):
    """Безопасное имя файла/папки для Windows, не длиннее 120 символов."""
    return _safe_name(name)[:120].strip(" .") or "audio"


def _is_media(name, mime=""):
    return Path(name).suffix.lower() in AUDIO_EXTS or (mime or "").startswith(("audio/", "video/"))


def _split_rel(rel):
    """'Папка/Подпапка/Доклад.mp4' -> ('Папка/Подпапка', 'Доклад'); расширение срезается, только если это медиа."""
    parts = rel.split("/")
    name = parts[-1]
    stem = Path(name).stem if Path(name).suffix.lower() in AUDIO_EXTS else name
    return "/".join(parts[:-1]), stem or "audio"


def _too_many(items):
    if len(items) > URL_MAX_ITEMS:
        raise RuntimeError(f"Больше {URL_MAX_ITEMS} файлов по ссылке (URL_MAX_ITEMS)")


# --- ffmpeg: вход по URL или из pipe -> mono 16 kHz float32 в памяти
def _ffmpeg_cmd(inp, headers=None):
    if not FFMPEG:
        raise RuntimeError("Для ссылок нужен ffmpeg (FFMPEG_PATH или PATH)")
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if inp.startswith(("http://", "https://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_on_network_error", "1",
                "-reconnect_delay_max", "30", "-rw_timeout", "120000000"]
        if headers:
            cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]
    return cmd + ["-i", inp, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]


def _pcm(raw, what):
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    if audio.size < 1600:  # < 0.1 с
        raise RuntimeError(f"Нет звука: {what}")
    return audio


def decode_url(url, headers=None):
    r = subprocess.run(_ffmpeg_cmd(url, headers), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr.decode("utf-8", "replace").strip()[-500:])
    return _pcm(r.stdout, url)


def decode_ytdlp_pipe(url, fmt):
    """yt-dlp -o - | ffmpeg -i pipe:0. yt-dlp сам качает кусками/фрагментами (YouTube, HLS, DASH)."""
    ydl = subprocess.Popen(
        [sys.executable, "-m", "yt_dlp", "-f", fmt, "-o", "-", "--no-playlist", "--no-part",
         "--quiet", "--no-warnings", "--no-progress", url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ff = subprocess.Popen(_ffmpeg_cmd("pipe:0"), stdin=ydl.stdout,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ydl.stdout.close()  # чтобы yt-dlp получил EPIPE, если ffmpeg завершится раньше
    ydl_err = []
    t = threading.Thread(target=lambda: ydl_err.append(ydl.stderr.read()), daemon=True)
    t.start()
    out, ff_err = ff.communicate()
    ydl.wait()
    t.join(5)
    if ydl.returncode != 0 or ff.returncode != 0:
        msg = (b"".join(ydl_err) or ff_err).decode("utf-8", "replace").strip()
        raise RuntimeError(f"yt-dlp/ffmpeg: {msg[-500:]}")
    return _pcm(out, url)


def decode_ytdlp_direct(url, fmt):
    """Запасной путь: прямой URL выбранного формата -> ffmpeg (умеет seek, если moov в конце mp4)."""
    from yt_dlp import YoutubeDL
    with YoutubeDL({"quiet": True, "no_warnings": True, "format": fmt, "noplaylist": True,
                    "socket_timeout": 30}) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("requested_formats") or [info]
    f = next((x for x in fmts if x.get("acodec") not in (None, "none")), fmts[0])
    if not f.get("url"):
        raise RuntimeError("yt-dlp не вернул URL потока")
    return decode_url(f["url"], f.get("http_headers"))


def decode_ytdlp(url, fmt=None):
    fmt = fmt or YTDLP_FORMAT
    try:
        return decode_ytdlp_pipe(url, fmt)
    except Exception as e:
        log.info("pipe failed (%s), trying direct stream URL", str(e)[:200])
        try:
            return decode_ytdlp_direct(url, fmt)
        except Exception as e2:
            raise RuntimeError(f"{e}; direct: {e2}") from None


# --- Google Drive
def _cd_filename(cd):
    m = re.search(r"filename\*=(?:UTF-8|utf-8)''([^;]+)", cd)
    if m:
        return urllib.parse.unquote(m.group(1).strip().strip('"'))
    m = re.search(r'filename="?([^";]+)"?', cd)
    return m.group(1).strip() if m else None


def gdrive_direct(fid):
    """(прямой URL исходного файла, имя файла, заголовки) — с обходом страницы «не удалось проверить на вирусы»."""
    s = requests.Session()
    s.headers["User-Agent"] = BROWSER_UA
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    for _ in range(2):
        r = s.get(url, stream=True, timeout=HTTP_TIMEOUT)
        cd = r.headers.get("Content-Disposition", "")
        if r.ok and cd:
            r.close()
            cookie = "; ".join(f"{c.name}={c.value}" for c in s.cookies)
            hdrs = {"User-Agent": BROWSER_UA, **({"Cookie": cookie} if cookie else {})}
            return r.url, _cd_filename(cd) or fid, hdrs
        page = r.text
        r.close()
        tag = re.search(r'<form\b[^>]*id="download-form"[^>]*>', page)
        if not tag:
            if r.status_code in (403, 404) or "ServiceLogin" in page or "accounts.google.com" in r.url:
                raise RuntimeError("Google Drive: нет доступа к файлу — нужен доступ «Все, у кого есть ссылка»")
            raise RuntimeError(f"Google Drive: не удалось получить файл (HTTP {r.status_code})")
        action = htmllib.unescape(re.search(r'action="([^"]+)"', tag.group(0)).group(1))
        form = page[tag.end():page.find("</form>", tag.end())]
        params = {k: htmllib.unescape(v) for k, v in
                  re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form)}
        url = action + ("&" if "?" in action else "?") + urllib.parse.urlencode(params)
    raise RuntimeError("Google Drive: не удалось подтвердить скачивание")


GDRIVE_ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-([\w-]+)".*?<a href="([^"]*)".*?'
    r'<div class="flip-entry-list-icon"><img src="([^"]*)".*?<div class="flip-entry-title">(.*?)</div>', re.S)


def _gdrive_listing(folder_id):
    """(название папки, [(id, имя, mime по иконке, это_папка)]) — со страницы embeddedfolderview
    (публичная, без ключа; внутреннее API Drive, которым пользуется yt-dlp, отвечает 400)."""
    r = requests.get("https://drive.google.com/embeddedfolderview", params={"id": folder_id},
                     headers={"User-Agent": BROWSER_UA}, timeout=HTTP_TIMEOUT)
    if r.status_code in (403, 404) or "flip-entries" not in r.text:
        raise RuntimeError("Google Drive: папка недоступна — нужен доступ «Все, у кого есть ссылка»")
    m = re.search(r"<title>(.*?)</title>", r.text, re.S)
    title = htmllib.unescape(m.group(1)).strip() if m else folder_id
    entries = []
    for iid, href, icon, name in GDRIVE_ENTRY_RE.findall(r.text):
        mt = re.search(r"/type/([^?\"]+)", icon)
        mime = urllib.parse.unquote(mt.group(1)) if mt else ""
        is_dir = "/folders/" in href or mime == GDRIVE_FOLDER_MIME
        entries.append((iid, htmllib.unescape(name).strip(), mime, is_dir))
    return title, entries


def gdrive_folder(fid, url):
    """Рекурсивный список медиа в публичной папке Google Drive (подпапки -> пути вида 'A/B/файл')."""
    title, entries = _gdrive_listing(fid)
    items, seen = [], {fid}

    def walk(entries, prefix, depth):
        for iid, name, mime, is_dir in entries:
            name = _part(name or iid)
            if is_dir:
                if iid not in seen and depth < 30:
                    seen.add(iid)
                    walk(_gdrive_listing(iid)[1], f"{prefix}{name}/", depth + 1)
            elif _is_media(name, mime):
                items.append({"rel": prefix + name, "kind": "gdrive", "id": iid, "mime": mime,
                              "url": f"https://drive.google.com/file/d/{iid}"})
                _too_many(items)

    walk(entries, "", 0)
    return title, items


def gdrive_audio(item):
    # видео: сначала только звуковая дорожка из транскодов Drive (мало трафика), иначе исходный файл
    if not item.get("mime", "").startswith("audio/"):
        try:
            return decode_ytdlp_pipe(item["url"], "bestaudio")
        except Exception as e:
            log.info("Drive audio-only stream unavailable (%s), using source file", str(e)[:200])
    u, _name, hdrs = gdrive_direct(item["id"])
    return decode_url(u, hdrs)


# --- Яндекс Диск (публичное API, без ключа)
def _ya_get(endpoint, public_key, path=None, **params):
    params = {"public_key": public_key, **params}
    if path:
        params["path"] = path
    r = requests.get(YADISK_API + endpoint, params=params, timeout=HTTP_TIMEOUT)
    if r.status_code == 404:
        raise RuntimeError("Яндекс Диск: ресурс не найден или ссылка закрыта")
    if not r.ok:
        raise RuntimeError(f"Яндекс Диск: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


YADISK_SUB_RE = re.compile(r"^(https?://[^/]+/(?:d|i)/[^/?#]+)(/[^?#]*)?")


def _ya_split(url):
    """Ссылка на подпапку внутри публичной папки (…/d/<ключ>/Папка/Подпапка) -> (ссылка на папку, '/Папка/Подпапка').
    API Яндекса принимает путь только отдельным параметром; целиком такая ссылка даёт 404."""
    m = YADISK_SUB_RE.match(url.strip())
    if not m:
        return url, None
    sub = urllib.parse.unquote(m.group(2) or "").rstrip("/")
    return m.group(1), (sub or None)


def yadisk_list(url):
    url, start = _ya_split(url)
    root = _ya_get("", url, start, limit=200)
    if root.get("type") == "file":
        return None, [{"rel": _part(root["name"]), "kind": "yadisk", "public_key": url, "path": start,
                       "url": url + (start or "")}]
    items = []

    def walk(path, prefix, data, depth):
        offset = 0
        while True:
            emb = data.get("_embedded") or {}
            batch = emb.get("items") or []
            for it in batch:
                name = _part(it["name"])
                if it["type"] == "dir":
                    if depth < 30:
                        walk(it["path"], f"{prefix}{name}/", _ya_get("", url, it["path"], limit=200), depth + 1)
                elif it.get("media_type") in ("video", "audio") or _is_media(name, it.get("mime_type")):
                    items.append({"rel": prefix + name, "kind": "yadisk", "public_key": url,
                                  "path": it["path"], "url": f"{url} :: {it['path']}"})
                    _too_many(items)
            offset += len(batch)
            if not batch or offset >= emb.get("total", 0):
                return
            data = _ya_get("", url, path, limit=200, offset=offset)

    walk(start or "/", "", root, 0)
    return root.get("name"), items


def yadisk_audio(item):
    # ссылка на скачивание живёт ограниченное время, поэтому берём её прямо перед обработкой
    href = _ya_get("/download", item["public_key"], item["path"])["href"]
    return decode_url(href, {"User-Agent": BROWSER_UA})


# --- онлайн-видео и плейлисты (всё, что умеет yt-dlp)
def ytdlp_list(url):
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True,
            "socket_timeout": 30}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("_type") != "playlist":
            title = info.get("title") or info.get("id") or "video"
            return None, [{"rel": _part(title), "title": title, "kind": "ytdlp",
                           "url": info.get("webpage_url") or url}]
        items = []

        def walk(pl, prefix, depth):
            for e in pl.get("entries") or []:
                if not e:
                    continue
                eurl = e.get("url") or e.get("webpage_url")
                title = e.get("title") or e.get("id") or "video"
                ie_key = (e.get("ie_key") or "").lower()
                nested = e.get("_type") == "playlist" or (
                    e.get("_type") in ("url", "url_transparent")
                    and any(k in ie_key for k in ("tab", "playlist", "folder", "album", "channel")))
                if nested and depth < 3:
                    sub = e if e.get("_type") == "playlist" else ydl.extract_info(eurl, download=False)
                    walk(sub, f"{prefix}{_part(title)}/", depth + 1)
                elif eurl:
                    items.append({"rel": prefix + _part(title), "title": title, "kind": "ytdlp", "url": eurl})
                    _too_many(items)

        walk(info, "", 0)
    return info.get("title") or info.get("id"), items


def list_url_items(url):
    """(название, [элементы]); элемент: rel (путь с подпапками), kind, url и данные для скачивания."""
    m = GDRIVE_FOLDER_RE.search(url)
    if m:
        return gdrive_folder(m.group(1), url)
    m = GDRIVE_FILE_RE.search(url)
    if m:
        fid = m.group(1) or m.group(2)
        _u, name, _h = gdrive_direct(fid)
        return None, [{"rel": _part(name), "kind": "gdrive", "id": fid, "mime": "",
                       "url": f"https://drive.google.com/file/d/{fid}"}]
    if YADISK_RE.match(url):
        return yadisk_list(url)
    return ytdlp_list(url)


def item_audio(item):
    if item["kind"] == "gdrive":
        return gdrive_audio(item)
    if item["kind"] == "yadisk":
        return yadisk_audio(item)
    return decode_ytdlp(item["url"])


def _unique_path(p: Path):
    if not p.exists():
        return p
    return p.with_name(f"{p.stem}_{datetime.now():%H%M%S}{p.suffix}")


NETWORK_ERROR_RE = re.compile(
    r"timed? ?out|timeout|connection|connect|network|unreachable|reset by peer|broken pipe|"
    r"name resolution|getaddrinfo|resolve host|temporar|ssl|eof occurred|incomplete ?read|"
    r"i/o error|input/output error|http error 5\d\d|\b(429|500|502|503|504)\b|too many requests|"
    r"10054|10060|10061|10065|winerror 121", re.I)


def is_network_error(e):
    """Похоже на обрыв связи (стоит повторить), а не на постоянную ошибку (удалённое видео,
    неподдерживаемая ссылка, нет ffmpeg, слишком много файлов) — те не ждут 30+60+90 с."""
    if isinstance(e, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
        return True
    return bool(NETWORK_ERROR_RE.search(f"{type(e).__name__}: {e}"))


def retry_pause(job, delay):
    """Пауза перед повтором шагами по 1 с: «Остановить» не ждёт её конца."""
    left = delay
    while left > 0:
        if job.get("stop_requested"):
            raise JobStopped()
        step = min(1.0, left)
        time.sleep(step)
        left -= step
    if job.get("stop_requested"):
        raise JobStopped()


def with_retries(fn, job, what):
    """Обрыв связи: повторить fn() до URL_RETRIES раз с растущей паузой (30, 60, 90 с)."""
    for attempt in range(URL_RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= URL_RETRIES or not is_network_error(e):
                raise
            delay = URL_RETRY_DELAY * (attempt + 1)
            log.warning("job %s: %s failed (%s), retry %d/%d in %.0fs", job["id"], what,
                        str(e)[:200], attempt + 1, URL_RETRIES, delay)
            job["stage"] = (f"нет связи? повтор {attempt + 1}/{URL_RETRIES} через {delay:.0f} с: {what}")
            retry_pause(job, delay)


def _item_key(it):
    return f"{it['rel']}|{it.get('url') or it.get('id') or it.get('path') or ''}"


def run_url_job(job):
    """Состояние для возобновления — в job["resume"] (сохраняется в STATE_FILE после каждого файла):
    после перезапуска готовые файлы папки/плейлиста не распознаются заново, упавшие — повторяются."""
    job.update(status="running", started=now_iso(), stage="получаю список файлов по ссылке")
    st = job.get("resume") or {}
    title, items = with_retries(lambda: list_url_items(job["path"]), job, "список файлов")
    if not items:
        raise RuntimeError("По ссылке не найдено аудио или видео")
    n, multi = len(items), len(items) > 1
    files_map, stems_map = dict(st.get("files", {})), dict(st.get("stems", {}))
    done_keys = set(st.get("done", []))
    lost = {k for k in done_keys if not all(Path(x).is_file() for x in files_map.get(k, []))}
    if lost:  # результаты удалили между запусками — распознать эти файлы заново
        log.warning("URL job %s: %d finished item(s) lost their files, redoing", job["id"], len(lost))
        done_keys -= lost
        for k in lost:
            files_map.pop(k, None)
            stems_map.pop(k, None)
    job.update(title=title or items[0].get("title") or items[0]["rel"], items_total=n,
               items_done=sum(_item_key(it) in done_keys for it in items), errors=[])
    # продолжение после перезапуска или после «Остановить» → «Запустить снова»: та же папка результатов
    if job.get("output_dir") and (job.get("resumed") or job.get("reruns") or st):
        root = Path(job["output_dir"])
    else:
        day_dir = Path(INBOX_DIR) / datetime.now().strftime("%Y-%m-%d")
        root = _unique_path(day_dir / _part(job["title"])) if multi else day_dir
    root.mkdir(parents=True, exist_ok=True)
    job["output_dir"] = str(root)
    log.info("URL job %s: %d item(s) from %s%s", job["id"], n, job["path"],
             f", {job['items_done']} already done" if job["items_done"] else "")

    if files_map:
        written = [Path(x) for k in sorted(done_keys) for x in files_map.get(k, [])]
        used = {(stems_map[k][0], stems_map[k][1].lower()) for k in done_keys if k in stems_map}
    else:  # состояние без поэлементной разбивки
        written = [Path(x) for x in st.get("written", []) if Path(x).is_file()]
        used = {(u[0], u[1].lower()) for u in st.get("used", [])}
    total_dur, shares_acc = float(st.get("dur", 0.0)), dict(st.get("shares", {}))
    errors = []
    should_stop = _stop_check(job)
    for i, it in enumerate(items):
        key = _item_key(it)
        if key in done_keys:
            continue
        if should_stop():
            raise JobStopped()
        rel_dir, stem = _split_rel(it["rel"])
        where = f"{i + 1}/{n} {it['rel']}" if multi else it["rel"]
        job.update(stage=f"скачиваю звук: {where}", progress=int(i * 100 / n))
        try:
            audio = with_retries(lambda it=it: item_audio(it), job, where)
            job["stage"] = f"распознаю: {where}"
            segs, info = transcribe_audio(
                audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
                progress=lambda p, i=i: job.__setitem__("progress", int((i * 100 + p) / n)),
                label=f"job {job['id']} {where}", hotwords=job["hotwords"],
                batched=job.get("batched", False), should_stop=should_stop)
            del audio
            out_dir = root / rel_dir if rel_dir else root
            out_dir.mkdir(parents=True, exist_ok=True)
            base_stem, k = stem, 2
            if multi:  # одинаковые имена в одной папке (a.mp4 и a.mkv, одноимённые видео плейлиста)
                while (rel_dir, stem.lower()) in used:
                    stem, k = f"{base_stem} ({k})", k + 1
            elif outputs_exist(out_dir, stem, job["formats"]):
                stem = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
            used.add((rel_dir, stem.lower()))
            meta = {"model": job["model"], "task": job["task"], "source": it["rel"],
                    "source_url": it.get("url"), "title": it.get("title"),
                    "language_mode": "multi" if job["language"] == "multi" else None,
                    "prompt_source": job["prompt_source"], "hotwords_source": job["hotwords_source"]}
            item_files = []
            for f in job["formats"]:
                p = out_dir / f"{stem}{OUTPUT_FORMATS[f]}"
                p.write_text(render(f, segs, info, meta), encoding="utf-8")
                written.append(p)
                item_files.append(str(p))
            files_map[key], stems_map[key] = item_files, [rel_dir, stem]
            total_dur += info.duration or 0
            for l, v in language_shares(segs).items():
                shares_acc[l] = shares_acc.get(l, 0) + v * (info.duration or 0)
            job["items_done"] += 1
            job["interrupts"] = 0  # продвинулись: счётчик прерываний подряд начинается заново
            done_keys.add(key)
            # новый объект целиком (а не правка на месте) — save_jobs сериализует его без гонок
            job["resume"] = {"done": sorted(done_keys), "written": [str(x) for x in written],
                             "used": [list(u) for u in used], "files": dict(files_map),
                             "stems": dict(stems_map), "dur": total_dur,
                             "shares": dict(shares_acc)}
            save_jobs()
        except JobStopped:
            raise
        except Exception as e:
            if should_stop():  # ошибка из-за остановки (оборванное скачивание) — не ошибка файла
                raise JobStopped() from e
            if not multi:
                raise
            log.exception("URL job %s: item failed: %s", job["id"], it["rel"])
            errors.append(f"{it['rel']}: {e}")
            job["errors"] = list(errors)

    if job["items_done"] == 0:
        raise RuntimeError("Ни один файл не распознан: " + "; ".join(errors[:3]))
    outputs = [str(p) for p in written]
    if multi:
        job["stage"] = "упаковываю zip"
        zpath = _unique_path(root.with_suffix(".zip"))
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for p in written:
                z.write(p, p.relative_to(root).as_posix())
            if errors:
                z.writestr("_errors.txt", "\n".join(errors) + "\n")
        outputs = [str(zpath)]
    tot = sum(shares_acc.values()) or 1
    shares = dict(sorted(((l, v / tot) for l, v in shares_acc.items()), key=lambda x: -x[1]))
    job.update(status="done", progress=100, outputs=outputs, stage="", errors=errors,
               language=next(iter(shares), None), languages={l: round(v, 3) for l, v in shares.items()},
               duration=round(total_dur, 1))


def enqueue_url_job(url, model, formats, language, task, prompt, hotwords, vad_filter=True,
                    batched=False):
    job = {
        "id": uuid.uuid4().hex[:8], "kind": "url", "path": url, "title": None, "status": "queued",
        "progress": 0, "stage": "", "items_total": None, "items_done": 0, "errors": [],
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": "request" if prompt else None, "hotwords": hotwords,
        "hotwords_source": "request" if hotwords else None, "vad_filter": vad_filter,
        "formats": formats, "output_dir": None, "overwrite": False, "outputs": [], "duration": None,
        "error": None, "created": now_iso(), "started": None, "finished": None, "source": "url",
        "batched": bool(batched), "resumed": 0,
    }
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    JOB_QUEUE.put(job["id"])
    log.info("Queued URL job %s: %s", job["id"], url)
    return job, ev


class UrlRequest(BaseModel):
    url: str                           # одна ссылка или несколько через перевод строки/пробел
    language: Optional[str] = None
    model: Optional[str] = None
    formats: Optional[str] = None      # по умолчанию DEFAULT_FORMATS (md,srt)
    task: str = "transcribe"
    prompt: Optional[str] = None
    hotwords: Optional[str] = None
    vad_filter: bool = True
    batched: bool = False              # пакетный режим: в разы быстрее, куски распознаются независимо
    wait: bool = False


@app.post("/v1/url/transcribe")
def url_transcribe(req: UrlRequest, authorization: str = Header(None)):
    """Ссылка -> задача. Одно видео -> файлы форматов; папка/плейлист -> один zip со структурой папок."""
    check_auth(authorization)
    urls = [u for u in req.url.split() if u]
    bad = [u for u in urls if not re.match(r"https?://", u, re.I)]
    if not urls or bad:
        raise HTTPException(400, f"Нужны ссылки http(s)://. Неверные: {bad}")
    model = resolve_model(req.model)
    formats = parse_formats(req.formats)
    jobs, events = [], []
    for u in urls:
        job, ev = enqueue_url_job(u, model, formats, req.language, req.task, req.prompt or None,
                                  req.hotwords or None, req.vad_filter, batched=req.batched)
        jobs.append(job)
        events.append(ev)
    prune_jobs()
    if req.wait:
        for ev in events:
            ev.wait()
    return {"jobs": [public(j) for j in jobs]}


WEB_PAGE = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whisper</title>
<style>
 body{font:15px/1.4 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px;color:#222;background:#fafafa}
 h1{font-size:20px;margin:0 0 12px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
 .live{margin-left:auto;display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:400;color:#555;font-variant-numeric:tabular-nums}
 .dot{width:8px;height:8px;border-radius:50%;background:#cbd5e1;flex:none}
 .live.on .dot{background:#22c55e;animation:pulse 2s ease-out infinite}
 .live.off .dot{background:#f59e0b}
 @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,197,94,.55)}70%{box-shadow:0 0 0 6px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
 @media (prefers-reduced-motion:reduce){.live.on .dot{animation:none}} .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px;margin-bottom:14px}
 label{display:block;margin:8px 0 4px;font-size:13px;color:#555} input[type=text],select{width:100%;padding:8px;box-sizing:border-box;border:1px solid #ccc;border-radius:6px}
 .row{display:flex;gap:10px;flex-wrap:wrap} .row>div{flex:1;min-width:140px}
 button{margin-top:12px;padding:10px 18px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-size:15px}
 button:disabled{background:#94a3b8} button.stopall{background:#b91c1c;margin-left:8px} button.stopall:disabled{background:#94a3b8} .muted{color:#777;font-size:13px}
 table{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed} td{padding:6px 4px;border-top:1px solid #eee;vertical-align:top;overflow-wrap:anywhere}
 td.st{width:34%} td.x{width:28px;white-space:nowrap;text-align:right} button.x{margin:0;padding:0 4px;background:none;color:#999;font-size:16px;line-height:1} button.x:hover{color:#b91c1c}
 .bar{height:6px;background:#e5e7eb;border-radius:3px;overflow:hidden;margin-top:4px} .bar>i{display:block;height:100%;background:#2563eb}
 .err{color:#b91c1c} .ok{color:#15803d} a{margin-right:8px}
</style></head><body>
<h1>Whisper — распознавание речи <span id=live class=live title="Очередь пуста"><i class=dot></i><span id=livetxt></span></span></h1>
<div class="card">
 <label>Файлы (аудио или видео, можно несколько)</label><input id="files" type="file" multiple accept="audio/*,video/*">
 <label>…или ссылки, по одной в строке: YouTube и другие видеосайты, плейлист, Google Диск, Яндекс Диск (файл или папка)</label>
 <textarea id="urls" rows="3" style="width:100%;box-sizing:border-box;padding:8px;border:1px solid #ccc;border-radius:6px" placeholder="https://disk.yandex.ru/d/...&#10;https://drive.google.com/drive/folders/...&#10;https://www.youtube.com/watch?v=..."></textarea>
 <div class="muted">Видео по ссылке не сохраняется на сервере — звук идёт потоком прямо в распознавание. Папка или плейлист → один zip, внутри та же структура папок.</div>
 <div class="row">
  <div><label>Язык</label><select id="lang"><option value="">авто (ru/en/he)</option><option value="multi">смешанные языки</option>
   <option value="ru">русский</option><option value="en">английский</option><option value="he">иврит</option></select></div>
  <div><label>Форматы</label><select id="fmt"><option value="md,srt">md + srt</option><option value="md">md</option>
   <option value="txt">txt</option><option value="srt">srt</option><option value="md,txt">md + txt</option>
   <option value="md,srt,txt,json">все</option></select></div>
  <div><label>Режим</label><select id="mode" title="Пофайлово: каждый кусок распознаётся с учётом предыдущего текста — ровнее пунктуация и термины. Пакетно: видеокарта считает много кусков разом — в 3–4 раза быстрее, куски независимы.">
   <option value="">пофайлово — точнее</option><option value="batch">пакетно — в 3–4 раза быстрее</option></select></div>
 </div>
 <label>Термины (hotwords), через запятую — необязательно</label><input id="hot" type="text" placeholder="Claude, RAG, MCP">
 <details><summary class="muted">Ещё</summary>
  <label>Подсказка-контекст (prompt)</label><input id="prompt" type="text" placeholder="Доклад про ИИ-агентов.">
  <label>API-ключ (если задан на сервере; запоминается в этом браузере)</label><input id="key" type="text">
 </details>
 <button id="go">Распознать</button>
 <button id="stopall" class="stopall" disabled title="Остановить идущую задачу и все задачи в очереди, выгрузить модель из видеопамяти. Каждую потом можно запустить снова (▶)">■ Остановить все</button>
 <div id="up" class="muted"></div><div id="ul" class="muted"></div>
</div>
<div class="card"><b>Задачи</b> <span class="muted">(обновляется сама; можно закрыть страницу и вернуться)</span>
 <table id="jobs"></table></div>
<script>
const $=id=>document.getElementById(id);
try{$("key").value=localStorage.getItem("whisperKey")||"";$("mode").value=localStorage.getItem("whisperMode")||""}catch(e){}
$("mode").onchange=()=>{try{localStorage.setItem("whisperMode",$("mode").value)}catch(e){}};
function hdr(){const k=$("key").value.trim();return k?{"Authorization":"Bearer "+k}:{}}
$("stopall").onclick=async()=>{
 $("stopall").disabled=true;
 try{const r=await fetch("/v1/jobs/stop-all",{method:"POST",headers:hdr()});
  if(!r.ok)alert("Ошибка "+r.status+": "+await r.text())}
 catch(e){alert("Ошибка сети")}
 poll();
};
$("go").onclick=()=>{
 const fs=$("files").files, links=$("urls").value.trim();
 $("up").textContent="";$("ul").textContent="";
 if(!fs.length&&!links){$("up").textContent="Выберите файлы или вставьте ссылки";return}
 try{localStorage.setItem("whisperKey",$("key").value.trim())}catch(e){}
 if(links) sendUrls(links);
 if(fs.length) upload(fs);
};
async function sendUrls(links){
 const b={url:links,formats:$("fmt").value};
 if($("lang").value) b.language=$("lang").value;
 if($("hot").value.trim()) b.hotwords=$("hot").value.trim();
 if($("prompt").value.trim()) b.prompt=$("prompt").value.trim();
 if($("mode").value=="batch") b.batched=true;
 try{
  const r=await fetch("/v1/url/transcribe",{method:"POST",headers:Object.assign({"Content-Type":"application/json"},hdr()),body:JSON.stringify(b)});
  if(r.ok){$("ul").textContent="Ссылки приняты, задачи в очереди";$("urls").value=""}
  else $("ul").textContent="Ошибка "+r.status+": "+await r.text();
 }catch(e){$("ul").textContent="Ошибка сети"}
 poll();
}
function upload(fs){
 const fd=new FormData(); for(const f of fs) fd.append("files",f);
 if($("lang").value) fd.append("language",$("lang").value);
 fd.append("formats",$("fmt").value);
 if($("hot").value.trim()) fd.append("hotwords",$("hot").value.trim());
 if($("prompt").value.trim()) fd.append("prompt",$("prompt").value.trim());
 if($("mode").value=="batch") fd.append("batched","true");
 const x=new XMLHttpRequest(); x.open("POST","/v1/upload");
 for(const [k,v] of Object.entries(hdr())) x.setRequestHeader(k,v);
 x.upload.onprogress=e=>{if(e.lengthComputable)$("up").textContent="Загрузка: "+Math.round(e.loaded/e.total*100)+"%"};
 x.onload=()=>{$("go").disabled=false;$("up").textContent=x.status==200?"Загружено, задачи в очереди":"Ошибка "+x.status+": "+x.responseText;$("files").value="";poll()};
 x.onerror=()=>{$("go").disabled=false;$("up").textContent="Ошибка сети"};
 $("go").disabled=true; x.send(fd);
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function dec(u){try{return decodeURI(u)}catch(e){return u}}  // %D0%97... -> читаемая кириллица
async function delJob(id,running){
 if(running){alert("Задача выполняется — сначала остановите её (■)");return}
 const r=await fetch("/v1/jobs/"+id,{method:"DELETE",headers:hdr()});
 if(!r.ok&&r.status!=404)alert("Ошибка "+r.status+": "+await r.text());
 poll();
}
// ■ остановить (модель выгружается из видеопамяти), ▶ запустить снова (ссылка с папкой — со следующего файла)
async function jobAct(id,act){
 const r=await fetch("/v1/jobs/"+id+"/"+act,{method:"POST",headers:hdr()});
 if(!r.ok&&r.status!=404)alert("Ошибка "+r.status+": "+await r.text());
 poll();
}
// микро-статус в заголовке: зелёная точка, пока идёт работа; для ссылки с папкой — номер файла N/всего
const TITLE=document.title;
function live(all){
 const run=all.find(j=>j.status=="running"), queued=all.filter(j=>j.status=="queued").length;
 let txt="", tip="Очередь пуста";
 if(run){
  const tot=run.items_total||0, seen=(run.items_done||0)+(run.errors||[]).length;
  txt=tot>1?Math.min(seen+1,tot)+"/"+tot:(run.progress||0)+"%";
  tip=(run.stage||"распознаю")+(run.title?" — "+run.title:"");
 }
 if(queued){txt+=(txt?" · ":"")+"+"+queued+" в очереди";if(!run)tip="Задачи ждут в очереди"}
 $("live").classList.toggle("off",false);
 $("stopall").disabled=!(run||queued);
 $("live").classList.toggle("on",!!(run||queued)); $("livetxt").textContent=txt; $("live").title=tip;
 document.title=txt?txt.split(" · ")[0]+" · "+TITLE:TITLE;
}
function liveOff(txt,tip){  // сервер недоступен или отказал: не показывать старое «работает»
 $("stopall").disabled=true;  // состояние очереди неизвестно
 $("live").classList.toggle("on",false); $("live").classList.toggle("off",true);
 $("livetxt").textContent=txt; $("live").title=tip; document.title=TITLE;
}
let pollSeq=0;
async function poll(){
 const seq=++pollSeq, ac=new AbortController(), t=setTimeout(()=>ac.abort(),8000);  // обрыв Wi-Fi/VPN: не ждать минуты TCP-таймаута
 let r,all;
 try{r=await fetch("/v1/jobs",{headers:hdr(),signal:ac.signal})}
 catch(e){if(seq==pollSeq)liveOff("нет связи","Сервер не отвечает — проверю снова через 4 с");return}
 finally{clearTimeout(t)}
 if(r.ok){try{all=await r.json()}catch(e){if(seq==pollSeq)liveOff("ошибка ответа","Сервер ответил не JSON (прокси?)");return}}
 if(seq!=pollSeq)return;  // пришёл ответ на устаревший запрос — свежий уже отрисован или в пути
 try{
  if(!r.ok){liveOff(r.status==401?"нет доступа":"ошибка "+r.status,"Сервер ответил "+r.status+(r.status==401?" — нужен API-ключ (Ещё → API-ключ)":""));$("jobs").innerHTML="<tr><td class=err>"+r.status+" — нужен API-ключ?</td></tr>";return}
  live(all); const js=all.slice(0,30); const k=$("key").value.trim(); const q=k?"&key="+encodeURIComponent(k):"";
  $("jobs").innerHTML=js.map(j=>{
   const name=j.kind=="url"?(j.title?esc(j.title)+(j.items_total>1?" <span class=muted>("+j.items_total+" файлов)</span>":""):"")+"<br><span class=muted>"+esc(dec(j.path))+"</span>"
     :esc(j.path.split(/[\\\\/]/).pop());
   const errs=(j.errors||[]).length?" <span class=err title='"+esc(j.errors.join("\\n"))+"'>, ошибок: "+j.errors.length+" (список в zip)</span>":"";
   const part=j.items_total>1?", готово файлов "+(j.items_done||0)+" из "+j.items_total:"";
   let st=j.status=="done"?"<span class=ok>готово</span>"+errs:j.status=="error"?"<span class=err>ошибка: "+esc(j.error)+"</span>":
     j.status=="stopped"?"<span class=muted>остановлена на "+(j.progress||0)+"%"+part+"</span>":
     (j.status=="running"?"идёт "+j.progress+"%"+(j.stage?"<br><span class=muted>"+esc(j.stage)+"</span>":""):"в очереди")+"<div class=bar><i style='width:"+j.progress+"%'></i></div>";
   const links=j.status=="done"?j.outputs.map(o=>{const f=o.split(".").pop();return "<a href='/v1/jobs/"+j.id+"/result?fmt="+f+q+"'>"+f+"</a>"}).join(""):"";
   const info=j.status=="done"?" <span class=muted>"+esc(j.language||"")+", "+Math.round((j.duration||0)/60)+" мин</span>":"";
   const tags=(j.batched?" · пакетно":"")+(j.resumed?" · продолжена после перезапуска":"")+(j.reruns?" · запущена снова":"");
   const id=esc(j.id), btn=(t,ic,on)=>"<button class=x title='"+t+"' onclick=\\""+on+"\\">"+ic+"</button>";
   const stop=(j.status=="running"||j.status=="queued")?btn(j.status=="running"?"Остановить и выгрузить модель из видеопамяти (потом можно запустить снова)":"Остановить (не запускать, пока не нажмёте ▶)","■","jobAct('"+id+"','stop')"):"";
   const again=(j.status=="stopped"||j.status=="error")?btn(j.kind=="url"&&j.items_total>1?"Запустить снова: продолжит со следующего непройденного файла":"Запустить снова","▶","jobAct('"+id+"','rerun')"):"";
   const x=stop+again+(j.status=="running"?"":btn(j.status=="queued"?"Снять из очереди":"Убрать из списка (файлы результатов остаются)","✕","delJob('"+id+"')"));
   return "<tr><td>"+name+info+(tags?" <span class=muted>"+tags+"</span>":"")+"<br>"+links+"</td><td class=st>"+st+"</td><td class=x>"+x+"</td></tr>"}).join("")||"<tr><td class=muted>пока пусто</td></tr>";
 }catch(e){console.error(e)}  // ошибка отрисовки — не «нет связи»
}
poll(); setInterval(poll,4000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def web_page():
    return WEB_PAGE


# ---------------- MODE B: HTTP UPLOAD (OpenAI-compatible) ----------------
@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(None),
    language: str = Form(None),
    prompt: str = Form(None),
    hotwords: str = Form(None),
    response_format: str = Form("json"),  # json | text | md | srt | vtt | verbose_json
    temperature: float = Form(None),
    task: str = Form("transcribe"),
    vad_filter: bool = Form(True),
    batched: bool = Form(False),
    authorization: str = Header(None),
):
    check_auth(authorization)
    name = resolve_model(model)
    suffix = Path(file.filename or "audio").suffix or ".bin"
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=TMP_DIR)
    try:
        shutil.copyfileobj(file.file, tmp)
        tmp.close()
        audio = load_audio(tmp.name)
    except Exception as e:
        raise HTTPException(400, f"Cannot decode audio: {e}")
    finally:
        tmp.close()
        try:
            os.remove(tmp.name)
        except OSError:
            pass

    segs, info = transcribe_audio(audio, name, language, task, prompt, vad_filter, temperature,
                                  label=f"upload {file.filename}", hotwords=hotwords, batched=batched)
    meta = {"model": name, "task": task, "source": file.filename or None,
            "language_mode": "multi" if language == "multi" else None}
    if response_format == "md":
        return PlainTextResponse(render("md", segs, info, meta), media_type="text/markdown")
    if response_format == "text":
        return PlainTextResponse(render("txt", segs, info, meta))
    if response_format == "srt":
        return PlainTextResponse(render("srt", segs, info, meta))
    if response_format == "vtt":
        return PlainTextResponse(render("vtt", segs, info, meta), media_type="text/vtt")
    if response_format == "verbose_json":
        return JSONResponse(json.loads(render("json", segs, info, meta)))
    return JSONResponse({"text": " ".join(s.text.strip() for s in segs)})


# ---------------- SERVICE ----------------
@app.get("/health")
def health():
    return {
        "status": "ok", "device": DEVICE, "compute_type": COMPUTE_TYPE, "batch_size": BATCH_SIZE,
        "default_model": DEFAULT_MODEL, "idle_timeout": IDLE_TIMEOUT, "languages": LANGUAGES,
        "allowed_roots": ALLOWED_ROOTS or "any", "decoder": FFMPEG or "PyAV", "models": manager.status(),
        "jobs_queued": sum(j["status"] == "queued" for j in list(JOBS.values())), "storage": INBOX_DIR,
    }


@app.post("/unload")
def unload(model: str = None, authorization: str = Header(None)):
    check_auth(authorization)
    return {"unloaded": manager.unload(name=model)}


if __name__ == "__main__":
    log.info("Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
             DEVICE, COMPUTE_TYPE, DEFAULT_MODEL, IDLE_TIMEOUT, FFMPEG or "PyAV", INBOX_DIR)
    restore_jobs()  # незаконченная очередь после перезапуска / отключения питания
    # log_config=None: uvicorn не перенастраивает логи, всё идёт в наши обработчики (консоль + файл)
    uvicorn.run(app, host=HOST, port=PORT, log_config=None)
