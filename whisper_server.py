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
import contextlib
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
import unicodedata
import urllib.parse
import urllib.request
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
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile  # noqa: E402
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
COOKIES_FILE = os.getenv("COOKIES_FILE", str(BASE_DIR / "cookies.txt"))  # cookies YouTube (их шлёт расширение Chrome)
# YouTube принял сервер за бота: паузы до автоповтора, минут; пусто = сразу ошибка
YT_BLOCK_DELAYS = [float(x) * 60 for x in os.getenv("YT_BLOCK_DELAYS", "30,60,120,240").split(",") if x.strip()]
# ID расширения chrome-extension/ (задан полем key в его manifest.json): cookies принимаются только от него
EXTENSION_ID = os.getenv("EXTENSION_ID", "piofoippdcapfejdhdenldhoocpifhka")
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


CYRILLIC_LANGS = {"uk", "be", "bg", "sr", "mk", "kk", "ky", "tg", "mn", "ba", "tt"}


def main_language(segs, info):
    """Основной язык записи для саммари. Доли по алфавиту различают только ru/he/латиницу («en»),
    поэтому для латиницы берётся язык, который определил Whisper (de, fr, ...)."""
    top = next(iter(language_shares(segs)), None)
    wl = getattr(info, "language", None)
    if top in (None, "en") and wl and wl not in {"ru", "he"} | CYRILLIC_LANGS:
        return wl
    if top == "ru" and wl in CYRILLIC_LANGS:  # кириллица: uk, bg, sr... — не обязательно русский
        return wl
    return top or wl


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
        f"language: {main_language(segs, info)}",  # настоящий язык, не «латиница» (de, а не en)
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


class YtBlocked(RuntimeError):
    """YouTube требует подтвердить, что запрос не от бота: ждать или обновить cookies.
    need_cookies — cookies ещё не подключены (появятся — задачу можно повторить сразу)."""

    def __init__(self, need_cookies):
        self.need_cookies = need_cookies
        super().__init__("YouTube блокирует запросы, cookies не подключены" if need_cookies else
                         "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново")


def err_text(e):
    """Текст ошибки без цветовых ANSI-кодов yt-dlp."""
    return re.sub(r"\x1b\[[0-9;]*m", "", str(e))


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


# ---------------- SUMMARY: local text LLM (llama-server, profile qwen-text) ----------------
# Профиль и порядок работы — whisper-summary-profile.md. На порту одновременно один профиль llama-server.
LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-text")
# профили, которые можно остановить ради саммари, если они простаивают
LLM_SWITCHABLE = [m.strip() for m in os.getenv("LLM_SWITCHABLE", "qwen-vision").split(",") if m.strip()]
LLM_START_SCRIPT = os.getenv("LLM_START_SCRIPT", r"C:\llama\scripts\start-text-qwen4.ps1")
LLM_STOP_SCRIPT = os.getenv("LLM_STOP_SCRIPT", r"C:\llama\scripts\stop-llama.ps1")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))      # первый запрос после сна + длинный текст
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))  # длина ответа (саммари одной части)
SUMMARY_CHUNK_CHARS = int(os.getenv("SUMMARY_CHUNK_CHARS", "60000"))  # длиннее — делим на части
SUMMARY_LANGS = ("en", "ru")


class LLMTruncated(RuntimeError):
    """Ответ модели оборван (лимит длины или контекста); text — то, что успело прийти."""

    def __init__(self, text):
        super().__init__("ответ модели оборван по лимиту длины")
        self.text = text


class TextLLM:
    """Клиент llama-server: поднять профиль qwen-text, спросить (потоком, с проверкой остановки),
    выгрузить — только если модель сейчас никто не использует (ни мы, ни другие клиенты)."""

    def __init__(self):
        self._lock = threading.RLock()  # запуск/остановка профиля
        self.active = 0                 # наши запросы прямо сейчас

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(urllib.request.Request(LLM_URL + path), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self):
        """id моделей на порту или None, если сервер не отвечает."""
        try:
            data = self._get("/v1/models")
        except Exception:
            return None
        return [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]

    def n_ctx(self):
        try:
            for m in self._get("/v1/models").get("data", []):
                if m.get("id") == LLM_MODEL:
                    return int((m.get("meta") or {}).get("n_ctx") or 0) or None
        except Exception:
            pass
        return None

    def busy(self):
        """Кто-то (в т.ч. другой клиент) сейчас обрабатывает запрос."""
        try:
            return any(s.get("is_processing") for s in self._get("/slots"))
        except Exception:
            return True  # занятость неизвестна — считаем занятым: чужой профиль не трогаем

    def _script(self, path):
        # вывод — во временный файл, не pipe: llama-server наследует хэндлы, и pipe не закроется
        with tempfile.TemporaryFile() as out:
            code = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path],
                                  stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                  timeout=900).returncode
            out.seek(0)
            raw = out.read()[-2000:]
        try:  # вывод PowerShell в файл — в кодировке консоли (OEM), не UTF-8
            text = raw.decode("oem")
        except (LookupError, UnicodeDecodeError):
            text = raw.decode("utf-8", "replace")
        text = text[-500:]
        return code, text

    def ensure(self):
        """Профиль qwen-text готов к запросу; иначе RuntimeError с понятной причиной."""
        with self._lock:
            ids = self.models()
            if ids and LLM_MODEL in ids:
                return
            if ids:
                other = [i for i in ids if i not in LLM_SWITCHABLE]
                if other:  # например qwen-coder для Claude Code — не трогаем
                    raise RuntimeError(f"порт LLM занят профилем {', '.join(ids)} — саммари не сделано")
                if self.busy():
                    raise RuntimeError(f"профиль {', '.join(ids)} сейчас занят работой — саммари не сделано")
                if self.models() != ids:  # за время проверки профиль сменился — не останавливаем вслепую
                    raise RuntimeError("профиль LLM сменился во время проверки — саммари не сделано")
                log.info("LLM: switching %s -> %s", ids, LLM_MODEL)
                self._script(LLM_STOP_SCRIPT)
            log.info("LLM: starting %s", LLM_START_SCRIPT)
            code, text = self._script(LLM_START_SCRIPT)
            ids = self.models()
            if code != 0 or not ids or LLM_MODEL not in ids:
                raise RuntimeError(f"не удалось запустить {LLM_MODEL} (код {code}): {text.strip()[-300:]}")
            log.info("LLM: %s ready", LLM_MODEL)

    @contextlib.contextmanager
    def using(self):
        """Модель занята нами (unload_if_idle её не тронет)."""
        with self._lock:
            self.active += 1
        try:
            yield
        finally:
            with self._lock:
                self.active -= 1

    def chat(self, messages, should_stop=None, progress=None):
        """Ответ модели целиком (оборван по лимиту — LLMTruncated). Поток читается по кусочкам: остановка задачи обрывает соединение,
        и llama-server прекращает генерацию."""
        body = json.dumps({"model": LLM_MODEL, "temperature": 0.3, "max_tokens": LLM_MAX_TOKENS,
                           "stream": True, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(LLM_URL + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        parts, finish = [], None
        with self._lock:
            self.active += 1
        try:
            if should_stop and should_stop():
                raise JobStopped()
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as r:
                for raw in r:
                    if should_stop and should_stop():
                        raise JobStopped()
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):  # ошибка сервера посреди потока
                        err = obj["error"]
                        raise RuntimeError("LLM: " + str(err.get("message") if isinstance(err, dict) else err))
                    try:
                        ch = obj["choices"][0]
                    except (KeyError, IndexError, TypeError):
                        continue
                    finish = ch.get("finish_reason") or finish
                    parts.append((ch.get("delta") or {}).get("content") or "")
                    if progress and len(parts) % 20 == 0:  # кусок потока ~ токен; длина ответа заранее неизвестна
                        progress(min(0.95, len(parts) / SUMMARY_EXPECTED_TOKENS))
        finally:
            with self._lock:
                self.active -= 1
        text = "".join(parts).strip()
        if finish == "length":
            raise LLMTruncated(text)
        return text

    def unload_if_idle(self):
        """Выгрузить qwen-text (stop-llama.ps1), если он запущен и его никто не использует.
        Чужие профили (vision, coder) не трогаем. True — выгрузили."""
        with self._lock:
            if self.active:
                return False
            ids = self.models()
            if not ids or LLM_MODEL not in ids:
                return False
            for _ in range(10):  # оборванный нами запрос сервер снимает не мгновенно
                if not self.busy():
                    break
                time.sleep(0.5)
            else:
                log.info("LLM: %s is busy with another client, not unloading", LLM_MODEL)
                return False
            ids = self.models()  # stop-llama.ps1 гасит любой профиль: убедиться, что это всё ещё наш
            if not ids or LLM_MODEL not in ids:
                return False
            code, _ = self._script(LLM_STOP_SCRIPT)
            log.info("LLM: %s unloaded (code %s)", LLM_MODEL, code)
            return code == 0


llm = TextLLM()

SUMMARY_PROMPTS = {
    "en": {
        "system": "You write thesis-style summaries of transcripts of lectures, talks, meetings and videos. "
                  "Use only the transcript, invent nothing. The transcript may be in any language; "
                  "always write the summary in English.",
        "task": "Write a complete thesis-style summary of the transcript below in Markdown:\n"
                "## Overview — 2–4 sentences: what it is about, who speaks, the purpose.\n"
                "Then 2–8 thematic sections in the order of the recording, each with its own short specific "
                "## heading (2–6 words, not \"Key points\"): every substantial thesis as one bullet with the "
                "timecode [hh:mm:ss] from the transcript; cover the whole recording, do not skip parts.\n"
                "## Terms and definitions — if any.\n"
                "## Conclusions and action items — if any.\n"
                "Right under every ## heading put one line starting with \"> \": what exactly this section "
                "says, at most 15 words, so that the reader can decide whether to read it.\n"
                "Reply with the summary only.",
        "part": "This is part {i} of {n} of one transcript. Summarise only this part, the whole of it up to its "
                "last timecode. Instead of the structure above write only 1–5 thematic ## sections: no Overview, no Terms, no Conclusions "
                "(they are written later for the whole recording).",
        "merge": "Below are the thematic sections of a summary of one recording; they are already in the final "
                 "document, do not repeat them. Write only the missing sections:\n"
                 "## Overview — first; 2–4 sentences: what the whole recording is about, who speaks, the purpose.\n"
                 "## Terms and definitions — if any.\n"
                 "## Conclusions and action items — if any.\n"
                 "Be brief. Right under every ## heading put one line starting with \"> \": what the section "
                 "says, at most 15 words. Reply with these sections only.",
        "index": ("Index", "Section", "Lines", "About", "Obsidian",
                  "Read the index first, then only the lines you need."),
        "title": "Summary",
    },
    "ru": {
        "system": "Ты делаешь тезисные конспекты расшифровок лекций, докладов, созвонов и видео. "
                  "Пиши только по тексту, ничего не выдумывай. Расшифровка может быть на любом языке; "
                  "конспект всегда пиши по-русски.",
        "task": "Сделай полный тезисный конспект расшифровки ниже в Markdown:\n"
                "## О чём — 2–4 предложения: тема, кто говорит, цель.\n"
                "Затем 2–8 тематических разделов в порядке записи, у каждого свой короткий конкретный "
                "заголовок ## (2–6 слов, не «Тезисы»): все существенные тезисы, по пункту на тезис, с таймкодом "
                "[чч:мм:сс] из текста; охвати всю запись, не пропускай части.\n"
                "## Термины и определения — если есть.\n"
                "## Выводы и задачи — если есть.\n"
                "Сразу под каждым заголовком ## — одна строка, начинающаяся с «> »: что именно в этом разделе, "
                "не больше 15 слов, чтобы читатель решил, нужен ли он ему.\n"
                "Ответь только конспектом.",
        "part": "Это часть {i} из {n} одной расшифровки. Сделай конспект только этой части, всей, до последнего "
                "таймкода. Вместо структуры выше напиши только 1–5 тематических разделов ##: без «О чём», терминов и выводов "
                "(они пишутся потом для всей записи).",
        "merge": "Ниже тематические разделы конспекта одной записи; они уже в готовом документе, не повторяй их. "
                 "Напиши только недостающие разделы:\n"
                 "## О чём — первым; 2–4 предложения: тема всей записи, кто говорит, цель.\n"
                 "## Термины и определения — если есть.\n"
                 "## Выводы и задачи — если есть.\n"
                 "Пиши кратко. Сразу под каждым заголовком ## — одна строка с «> »: что в разделе, не больше "
                 "15 слов. Ответь только этими разделами.",
        "index": ("Индекс", "Раздел", "Строки", "О чём", "Obsidian",
                  "Сначала прочитай индекс, затем только нужные строки."),
        "title": "Саммари",
    },
}


def _summary_lang(v):
    """Набор подсказок: ru — русский, остальные языки — английский с указанием языка ответа."""
    return v if v in SUMMARY_LANGS else "en"


def _summary_system(lang):
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    if lang in SUMMARY_LANGS:
        return P["system"]
    return P["system"].replace("always write the summary in English.",
                               f"always write the summary in the transcript's language (ISO code '{lang}').")


def _chunk_text(text, limit):
    """Делит md по абзацам на части не длиннее limit символов (абзац длиннее limit режется)."""
    parts, cur = [], ""
    for para in text.split("\n\n"):
        while len(para) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(para[:limit])
            para = para[limit:]
        if cur and len(cur) + len(para) + 2 > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


SUMMARY_EXPECTED_TOKENS = 2000  # типичная длина ответа — для полосы прогресса саммари


def summarize_md(md_text, lang="en", should_stop=None, progress=None):
    """Тезисное саммари расшифровки (.md). Длинную — частями: их разделы склеивает код,
    общие разделы (о чём, термины, выводы) — последним запросом."""
    with llm.using():  # выгрузка не погасит модель между запуском и запросом
        return _summarize(md_text, lang, should_stop, progress)


def _summarize(md_text, lang, should_stop, progress=None):
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    llm.ensure()
    limit = SUMMARY_CHUNK_CHARS
    ctx = llm.n_ctx()
    if ctx:  # ~2.5 символа на токен (кириллица), запас на инструкцию и ответ
        limit = max(4000, min(limit, int((ctx - LLM_MAX_TOKENS - 1500) * 2.5)))
    chunks = _chunk_text(md_text, limit)
    sys_msg = {"role": "system", "content": _summary_system(lang)}
    calls = 1 if len(chunks) <= 1 else len(chunks) + 1  # части + склейка, доля прогресса поровну

    best = 0.0

    def report(v):  # повтор оборванной части не отматывает прогресс назад
        nonlocal best
        best = max(best, v)
        progress(best)

    def step(k):
        return (lambda f: report((k + f) / calls)) if progress else None
    if len(chunks) <= 1:
        try:
            return llm.chat([sys_msg, {"role": "user", "content": P["task"] + "\n\n" + md_text}], should_stop,
                            progress=step(0))
        except LLMTruncated as e:  # ответ не поместился: тем же путём, что длинная запись
            chunks = _halves(md_text)
            if not chunks:
                return _whole_lines(e.text)
            log.info("summary: answer truncated, splitting the transcript")
            calls = len(chunks) + 1

    def part(i, text, depth=0):
        try:
            return [_sections(llm.chat([sys_msg, {"role": "user", "content": P["task"] + "\n"
                                        + P["part"].format(i=i + 1, n=len(chunks)) + "\n\n" + text}],
                                       should_stop, progress=step(i)))]
        except LLMTruncated as e:
            halves = _halves(text) if depth < SUMMARY_MAX_SPLITS else []
            if not halves:
                log.warning("summary: part %d/%d is truncated", i + 1, len(chunks))
                return [_sections(_whole_lines(e.text))]
            log.info("summary: part %d/%d truncated, splitting it", i + 1, len(chunks))
            return [x for h in halves for x in part(i, h, depth + 1)]

    body = "\n\n".join(x for i, c in enumerate(chunks) for x in part(i, c) if x)
    if not body:
        return ""  # job_summary сообщит об ошибке
    src = body
    if len(src) > limit:  # очень длинная запись: для общих разделов хватит заголовков и строк «> »
        src = "\n".join(x for x in body.split("\n") if x.startswith(("## ", ">")))[:limit]
    try:
        common = llm.chat([sys_msg, {"role": "user", "content": P["merge"] + "\n\n" + src}], should_stop,
                          progress=step(len(chunks)))
    except LLMTruncated as e:
        log.warning("summary: overview is truncated")
        common = _whole_lines(e.text)
    heads = re.split(r"(?m)^(?=##\s)", _sections(common))  # ["", «О чём», «Термины», «Выводы»]
    heads = [h.strip() for h in heads if h.strip()]
    return "\n\n".join(heads[:1] + [body] + heads[1:])


SUMMARY_MAX_SPLITS = 3  # сколько раз делить пополам часть, ответ на которую оборван


def _halves(text):
    """Текст двумя половинами по границе абзаца, ближайшей к середине; короткий или из одного абзаца — []."""
    paras = text.strip().split("\n\n")
    if len(text) < 4000 or len(paras) < 2:
        return []
    pos, cuts = 0, []
    for k, x in enumerate(paras[:-1], 1):
        pos += len(x) + 2
        cuts.append((abs(pos - len(text) / 2), k))
    k = min(cuts)[1]
    return ["\n\n".join(paras[:k]), "\n\n".join(paras[k:])]


def _whole_lines(text):
    """Оборванный ответ без последней, недописанной строки."""
    return text.rpartition("\n")[0].rstrip() or text


def _sections(text):
    """Ответ с первого раздела ## (без общего заголовка # перед ним) и без линий --- по краям."""
    m = re.search(r"(?m)^##\s", text)
    return re.sub(r"(?:\s*^-{3,}\s*)+\Z", "", text[m.start():] if m else text, flags=re.M).strip()


def _keep(h, extra):
    """Буквы, цифры и знаки extra; остальное — пробел. Огласовки (иврит и др.) — часть буквы."""
    return "".join(c if c.isalnum() or c in extra or unicodedata.category(c)[0] == "M" else " " for c in h)


def _clean_heading(h):
    """Заголовок, на который одинаково надёжно ссылаются GitHub/VS Code (slug) и Obsidian (текст)."""
    return " ".join(_keep(h.replace("\ufe0f", ""), ".,'’()+?!-").split())


def _slug(h):
    return "".join(c for c in h.lower().strip() if c.isalnum() or c in " -_"
                   or unicodedata.category(c)[0] == "M").replace(" ", "-")


def add_index(title, text, lang):
    """md саммари: заголовок, индекс разделов ## (ссылка, строки, о чём — из строки «> » под
    заголовком), текст. Номера строк и ссылки считает код. Меньше двух разделов — без индекса."""
    name, col_s, col_l, col_a, col_o, note = SUMMARY_PROMPTS[_summary_lang(lang)]["index"]
    title = " ".join(title.split())
    text = "\n".join(text.splitlines()).strip()  # \r\n, U+2028 и т. п. — в обычный перевод строки
    lines, secs = text.split("\n"), []
    seen, fence = {_slug(title), _slug(name)}, ""
    for i, line in enumerate(lines):
        f = re.match(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)", line)
        if f and not fence:
            fence = f.group(1)
        elif f and f.group(1).startswith(fence) and not f.group(2).strip():
            fence = ""  # закрывает такой же знак не короче открывающего
        m = None if fence else re.match(r"##\s+(.+?)\s*#*$", line)
        if not m:
            continue
        h = base = _clean_heading(m.group(1))
        if not _slug(h):  # одни знаки или эмодзи
            h = base = f"{col_s} {len(secs) + 1}"
        k = 2
        while _slug(h) in seen:
            h, k = f"{base} ({k})", k + 1
        seen.add(_slug(h))
        lines[i] = f"## {h}"
        nxt = next((x.strip() for x in lines[i + 1:i + 4] if x.strip()), "")
        secs.append((i, h, nxt.lstrip("> ") if nxt.startswith(">") else ""))
    if len(secs) < 2:
        return f"# {title}\n\n{text}\n"
    head = [f"# {title}", "", f"**{name}.** {note}", "",
            f"| {col_s} | {col_l} | {col_a} | {col_o} |", "|---|---|---|---|"]
    off = len(head) + len(secs) + 1  # строк перед текстом: шапка, строки таблицы, пустая
    ends = [s[0] for s in secs[1:]] + [len(lines)]
    for (i, h, about), end in zip(secs, ends):
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        about = about.replace("|", "\\|")
        head.append(f"| [{h}](#{_slug(h)}) | {off + i + 1}–{off + end} | {about} | [[#{h}]] |")
    return "\n".join(head + [""] + lines) + "\n"


def write_summary(text, out_dir, stem, formats, lang, source):
    """summary_<имя>.<формат>: md и txt — текст, json — {source, language, summary}; для srt/vtt
    саммари нет. Ни одного подходящего формата — md. Возвращает пути."""
    P = SUMMARY_PROMPTS[_summary_lang(lang)]
    paths = []
    for f in [f for f in formats if f in ("md", "txt", "json")] or ["md"]:
        p = Path(out_dir) / f"summary_{stem}{OUTPUT_FORMATS[f]}"
        if f == "json":
            body = json.dumps({"source": source, "language": lang, "summary": text}, ensure_ascii=False, indent=2)
        elif f == "md":
            try:
                body = add_index(f"{P['title']}: {source}", text, lang)
            except Exception:  # без индекса, но саммари не терять
                log.exception("summary index failed for %s", source)
                body = f"# {P['title']}: {source}\n\n{text}\n"
        else:
            body = text + "\n"
        p.write_text(body, encoding="utf-8")
        paths.append(str(p))
    return paths


def summary_lang_for(job, detected=None):
    """Язык саммари = язык, который распознал Whisper (основной язык записи), любой. Если он неизвестен
    (досчёт после сбоя) — язык готовой задачи или заданный при запуске; иначе en."""
    for l in (detected, job.get("language")):
        l = (l or "").strip().lower()
        if l not in ("auto", "multi") and re.fullmatch(r"[a-z]{2,3}(-[a-z]+)?", l):
            return l
    return "en"


def _md_lang(md_text):
    """language: из frontmatter готового .md — для досчёта саммари, когда Whisper уже не запускали."""
    m = re.search(r"^language:\s*([A-Za-z-]+)\s*$", md_text[:2000], re.M)
    return m.group(1) if m else None


def job_summary(job, md_text, out_dir, stem, where, base=50, span=50, detected=None):
    """Саммари для задачи с summary=true. Ошибка модели не губит расшифровку: текст — в
    job["summary_error"], возвращается []. Остановка (JobStopped) пробрасывается."""
    lang = summary_lang_for(job, detected or _md_lang(md_text))
    job["summary_lang"] = lang  # фактический язык саммари (виден в GET /v1/jobs)
    job["stage"] = f"делаю саммари: {where}"
    # прогресс задачи: распознавание — первая половина, саммари — вторая (base..base+span)
    job["progress"] = int(base)
    try:
        text = summarize_md(md_text, lang, should_stop=_stop_check(job),
                            progress=lambda f: job.__setitem__("progress", int(base + span * f)))
        if not text:
            raise RuntimeError("модель вернула пустой ответ")
        return write_summary(text, out_dir, stem, job["formats"], lang, where)
    except JobStopped:
        raise
    except Exception as e:
        if job.get("stop_requested"):
            raise JobStopped() from e
        log.exception("job %s: summary failed for %s", job["id"], where)
        job["summary_error"] = str(e)
        return []


def unload_llm_async():
    """Выгрузка текстовой модели в фоне (stop-llama.ps1 — несколько секунд)."""
    def run():
        try:
            llm.unload_if_idle()
        except Exception:
            log.exception("LLM unload failed")
    threading.Thread(target=run, daemon=True).start()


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
    return {k: v for k, v in job.items() if k not in ("resume", "planned_outputs", "stop_requested",
                                                     "transcript_done", "replaces", "pending_delete", "written_files")}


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
    resume, purge = [], []
    with JOBS_LOCK:
        for j in saved:
            if not isinstance(j, dict) or not isinstance(j.get("id"), str) or j["id"] in JOBS:
                continue
            if j.get("status") not in PERSIST_STATUSES:
                continue
            if j.get("pending_delete") is not None:  # ✕ на идущей задаче, служба перезапустилась до снятия
                if isinstance(j["pending_delete"], dict) and j["pending_delete"].get("files"):
                    purge.append(j)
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
                    if not j.get("retry_at"):  # отложенная из-за YouTube сохраняет время повтора
                        j["stage"] = "ждёт продолжения после перезапуска" if j.get("resumed") else ""
                    j["status"] = "queued"
                    resume.append(j)
            JOBS[j["id"]] = j
    # первыми — те, что шли (они раньше всех в очереди), дальше по времени постановки
    resume.sort(key=lambda j: (j.get("started") is None, j.get("created") or ""))
    for j in resume:
        JOB_QUEUE.put(j["id"])
    save_jobs()
    for j in purge:
        delete_job_files(j)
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
    td = job.get("transcript_done")  # расшифровка записана, саммари прервано (стоп, перезапуск)
    reuse_stem = None
    if td and all(Path(x).is_file() for x in td.get("outputs", [])):
        md = next((x for x in td["outputs"] if x.endswith(".md")), None)
        if md:  # саммари по готовому .md, без повторного распознавания и без дубля расшифровки
            job["summary_outputs"] = job_summary(job, Path(md).read_text(encoding="utf-8"),
                                                 Path(md).parent, td["stem"], src.name,
                                                 detected=td.get("summary_lang") or (td.get("info") or {}).get("language"))
            job.update(status="done", progress=100, outputs=td["outputs"] + job["summary_outputs"],
                       stage="", **td.get("info", {}))
            return
        reuse_stem = td["stem"]  # .md не заказан — распознать заново в те же файлы
    elif prev_started:
        planned = job.get("planned_outputs")
        done = (_paths_after(planned, prev_started) if planned
                else _outputs_after(Path(job["output_dir"]), src.stem, job["formats"], prev_started))
        if done:  # сбой случился между записью файлов и отметкой «готово»
            md = next((x for x in done if x.endswith(".md")), None)
            if job.get("summary") and not job.get("summary_outputs") and md:  # саммари не успело
                job["summary_outputs"] = job_summary(job, Path(md).read_text(encoding="utf-8"), Path(md).parent,
                                                     Path(md).stem, src.name)
            job.update(status="done", progress=100, outputs=done + (job.get("summary_outputs") or []), stage="")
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
        progress=lambda p: job.__setitem__("progress", p // 2 if job.get("summary") else p),
        label=f"job {job['id']} {src.name}",
        hotwords=job["hotwords"], batched=job.get("batched", False), should_stop=_stop_check(job),
    )
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = reuse_stem or src.stem
    if not reuse_stem and not job["overwrite"] and outputs_exist(out_dir, stem, job["formats"]):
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
    res = dict(language=next(iter(shares), info.language),
               languages={l: round(v, 3) for l, v in shares.items()}, duration=round(info.duration, 1))
    if job.get("summary"):
        # расшифровка готова: если саммари прервут, «Запустить снова» / перезапуск сделают только саммари
        job["transcript_done"] = {"outputs": list(outputs), "stem": stem, "info": res,
                                  "summary_lang": main_language(segs, info)}
        save_jobs()
        job["summary_outputs"] = job_summary(job, render("md", segs, info, meta), out_dir, stem, src.name,
                                             detected=main_language(segs, info))
        outputs += job["summary_outputs"]
    job.update(status="done", progress=100, outputs=outputs, **res)


def prune_empty_dirs(d):
    """Удалить папку результатов, только если в ней (и в подпапках) не осталось файлов — rmtree не
    используется: в папке могут лежать чужие файлы (загрузки, результаты других задач).
    Хранилище и папки дня (INBOX/<дата>) не удаляются никогда."""
    inbox = Path(INBOX_DIR).resolve()
    try:
        root = Path(d).resolve()
        if root == inbox or root.parent == inbox or inbox not in root.parents or not root.is_dir():
            return False
        for sub in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            try:
                sub.rmdir()  # только пустая
            except OSError:
                pass
        root.rmdir()
        return True
    except OSError:
        return False


def drop_replaced(job):
    """Перезапуск готовой задачи закончился успешно: удалить прежний результат (кроме файлов,
    которые новый прогон записал под теми же именами)."""
    old = job.pop("replaces", None)
    if not old:
        return
    keep = {str(Path(x).resolve()).lower() for x in (job.get("outputs") or []) + (job.get("written_files") or [])}
    for x in (old.get("files") or []) + (old.get("written") or []):
        try:
            if str(Path(x).resolve()).lower() not in keep and Path(x).is_file():
                Path(x).unlink()
        except OSError:
            log.warning("job %s: cannot remove old result %s", job["id"], x)
    d = old.get("dir")
    if d and str(Path(d).resolve()).lower() != str(Path(job.get("output_dir") or "").resolve()).lower():
        prune_empty_dirs(d)
    log.info("job %s: previous result replaced", job["id"])


def job_worker(q=None):
    """q — своя очередь (тесты); по умолчанию общая JOB_QUEUE."""
    while True:
        job_id = (q if q is not None else JOB_QUEUE).get()
        with JOBS_LOCK:  # под замком: DELETE /v1/jobs не должен снять задачу, которую воркер уже взял
            job = JOBS.get(job_id)
            # снята из очереди, остановлена в очереди или устаревшая запись (задачу уже перезапускали)
            if job is None or job["status"] != "queued":
                continue
            if (job.get("retry_at") or 0) > time.time():  # ждёт снятия блокировки YouTube: поставит retry_loop
                continue
            job.pop("retry_at", None)
            job["status"] = "running"
            job.pop("stop_requested", None)
        save_jobs()
        stopped = False
        try:
            (run_url_job if job.get("kind") == "url" else run_local_job)(job)
            drop_replaced(job)
        except JobStopped:
            stopped = True
            with JOBS_LOCK:
                job.update(status="stopped", stage="")
            log.info("Job %s stopped by user at %s%%", job_id, job.get("progress"))
        except YtBlocked as e:
            with JOBS_LOCK:
                n = job.get("block_retries") or 0
                if job.get("stop_requested"):
                    stopped = True
                    job.update(status="stopped", stage="")
                elif n >= len(YT_BLOCK_DELAYS):
                    job.update(status="error", error=err_text(e), stage="")
                else:  # обратно в очередь с отсрочкой: остальные задачи идут дальше
                    at = time.time() + YT_BLOCK_DELAYS[n]
                    job.update(status="queued", retry_at=at, block_retries=n + 1,
                               need_cookies=e.need_cookies,
                               stage=f"{e} — повтор в {datetime.fromtimestamp(at):%H:%M}")
            log.warning("Job %s: %s (%s)", job_id, e, job.get("stage") or job["status"])
        except Exception as e:
            log.exception("Job %s failed", job_id)
            with JOBS_LOCK:
                job.update(status="error", error=err_text(e))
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
                    job.pop("transcript_done", None)
                pdel = job.pop("pending_delete", None)
                if pdel is not None:  # ✕ на идущей задаче: остановлена — убрать (и файлы, если просили)
                    _remove_job(job_id, job)
                else:
                    job.pop("planned_outputs", None)
            if pdel is not None and pdel.get("files"):
                delete_job_files(job)
            save_jobs()
            if unload:  # остановка = сразу освободить видеопамять: и Whisper, и текстовую модель
                manager.unload()
                unload_llm_async()
            elif job.get("summary") and not _more_summary_jobs():
                unload_llm_async()  # файл или пачка с саммари готовы — текстовая модель больше не нужна
            ev = JOB_EVENTS.pop(job_id, None)
            if ev:
                ev.set()


threading.Thread(target=job_worker, daemon=True).start()


def release_blocked(pred):
    """Вернуть в очередь отложенные из-за блокировки YouTube задачи, для которых pred(job)."""
    with JOBS_LOCK:
        ids = [j["id"] for j in JOBS.values()
               if j["status"] == "queued" and j.get("retry_at") and pred(j)]
        for i in ids:
            JOBS[i].pop("retry_at")
            JOBS[i]["stage"] = ""
    for i in ids:
        JOB_QUEUE.put(i)
    if ids:
        save_jobs()
    return ids


def retry_loop():
    while True:
        time.sleep(5)
        try:
            release_blocked(lambda j: j["retry_at"] <= time.time())
        except Exception:
            log.exception("retry_loop")


threading.Thread(target=retry_loop, daemon=True).start()


def _more_summary_jobs():
    with JOBS_LOCK:
        return any(j.get("summary") and j["status"] == "queued" and not j.get("retry_at") for j in JOBS.values())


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
                vad_filter=True, overwrite=False, source="local", batched=False, summary=False,
                summary_lang="en"):
    job = {
        "id": uuid.uuid4().hex[:8], "path": str(f), "status": "queued", "progress": 0,
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": prompt_src, "hotwords": hotwords, "hotwords_source": hot_src,
        "vad_filter": vad_filter, "formats": formats, "output_dir": str(out_dir),
        "overwrite": overwrite, "outputs": [], "duration": None, "error": None,
        "created": now_iso(), "started": None, "finished": None, "source": source,
        "batched": bool(batched), "resumed": 0,
        "summary": bool(summary), "summary_lang": _summary_lang(summary_lang), "summary_outputs": [],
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
    summary: bool = False              # + тезисное саммари локальной моделью (summary_<имя>.<формат>)
    summary_lang: str = "en"           # устарело: язык саммари = язык записи по Whisper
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
                              hotwords, hot_src, req.vad_filter, req.overwrite, batched=req.batched,
                              summary=req.summary, summary_lang=req.summary_lang)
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


def _job_result_paths(job):
    """Файлы и папки результатов задачи (всех прогонов, включая недоделанные и заменяемые).
    Исходник (job["path"]) сюда не входит никогда; папки — только внутри INBOX_DIR."""
    files = set(job.get("outputs") or []) | set(job.get("summary_outputs") or [])
    files |= set(job.get("planned_outputs") or [])
    files |= set((job.get("transcript_done") or {}).get("outputs") or [])
    rs = job.get("resume") or {}
    files |= set(rs.get("written") or [])
    for v in (rs.get("files") or {}).values():
        files |= set(v or [])
    files |= set(job.get("written_files") or [])
    rep = job.get("replaces") or {}
    files |= set(rep.get("files") or []) | set(rep.get("written") or [])
    dirs = set()
    if job.get("kind") == "url" and (job.get("items_total") or 0) > 1 and job.get("output_dir"):
        dirs.add(job["output_dir"])
    if rep.get("dir"):
        dirs.add(rep["dir"])
    src = str(Path(job.get("path") or "").resolve()).lower() if job.get("kind") != "url" else None
    inbox = str(Path(INBOX_DIR).resolve()).lower()
    files = {f for f in files if f and str(Path(f).resolve()).lower() != src}
    dirs = {d for d in dirs if str(Path(d).resolve()).lower().startswith(inbox + os.sep)}
    return files, dirs


def delete_job_files(job):
    files, dirs = _job_result_paths(job)
    with JOBS_LOCK:  # файл, на который ссылается другая задача (тот же файл поставлен снова), не трогаем
        shared = set()
        for o in JOBS.values():
            if o is not job and o.get("id") != job.get("id"):
                of, od = _job_result_paths(o)
                shared |= {str(Path(x).resolve()).lower() for x in of | od}
    files = {f for f in files if str(Path(f).resolve()).lower() not in shared}
    dirs = {d for d in dirs if str(Path(d).resolve()).lower() not in shared}
    n = 0
    for f in files:
        try:
            if Path(f).is_file():
                Path(f).unlink()
                n += 1
        except OSError:
            log.warning("job %s: cannot delete %s", job["id"], f)
    for d in dirs:
        if prune_empty_dirs(d):
            n += 1
    log.info("job %s: deleted %d result file(s)/folder(s)", job["id"], n)
    return n


def _remove_job(job_id, job):
    """Убрать задачу из списка (под JOBS_LOCK вызывающего) — файлы удаляются после, вне замка."""
    job["status"] = "removed"  # ответ wait=true покажет, что задачу сняли
    JOBS.pop(job_id, None)


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, files: bool = False, authorization: str = Header(None)):
    """Убирает задачу из списка. В очереди — снимается (воркер её пропустит). Идущая — останавливается
    и убирается после остановки (ответ "pending": true). files=true — удалить и файлы результатов
    (исходник не трогается); без него файлы остаются на диске."""
    check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        was = job["status"]
        if was == "running":
            job["stop_requested"] = True
            prev = job.get("pending_delete") or {}
            job["pending_delete"] = {"files": bool(files) or bool(prev.get("files"))}  # двойной клик не отменяет
            pending = True
        else:
            _remove_job(job_id, job)
            pending = False
    if pending:
        save_jobs()
        log.info("Job %s: stop + remove requested (files=%s)", job_id, files)
        return {"ok": True, "removed": job_id, "was": was, "pending": True}
    deleted = delete_job_files(job) if files else 0  # сначала файлы, потом запись о задаче
    save_jobs()
    ev = JOB_EVENTS.pop(job_id, None)
    if ev:
        ev.set()
    log.info("Job %s removed from the list (%s)", job_id, was)
    return {"ok": True, "removed": job_id, "was": was, "deleted": deleted}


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
    if not running:
        unload_llm_async()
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
        waiting = job["status"] == "queued" and job.get("retry_at")  # ждёт YouTube: «запустить сейчас»
        if job["status"] not in ("stopped", "error", "done") and not waiting:
            raise HTTPException(409, f"Запустить снова можно только завершённую, остановленную задачу "
                                     f"или с ошибкой (статус {job['status']})")
        if job["status"] == "done":  # готовую — заново целиком; прежний результат удалится после успеха
            if not job.get("replaces"):  # прежний прогон не завершился — заменять всё ещё самый первый
                job["replaces"] = {"files": list(job.get("outputs") or []),
                                   "written": list(job.get("written_files") or []),
                                   "dir": job.get("output_dir") if job.get("kind") == "url"
                                   and (job.get("items_total") or 0) > 1 else None}
            for k in ("transcript_done", "resume", "summary_outputs", "planned_outputs", "resumed"):
                job.pop(k, None)
            job.update(outputs=[], errors=[], items_done=0, progress=0)
            job["started"] = None  # новый прогон: прежний started не считается его началом (иначе сбой
            # посреди прогона после перезапуска примет старый файл за готовый результат)
            if job.get("kind") == "url":  # новая папка/имена: прежние результаты не перезаписываются
                job.pop("output_dir", None)
        job.pop("summary_error", None)
        job.update(status="queued", error=None, stage="", finished=None, interrupts=0,
                   reruns=(job.get("reruns") or 0) + 1)
        if job.get("kind") != "url":
            job["progress"] = 0
        for k in ("stop_requested", "retry_at", "block_retries", "need_cookies"):
            job.pop(k, None)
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
    summary: bool = Form(False),
    summary_lang: str = Form("en"),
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
                             batched=batched, summary=summary, summary_lang=summary_lang)
        jobs.append(job)
    prune_jobs()
    return {"jobs": [public(j) for j in jobs]}


@app.get("/v1/jobs/{job_id}/result")
def job_result(job_id: str, fmt: str = "md", authorization: str = Header(None), key: str = None,
               summary: bool = False):
    """Скачать результат задачи. key= — для ссылок из браузера, когда задан API_KEY.
    summary=1 — саммари (summary_<имя>.<fmt>)."""
    check_auth(authorization or (f"Bearer {key}" if key else None))
    job = JOBS.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Result not ready")
    ext = ".zip" if fmt == "zip" else OUTPUT_FORMATS.get(fmt)
    sm = job.get("summary_outputs") or []
    files = sm if summary else [o for o in job["outputs"] if o not in sm]
    path = next((o for o in files if ext and o.endswith(ext)), None)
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


BOT_CHECK_RE = re.compile(r"confirm you.{1,5}re not a bot", re.I | re.S)
YOUTUBE_RE = re.compile(r"https?://(?:[\w-]+\.)*(?:youtube\.com|youtu\.be|youtube-nocookie\.com)(?:[:/?#]|$)", re.I)
_yt_blocked_until = 0.0  # недавно была блокировка: не дразнить YouTube запросами без cookies


def is_bot_check(e):
    return bool(BOT_CHECK_RE.search(err_text(e)))


def has_cookies():
    return bool(COOKIES_FILE) and os.path.isfile(COOKIES_FILE)


def clean_cookie_copies():
    if COOKIES_FILE:
        src = Path(COOKIES_FILE).resolve()
        for ext in ("use", "tmp"):
            for p in src.parent.glob(f"{src.name}.*.{ext}"):
                with contextlib.suppress(OSError):
                    p.unlink()


def yt_call(url, fn):
    """fn(cookiefile | None): сначала без cookies, при блокировке YouTube — с ними (аккаунт под
    автоматические запросы попадает, только когда иначе никак). Не вышло — YtBlocked."""
    global _yt_blocked_until
    if not YOUTUBE_RE.match(url):
        return fn(None)
    if not (has_cookies() and time.time() < _yt_blocked_until):
        try:
            return fn(None)
        except Exception as e:
            if not is_bot_check(e):
                raise
            if not has_cookies():
                raise YtBlocked(True) from None
            _yt_blocked_until = time.time() + 1800
            log.info("YouTube bot check, retrying with cookies")
    # yt-dlp дописывает файл cookies при выходе — даём копию, чтобы не спорить с расширением
    # (рядом с оригиналом, не в общем %TEMP%; остатки после сбоя убирает clean_cookie_copies)
    src = Path(COOKIES_FILE)
    fd, tmp = tempfile.mkstemp(prefix=src.name + ".", suffix=".use", dir=src.resolve().parent)
    os.close(fd)
    try:
        shutil.copyfile(COOKIES_FILE, tmp)
        return fn(tmp)
    except Exception as e:
        if is_bot_check(e):
            raise YtBlocked(False) from None
        raise
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def decode_ytdlp_pipe(url, fmt, cookies=None):
    # yt-dlp кладёт фрагменты (--FragN) в текущую папку; убитый не успевает их убрать
    cwd = tempfile.mkdtemp(prefix="whisper-dl-")
    try:
        return _decode_ytdlp_pipe(url, fmt, cookies, cwd)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


def _decode_ytdlp_pipe(url, fmt, cookies, cwd):
    """yt-dlp -o - | ffmpeg -i pipe:0. yt-dlp сам качает кусками/фрагментами (YouTube, HLS, DASH)."""
    ydl = subprocess.Popen(
        [sys.executable, "-m", "yt_dlp", "-f", fmt, "-o", "-", "--no-playlist", "--no-part",
         "--quiet", "--no-warnings", "--no-progress", *(["--cookies", cookies] if cookies else []), url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
    ff = subprocess.Popen(_ffmpeg_cmd("pipe:0"), stdin=ydl.stdout,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ydl.stdout.close()  # чтобы yt-dlp получил EPIPE, если ffmpeg завершится раньше
    ydl_err = []
    t = threading.Thread(target=lambda: ydl_err.append(ydl.stderr.read()), daemon=True)
    t.start()
    with _killable(ydl, ff):
        out, ff_err = ff.communicate()
        ydl.wait()
    t.join(5)
    if ydl.returncode != 0 or ff.returncode != 0:
        msg = (b"".join(ydl_err) or ff_err).decode("utf-8", "replace").strip()
        bot = BOT_CHECK_RE.search(err_text(msg))
        if bot:  # целиком: обрезка до 500 знаков могла бы срезать признак блокировки
            raise RuntimeError(f"yt-dlp: {bot.group(0)}")
        raise RuntimeError(f"yt-dlp/ffmpeg: {msg[-500:]}")
    return _pcm(out, url)


def decode_ytdlp_direct(url, fmt, cookies=None):
    """Запасной путь: прямой URL выбранного формата -> ffmpeg (умеет seek, если moov в конце mp4)."""
    from yt_dlp import YoutubeDL
    with YoutubeDL({"quiet": True, "no_warnings": True, "format": fmt, "noplaylist": True,
                    "socket_timeout": 30, **({"cookiefile": cookies} if cookies else {})}) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("requested_formats") or [info]
    f = next((x for x in fmts if x.get("acodec") not in (None, "none")), fmts[0])
    if not f.get("url"):
        raise RuntimeError("yt-dlp не вернул URL потока")
    return decode_url(f["url"], f.get("http_headers"))


def decode_ytdlp(url, fmt=None):
    return yt_call(url, lambda cookies: _decode_ytdlp(url, fmt or YTDLP_FORMAT, cookies))


def _decode_ytdlp(url, fmt, cookies):
    try:
        return decode_ytdlp_pipe(url, fmt, cookies)
    except JobStopped:
        raise
    except Exception as e:
        if is_bot_check(e):
            raise
        log.info("pipe failed (%s), trying direct stream URL", str(e)[:200])
        try:
            return decode_ytdlp_direct(url, fmt, cookies)
        except JobStopped:
            raise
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
        except JobStopped:
            raise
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
    return yt_call(url, lambda cookies: _ytdlp_list(url, cookies))


def _ytdlp_list(url, cookies):
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True,
            "socket_timeout": 30}
    if cookies:
        opts["cookiefile"] = cookies
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("_type") != "playlist":
            title = info.get("title") or info.get("id") or "video"
            return None, [{"rel": _part(title), "title": title, "kind": "ytdlp",
                           "live_status": info.get("live_status"), "url": info.get("webpage_url") or url}]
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
                    items.append({"rel": prefix + _part(title), "title": title, "kind": "ytdlp", "url": eurl,
                                  "live_status": e.get("live_status")})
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
            if attempt >= URL_RETRIES or isinstance(e, YtBlocked) or not is_network_error(e):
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
    if job.get("output_dir") and (job.get("resumed") or job.get("reruns") or job.get("block_retries") or st):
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
    pending = st.get("sum_pending")

    def save_resume(sum_pending=None):
        # новый объект целиком (а не правка на месте) — save_jobs сериализует его без гонок
        job["resume"] = {"done": sorted(done_keys), "written": [str(x) for x in written],
                         "used": [list(u) for u in used], "files": dict(files_map),
                         "stems": dict(stems_map), "dur": total_dur,
                         "shares": dict(shares_acc), "sum_pending": sum_pending}
        save_jobs()

    def summarize_item(key, md_text, out_dir, stem, rel, i=0, detected=None):
        # доля файла i из n: вторая половина — саммари
        sm = job_summary(job, md_text, out_dir, stem, rel, base=(i * 100 + 50) / n, span=50 / n,
                         detected=detected)
        if multi and job.get("summary_error"):  # ошибка саммари одного файла — в _errors.txt zip
            errors.append(f"{rel}: summary: {job.pop('summary_error')}")
            job["errors"] = list(errors)
        written.extend(Path(x) for x in sm)
        files_map[key] = list(files_map.get(key, [])) + list(sm)
        if not multi:
            job["summary_outputs"] = list(sm)
        save_resume(None)

    for i, it in enumerate(items):
        key = _item_key(it)
        if key in done_keys:
            if key == pending and job.get("summary"):  # саммари прервали: досчитать по готовому .md
                pending = None
                md = next((x for x in files_map.get(key, []) if x.endswith(".md")
                           and not Path(x).name.startswith("summary_")), None)
                if md:
                    job["stage"] = f"делаю саммари: {it['rel']}"
                    summarize_item(key, Path(md).read_text(encoding="utf-8"), Path(md).parent,
                                   stems_map.get(key, ["", Path(md).stem])[1], it["rel"], i)
                else:
                    save_resume(None)
            continue
        if should_stop():
            raise JobStopped()
        rel_dir, stem = _split_rel(it["rel"])
        where = f"{i + 1}/{n} {it['rel']}" if multi else it["rel"]
        # post_live: стрим окончен, но YouTube ещё не собрал запись — отдаёт сотнями мелких кусков
        slow = " недавнего стрима (медленно)" if it.get("live_status") == "post_live" else ""
        dl_stage = f"скачиваю звук{slow}: {where}"
        job.update(stage=dl_stage, progress=int(i * 100 / n))

        def download(it=it, dl_stage=dl_stage):
            with JOBS_LOCK:  # повтор после обрыва: вместо «нет связи? повтор…»
                if job.get("stop_requested"):
                    raise JobStopped()
                job["stage"] = dl_stage
            _DL.job = job
            try:
                return item_audio(it)
            finally:
                _DL.job = None
        try:
            audio = with_retries(download, job, where)
            job["stage"] = f"распознаю: {where}"
            segs, info = transcribe_audio(
                audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
                progress=lambda p, i=i: job.__setitem__(
                    "progress", int((i * 100 + (p / 2 if job.get("summary") else p)) / n)),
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
            job["block_retries"] = 0
            job["interrupts"] = 0  # продвинулись: счётчик прерываний подряд начинается заново
            done_keys.add(key)
            # расшифровка файла сохранена до саммари: остановка или перезапуск во время саммари
            # не заставят распознавать файл заново (sum_pending — саммари ещё нужно)
            save_resume(key if job.get("summary") else None)
            if job.get("summary"):
                summarize_item(key, render("md", segs, info, meta), out_dir, stem, it["rel"], i,
                               detected=main_language(segs, info))
        except JobStopped:
            raise
        except Exception as e:
            if should_stop():  # ошибка из-за остановки (оборванное скачивание) — не ошибка файла
                raise JobStopped() from e
            if not multi or isinstance(e, YtBlocked):  # блокировка: не перебирать остальные ролики
                raise
            log.exception("URL job %s: item failed: %s", job["id"], it["rel"])
            errors.append(f"{it['rel']}: {err_text(e)}")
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
        job["written_files"] = [str(p) for p in written]  # файлы в папке — для ✕ «с файлами» и ↻
    tot = sum(shares_acc.values()) or 1
    shares = dict(sorted(((l, v / tot) for l, v in shares_acc.items()), key=lambda x: -x[1]))
    job.update(status="done", progress=100, outputs=outputs, stage="", errors=errors,
               language=next(iter(shares), None), languages={l: round(v, 3) for l, v in shares.items()},
               duration=round(total_dur, 1))


class CookieItem(BaseModel):
    domain: str
    name: str
    value: str
    path: str = "/"
    secure: bool = False
    expires: float = 0


class CookiesRequest(BaseModel):
    cookies: List[CookieItem]


@app.post("/v1/cookies")
def put_cookies(req: CookiesRequest, request: Request, origin: str = Header(None)):
    """Cookies YouTube от расширения Chrome (chrome-extension/). Только с этого ПК и только от нашего
    расширения (Origin страница подделать не может). Обратно cookies не отдаются."""
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Only from this PC")
    if origin != f"chrome-extension://{EXTENSION_ID}":
        raise HTTPException(403, "Only from the Whisper extension")
    if not COOKIES_FILE:
        raise HTTPException(409, "COOKIES_FILE is empty")
    lines, names = ["# Netscape HTTP Cookie File"], set()
    for c in req.cookies:
        host = c.domain.lstrip(".").lower()
        if host != "youtube.com" and not host.endswith(".youtube.com"):
            continue
        if not c.name or any(ch < " " or ch == "\x7f" for ch in c.domain + c.name + c.value + c.path):
            continue
        names.add(c.name)
        yn = lambda v: "TRUE" if v else "FALSE"
        lines.append("\t".join([c.domain, yn(c.domain.startswith(".")), c.path, yn(c.secure),
                                str(int(c.expires) if 0 < c.expires < 1e12 else 0), c.name, c.value]))
    if not {"LOGIN_INFO", "SAPISID"} & names:  # вышли из аккаунта: прежние cookies не затирать
        raise HTTPException(422, "Not signed in to YouTube")
    tmp = f"{COOKIES_FILE}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        Path(tmp).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, COOKIES_FILE)
                break
            except PermissionError:  # Windows: файл как раз копирует yt_call
                if attempt == 4:
                    raise HTTPException(503, "cookies file is busy")
                time.sleep(0.2)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    # задачи, которые упёрлись в блокировку без cookies, — сразу в работу
    released = release_blocked(lambda j: j.get("need_cookies"))
    log.info("YouTube cookies updated (%d), %d job(s) released", len(lines) - 1, len(released))
    return {"ok": True, "cookies": len(lines) - 1, "released": released}


def enqueue_url_job(url, model, formats, language, task, prompt, hotwords, vad_filter=True,
                    batched=False, summary=False, summary_lang="en"):
    job = {
        "id": uuid.uuid4().hex[:8], "kind": "url", "path": url, "title": None, "status": "queued",
        "progress": 0, "stage": "", "items_total": None, "items_done": 0, "errors": [],
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": "request" if prompt else None, "hotwords": hotwords,
        "hotwords_source": "request" if hotwords else None, "vad_filter": vad_filter,
        "formats": formats, "output_dir": None, "overwrite": False, "outputs": [], "duration": None,
        "error": None, "created": now_iso(), "started": None, "finished": None, "source": "url",
        "batched": bool(batched), "resumed": 0,
        "summary": bool(summary), "summary_lang": _summary_lang(summary_lang), "summary_outputs": [],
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
    summary: bool = False              # + тезисное саммари локальной моделью (summary_<имя>.<формат>)
    summary_lang: str = "en"           # устарело: язык саммари = язык записи по Whisper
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
                                  req.hotwords or None, req.vad_filter, batched=req.batched,
                                  summary=req.summary, summary_lang=req.summary_lang)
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
 button:disabled{background:#94a3b8} button.sum{background:#15803d;margin-left:8px} button.stopall{background:#b91c1c;margin-left:8px} #uilang{width:auto;padding:2px 4px;font-size:13px} button.stopall:disabled{background:#94a3b8} .muted{color:#777;font-size:13px}
 #pages button{margin:8px 4px 0 0;padding:2px 9px;font-size:14px;background:#e5e7eb;color:#333} #pages button.cur{background:#2563eb;color:#fff}
 table{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed} td{padding:6px 4px;border-top:1px solid #eee;vertical-align:top;overflow-wrap:anywhere}
 td.st{width:34%} td.x{width:28px;white-space:nowrap;text-align:right} button.x{margin:0;padding:0 4px;background:none;color:#999;font-size:16px;line-height:1} button.x:hover{color:#b91c1c} dialog{border:1px solid #ccc;border-radius:8px;padding:16px} dialog button{margin:4px} button.danger{background:#b91c1c;color:#fff}
 .bar{height:6px;background:#e5e7eb;border-radius:3px;overflow:hidden;margin-top:4px} .bar>i{display:block;height:100%;background:#2563eb}
 .err{color:#b91c1c} .ok{color:#15803d} a{margin-right:8px}
</style></head><body>
<h1><span data-i18n="h1">Whisper — распознавание речи</span> <select id=uilang title="Language / Язык"><option value=en>EN</option><option value=ru>RU</option></select> <span id=live class=live title="Очередь пуста"><i class=dot></i><span id=livetxt></span></span></h1>
<div class="card">
 <label data-i18n="files">Файлы (аудио или видео, можно несколько)</label><input id="files" type="file" multiple accept="audio/*,video/*">
 <label data-i18n="links">…или ссылки, по одной в строке: YouTube и другие видеосайты, плейлист, Google Диск, Яндекс Диск (файл или папка)</label>
 <textarea id="urls" rows="3" style="width:100%;box-sizing:border-box;padding:8px;border:1px solid #ccc;border-radius:6px" placeholder="https://disk.yandex.ru/d/...&#10;https://drive.google.com/drive/folders/...&#10;https://www.youtube.com/watch?v=..."></textarea>
 <div class="muted" data-i18n="linksNote">Видео по ссылке не сохраняется на сервере — звук идёт потоком прямо в распознавание. Папка или плейлист → один zip, внутри та же структура папок.</div>
 <div class="row">
  <div><label data-i18n="lang">Язык</label><select id="lang"><option value="" data-i18n="langAuto">авто (ru/en/he)</option><option value="multi" data-i18n="langMulti">смешанные языки</option>
   <option value="ru" data-i18n="langRu">русский</option><option value="en" data-i18n="langEn">английский</option><option value="he" data-i18n="langHe">иврит</option></select></div>
  <div><label data-i18n="formats">Форматы</label><select id="fmt"><option value="md,srt">md + srt</option><option value="md">md</option>
   <option value="txt">txt</option><option value="srt">srt</option><option value="md,txt">md + txt</option>
   <option value="md,srt,txt,json" data-i18n="fmtAll">все</option></select></div>
  <div><label data-i18n="mode">Режим</label><select id="mode" data-i18n-title="modeTip" title="Пофайлово: каждый кусок распознаётся с учётом предыдущего текста — ровнее пунктуация и термины. Пакетно: видеокарта считает много кусков разом — в 3–4 раза быстрее, куски независимы.">
   <option value="" data-i18n="modeSeq">пофайлово — точнее</option><option value="batch" data-i18n="modeBatch">пакетно — в 3–4 раза быстрее</option></select></div>
 </div>
 <label data-i18n="hot">Термины (hotwords), через запятую — необязательно</label><input id="hot" type="text" placeholder="Claude, RAG, MCP">
 <details><summary class="muted" data-i18n="more">Ещё</summary>
  <label data-i18n="prompt">Подсказка-контекст (prompt)</label><input id="prompt" type="text" data-i18n-ph="promptPh" placeholder="Доклад про ИИ-агентов.">
  <label data-i18n="key">API-ключ (если задан на сервере; запоминается в этом браузере)</label><input id="key" type="text">
 </details>
 <button id="go" data-i18n="go">Распознать</button>
 <button id="sum" class="sum" data-i18n="sum" data-i18n-title="sumTip" title="Распознать и сделать тезисное саммари локальной моделью (на языке страницы)">Саммари</button>
 <button id="stopall" class="stopall" disabled data-i18n="stopAll" data-i18n-title="stopAllTip" title="Остановить идущую задачу и все задачи в очереди, выгрузить модель из видеопамяти. Каждую потом можно запустить снова (▶)">■ Остановить все</button>
 <div id="up" class="muted"></div><div id="ul" class="muted"></div>
</div>
<div class="card"><b data-i18n="jobs">Задачи</b> <span class="muted" data-i18n="jobsNote">(обновляется сама; можно закрыть страницу и вернуться)</span>
 <table id="jobs"></table><div id="pages"></div></div>
<dialog id=deldlg><p id=delq></p>
<button onclick="delDo(true)" data-i18n=delFiles class=danger></button>
<button onclick="delDo(false)" data-i18n=delList></button>
<button onclick="delDo(null)" data-i18n=delCancel class=muted></button></dialog>
<script>
const $=id=>document.getElementById(id);
try{$("key").value=localStorage.getItem("whisperKey")||"";$("mode").value=localStorage.getItem("whisperMode")||""}catch(e){}
$("mode").onchange=()=>{try{localStorage.setItem("whisperMode",$("mode").value)}catch(e){}};
function hdr(){const k=$("key").value.trim();return k?{"Authorization":"Bearer "+k}:{}}
$("stopall").onclick=async()=>{
 $("stopall").disabled=true;
 try{const r=await fetch("/v1/jobs/stop-all",{method:"POST",headers:hdr()});
  if(!r.ok)alert(t("err")+" "+r.status+": "+await r.text())}
 catch(e){alert(t("netErr"))}
 poll();
};
function submit(summary){
 const fs=$("files").files, links=$("urls").value.trim();
 $("up").textContent="";$("ul").textContent="";
 if(!fs.length&&!links){$("up").textContent=t("pick");return}
 try{localStorage.setItem("whisperKey",$("key").value.trim())}catch(e){}
 if(links) sendUrls(links,summary);
 if(fs.length) upload(fs,summary);
}
$("go").onclick=()=>submit(false);
$("sum").onclick=()=>submit(true);  // распознать + саммари на языке страницы
async function sendUrls(links,summary){
 const b={url:links,formats:$("fmt").value};
 if($("lang").value) b.language=$("lang").value;
 if($("hot").value.trim()) b.hotwords=$("hot").value.trim();
 if($("prompt").value.trim()) b.prompt=$("prompt").value.trim();
 if($("mode").value=="batch") b.batched=true;
 if(summary){b.summary=true}
 try{
  const r=await fetch("/v1/url/transcribe",{method:"POST",headers:Object.assign({"Content-Type":"application/json"},hdr()),body:JSON.stringify(b)});
  if(r.ok){$("ul").textContent=t("linksOk");$("urls").value=""}
  else $("ul").textContent=t("err")+" "+r.status+": "+await r.text();
 }catch(e){$("ul").textContent=t("netErr")}
 poll();
}
function upload(fs,summary){
 const fd=new FormData(); for(const f of fs) fd.append("files",f);
 if($("lang").value) fd.append("language",$("lang").value);
 fd.append("formats",$("fmt").value);
 if($("hot").value.trim()) fd.append("hotwords",$("hot").value.trim());
 if($("prompt").value.trim()) fd.append("prompt",$("prompt").value.trim());
 if($("mode").value=="batch") fd.append("batched","true");
 if(summary){fd.append("summary","true")}
 const x=new XMLHttpRequest(); x.open("POST","/v1/upload");
 for(const [k,v] of Object.entries(hdr())) x.setRequestHeader(k,v);
 x.upload.onprogress=e=>{if(e.lengthComputable)$("up").textContent=t("uploading")+": "+Math.round(e.loaded/e.total*100)+"%"};
 x.onload=()=>{$("go").disabled=$("sum").disabled=false;$("up").textContent=x.status==200?t("uploaded"):t("err")+" "+x.status+": "+x.responseText;$("files").value="";poll()};
 x.onerror=()=>{$("go").disabled=$("sum").disabled=false;$("up").textContent=t("netErr")};
 $("go").disabled=$("sum").disabled=true; x.send(fd);
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function dec(u){try{return decodeURI(u)}catch(e){return u}}  // %D0%97... -> читаемая кириллица
// ✕: окно подтверждения — удалить вместе с файлами результатов / только из списка / отмена
function delJob(id,running){
 const d=$("deldlg");
 $("delq").textContent=running?t("delQRun"):t("delQ");
 d.dataset.id=id;d.showModal();
}
async function delDo(files){
 const d=$("deldlg"),id=d.dataset.id;d.close();
 if(files===null||!id)return;
 const r=await fetch("/v1/jobs/"+id+(files?"?files=true":""),{method:"DELETE",headers:hdr()});
 if(!r.ok&&r.status!=404)alert(t("err")+" "+r.status+": "+await r.text());
 poll();
}
// ■ остановить (модель выгружается из видеопамяти), ▶ запустить снова (ссылка с папкой — со следующего файла)
async function jobAct(id,act){
 const r=await fetch("/v1/jobs/"+id+"/"+act,{method:"POST",headers:hdr()});
 if(!r.ok&&r.status!=404)alert(t("err")+" "+r.status+": "+await r.text());
 poll();
}
// микро-статус в заголовке: зелёная точка, пока идёт работа; для ссылки с папкой — номер файла N/всего
const TITLE=document.title;
// ---- язык страницы (по умолчанию английский): словарь + перерисовка подписей, без второй версии страницы
const I18N={
 en:{h1:"Whisper — speech to text",files:"Files (audio or video, several allowed)",
  links:"…or links, one per line: YouTube and other video sites, playlists, Google Drive, Yandex Disk (file or folder)",
  linksNote:"Linked video is not stored on the server — audio is streamed straight into recognition. A folder or playlist → one zip with the same folder structure.",
  lang:"Language",langAuto:"auto (ru/en/he)",langMulti:"mixed languages",langRu:"Russian",langEn:"English",langHe:"Hebrew",
  formats:"Formats",fmtAll:"all",mode:"Mode",modeSeq:"sequential — more accurate",modeBatch:"batched — 3–4× faster",
  modeTip:"Sequential: each chunk uses the previous text — steadier punctuation and terms. Batched: the GPU processes many chunks at once — 3–4× faster, chunks are independent.",
  hot:"Terms (hotwords), comma-separated — optional",more:"More",prompt:"Context hint (prompt)",promptPh:"A talk about AI agents.",
  key:"API key (if set on the server; remembered in this browser)",go:"Transcribe",sum:"Summary",
  sumTip:"Transcribe and make a thesis-style summary with the local model (in the page language)",
  stopAll:"■ Stop all",stopAllTip:"Stop the running job and all queued jobs, unload the models from GPU memory. Each job can be run again later (▶)",
  jobs:"Jobs",jobsNote:"(updates itself; you can close the page and come back)",
  err:"Error",netErr:"Network error",pick:"Choose files or paste links",linksOk:"Links accepted, jobs queued",
  uploading:"Uploading",uploaded:"Uploaded, jobs queued",delRunning:"The job is running — stop it first (■)",
  delQ:"Delete this job?",delQRun:"The job is running: it will be stopped in any case, then removed.",
  delFiles:"Delete with result files",delList:"Remove from list only",delCancel:"Cancel",
  idle:"Queue is empty",waiting:"Jobs are waiting in the queue",inQueue:"in queue",recognizing:"transcribing",
  noConn:"no connection",noConnTip:"Server does not respond — will retry in 4 s",badResp:"bad response",badRespTip:"Server replied with non-JSON (proxy?)",
  noAccess:"no access",errLow:"error",srvReplied:"Server replied",needKey:" — API key needed (More → API key)",needKeyQ:" — API key needed?",
  files_n:"files",errsN:", errors: ",errsZip:" (list in zip)",doneFiles:", files done ",of:" of ",
  done:"done",error:"error",stoppedAt:"stopped at ",running:"running ",queued:"queued",min:"min",
  batched:" · batched",resumed:" · resumed after restart",rerun:" · run again",withSum:" · with summary",
  sumErr:"summary failed: ",
  stopTip:"Stop and unload the model from GPU memory (can be run again later)",stopQTip:"Stop (will not run until you press ▶)",
  againFolder:"Run again: continues from the next unfinished file",again:"Run again",
  againDone:"Run again from scratch (previous files stay on disk)",
  unqueue:"Remove from queue",remove:"Delete…",empty:"nothing yet",summaryLink:"summary"},
 ru:{h1:"Whisper — распознавание речи",files:"Файлы (аудио или видео, можно несколько)",
  links:"…или ссылки, по одной в строке: YouTube и другие видеосайты, плейлист, Google Диск, Яндекс Диск (файл или папка)",
  linksNote:"Видео по ссылке не сохраняется на сервере — звук идёт потоком прямо в распознавание. Папка или плейлист → один zip, внутри та же структура папок.",
  lang:"Язык",langAuto:"авто (ru/en/he)",langMulti:"смешанные языки",langRu:"русский",langEn:"английский",langHe:"иврит",
  formats:"Форматы",fmtAll:"все",mode:"Режим",modeSeq:"пофайлово — точнее",modeBatch:"пакетно — в 3–4 раза быстрее",
  modeTip:"Пофайлово: каждый кусок распознаётся с учётом предыдущего текста — ровнее пунктуация и термины. Пакетно: видеокарта считает много кусков разом — в 3–4 раза быстрее, куски независимы.",
  hot:"Термины (hotwords), через запятую — необязательно",more:"Ещё",prompt:"Подсказка-контекст (prompt)",promptPh:"Доклад про ИИ-агентов.",
  key:"API-ключ (если задан на сервере; запоминается в этом браузере)",go:"Распознать",sum:"Саммари",
  sumTip:"Распознать и сделать тезисное саммари локальной моделью (на языке страницы)",
  stopAll:"■ Остановить все",stopAllTip:"Остановить идущую задачу и все задачи в очереди, выгрузить модели из видеопамяти. Каждую потом можно запустить снова (▶)",
  jobs:"Задачи",jobsNote:"(обновляется сама; можно закрыть страницу и вернуться)",
  err:"Ошибка",netErr:"Ошибка сети",pick:"Выберите файлы или вставьте ссылки",linksOk:"Ссылки приняты, задачи в очереди",
  uploading:"Загрузка",uploaded:"Загружено, задачи в очереди",delRunning:"Задача выполняется — сначала остановите её (■)",
  delQ:"Удалить задачу?",delQRun:"Задача выполняется: она будет остановлена в любом случае, затем удалена.",
  delFiles:"Удалить вместе с файлами",delList:"Только убрать из списка",delCancel:"Отмена",
  idle:"Очередь пуста",waiting:"Задачи ждут в очереди",inQueue:"в очереди",recognizing:"распознаю",
  noConn:"нет связи",noConnTip:"Сервер не отвечает — проверю снова через 4 с",badResp:"ошибка ответа",badRespTip:"Сервер ответил не JSON (прокси?)",
  noAccess:"нет доступа",errLow:"ошибка",srvReplied:"Сервер ответил",needKey:" — нужен API-ключ (Ещё → API-ключ)",needKeyQ:" — нужен API-ключ?",
  files_n:"файлов",errsN:", ошибок: ",errsZip:" (список в zip)",doneFiles:", готово файлов ",of:" из ",
  done:"готово",error:"ошибка",stoppedAt:"остановлена на ",running:"идёт ",queued:"в очереди",min:"мин",
  batched:" · пакетно",resumed:" · продолжена после перезапуска",rerun:" · запущена снова",withSum:" · с саммари",
  sumErr:"саммари не сделано: ",
  stopTip:"Остановить и выгрузить модель из видеопамяти (потом можно запустить снова)",stopQTip:"Остановить (не запускать, пока не нажмёте ▶)",
  againFolder:"Запустить снова: продолжит со следующего непройденного файла",again:"Запустить снова",
  againDone:"Перезапустить заново (прежние файлы останутся на диске)",
  unqueue:"Снять из очереди",remove:"Удалить…",empty:"пока пусто",summaryLink:"саммари"}};
// этапы задачи приходят с сервера по-русски — для английской страницы переводим начало строки
const STAGES=[["получаю список файлов по ссылке","getting the file list"],["скачиваю звук:","downloading audio:"],["скачиваю звук недавнего стрима (медленно):","downloading a recent stream (slow):"],
 ["распознаю:","transcribing:"],["делаю саммари:","summarizing:"],["упаковываю zip","packing zip"],["останавливаю…","stopping…"],
 ["ждёт продолжения после перезапуска","waiting to resume after restart"],["нет связи? повтор","no connection? retry"],["через","in"],
 ["YouTube блокирует запросы, cookies не подключены — повтор в","YouTube is blocking requests, no cookies set up — retry at"],
 ["YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново — повтор в","YouTube is blocking requests even with cookies: sign in to YouTube again — retry at"],
 ["YouTube блокирует запросы, cookies не подключены","YouTube is blocking requests, no cookies set up"],
 ["YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново","YouTube is blocking requests even with cookies: sign in to YouTube again"]];
let LANG=(()=>{try{return localStorage.getItem("whisperLang")||"en"}catch(e){return "en"}})();
if(!I18N[LANG])LANG="en";
function t(k){return (I18N[LANG]&&I18N[LANG][k])||I18N.ru[k]||k}
function tStage(s){if(LANG=="ru"||!s)return s;for(const [a,b] of STAGES)if(s.startsWith(a))return b+s.slice(a.length);return s}
function applyLang(){
 document.documentElement&&(document.documentElement.lang=LANG);
 if(!document.querySelectorAll)return;
 for(const el of document.querySelectorAll("[data-i18n]"))el.textContent=t(el.dataset.i18n);
 for(const el of document.querySelectorAll("[data-i18n-title]"))el.title=t(el.dataset.i18nTitle);
 for(const el of document.querySelectorAll("[data-i18n-ph]"))el.placeholder=t(el.dataset.i18nPh);
}
function setLang(l){LANG=I18N[l]?l:"en";try{localStorage.setItem("whisperLang",LANG)}catch(e){};applyLang();poll()}
function live(all){
 const run=all.find(j=>j.status=="running"), queued=all.filter(j=>j.status=="queued").length;
 let txt="", tip=t("idle");
 if(run){
  const tot=run.items_total||0, seen=(run.items_done||0)+(run.errors||[]).length;
  txt=tot>1?Math.min(seen+1,tot)+"/"+tot:(run.progress||0)+"%";
  tip=(tStage(run.stage)||t("recognizing"))+(run.title?" — "+run.title:"");
 }
 if(queued){txt+=(txt?" · ":"")+"+"+queued+" "+t("inQueue");if(!run)tip=t("waiting")}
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
const PER_PAGE=20, MAX_PAGES=10; let PAGE=1;
function goPage(n){PAGE=n;poll()}
function pageJobs(all){  // идущие, ожидающие (в порядке очереди), остальные; лимит страниц — только для остальных
 const by=s=>all.filter(j=>j.status==s), act=by("running").concat(by("queued").sort((a,b)=>a.created<b.created?-1:a.created>b.created?1:0));
 const list=act.concat(all.filter(j=>j.status!="running"&&j.status!="queued")).slice(0,Math.max(PER_PAGE*MAX_PAGES,act.length));
 const n=Math.max(1,Math.ceil(list.length/PER_PAGE)); PAGE=Math.min(Math.max(1,PAGE),n);
 let h=""; for(let i=1;n>1&&i<=n;i++)h+="<button type=button"+(i==PAGE?" class=cur":"")+" onclick='goPage("+i+")'>"+i+"</button>";
 $("pages").innerHTML=h;
 return list.slice((PAGE-1)*PER_PAGE,PAGE*PER_PAGE)}
async function poll(){
 const seq=++pollSeq, ac=new AbortController(), tm=setTimeout(()=>ac.abort(),8000);  // обрыв Wi-Fi/VPN: не ждать минуты TCP-таймаута
 let r,all;
 try{r=await fetch("/v1/jobs",{headers:hdr(),signal:ac.signal})}
 catch(e){if(seq==pollSeq)liveOff(t("noConn"),t("noConnTip"));return}
 finally{clearTimeout(tm)}
 if(r.ok){try{all=await r.json()}catch(e){if(seq==pollSeq)liveOff(t("badResp"),t("badRespTip"));return}}
 if(seq!=pollSeq)return;  // пришёл ответ на устаревший запрос — свежий уже отрисован или в пути
 try{
  if(!r.ok){$("pages").innerHTML="";liveOff(r.status==401?t("noAccess"):t("errLow")+" "+r.status,t("srvReplied")+" "+r.status+(r.status==401?t("needKey"):""));$("jobs").innerHTML="<tr><td class=err>"+r.status+t("needKeyQ")+"</td></tr>";return}
  live(all); const js=pageJobs(all); const k=$("key").value.trim(); const q=k?"&key="+encodeURIComponent(k):"";
  $("jobs").innerHTML=js.map(j=>{
   const name=j.kind=="url"?(j.title?esc(j.title)+(j.items_total>1?" <span class=muted>("+j.items_total+" "+t("files_n")+")</span>":""):"")+"<br><span class=muted>"+esc(dec(j.path))+"</span>"
     :esc(j.path.split(/[\\\\/]/).pop());
   const errs=(j.errors||[]).length?" <span class=err title='"+esc(j.errors.join("\\n"))+"'>"+t("errsN")+j.errors.length+t("errsZip")+"</span>":"";
   const part=j.items_total>1?t("doneFiles")+(j.items_done||0)+t("of")+j.items_total:"";
   const serr=j.summary_error?"<br><span class=err>"+t("sumErr")+esc(j.summary_error)+"</span>":"";
   let st=j.status=="done"?"<span class=ok>"+t("done")+"</span>"+errs+serr:j.status=="error"?"<span class=err>"+t("error")+": "+esc(tStage(j.error))+"</span>":
     j.status=="stopped"?"<span class=muted>"+t("stoppedAt")+(j.progress||0)+"%"+part+"</span>":
     (j.status=="running"?t("running")+j.progress+"%"+(j.stage?"<br><span class=muted>"+esc(tStage(j.stage))+"</span>":""):t("queued")+(j.retry_at?"<br><span class=muted>"+esc(tStage(j.stage))+"</span>":""))+"<div class=bar><i style='width:"+j.progress+"%'></i></div>";
   const sm=j.summary_outputs||[], ext=o=>o.split(".").pop();
   const links=j.status=="done"?j.outputs.filter(o=>!sm.includes(o)).map(o=>"<a href='/v1/jobs/"+j.id+"/result?fmt="+ext(o)+q+"'>"+ext(o)+"</a>").join("")
     +sm.map(o=>"<a href='/v1/jobs/"+j.id+"/result?summary=1&fmt="+ext(o)+q+"'>"+t("summaryLink")+"."+ext(o)+"</a>").join(""):"";
   const info=j.status=="done"?" <span class=muted>"+esc(j.language||"")+", "+Math.round((j.duration||0)/60)+" "+t("min")+"</span>":"";
   const tags=(j.batched?t("batched"):"")+(j.summary?t("withSum"):"")+(j.resumed?t("resumed"):"")+(j.reruns?t("rerun"):"");
   const id=esc(j.id), btn=(tip,ic,on)=>"<button class=x title='"+tip+"' onclick=\\""+on+"\\">"+ic+"</button>";
   const stop=(j.status=="running"||j.status=="queued")?btn(j.status=="running"?t("stopTip"):t("stopQTip"),"■","jobAct('"+id+"','stop')"):"";
   const again=j.status=="done"?btn(t("againDone"),"↻","jobAct('"+id+"','rerun')"):(j.status=="stopped"||j.status=="error"||(j.status=="queued"&&j.retry_at))?btn(j.kind=="url"&&j.items_total>1?t("againFolder"):t("again"),"▶","jobAct('"+id+"','rerun')"):"";
   const x=stop+again+btn(j.status=="queued"?t("unqueue"):t("remove"),"✕","delJob('"+id+"',"+(j.status=="running")+")");
   return "<tr><td>"+name+info+(tags?" <span class=muted>"+tags+"</span>":"")+"<br>"+links+"</td><td class=st>"+st+"</td><td class=x>"+x+"</td></tr>"}).join("")||"<tr><td class=muted>"+t("empty")+"</td></tr>";
 }catch(e){console.error(e)}  // ошибка отрисовки — не «нет связи»
}
if($("uilang")){$("uilang").value=LANG;$("uilang").onchange=()=>setLang($("uilang").value)}
applyLang();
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
        "youtube_cookies": has_cookies(),
        "jobs_queued": sum(j["status"] == "queued" for j in list(JOBS.values())), "storage": INBOX_DIR,
    }


@app.post("/unload")
def unload(model: str = None, authorization: str = Header(None)):
    check_auth(authorization)
    return {"unloaded": manager.unload(name=model)}


if __name__ == "__main__":
    log.info("Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
             DEVICE, COMPUTE_TYPE, DEFAULT_MODEL, IDLE_TIMEOUT, FFMPEG or "PyAV", INBOX_DIR)
    clean_cookie_copies()
    restore_jobs()  # незаконченная очередь после перезапуска / отключения питания
    # log_config=None: uvicorn не перенастраивает логи, всё идёт в наши обработчики (консоль + файл)
    uvicorn.run(app, host=HOST, port=PORT, log_config=None)
