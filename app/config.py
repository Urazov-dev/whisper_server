"""Server settings: environment variables, paths, the "whisper" logger.
Layer: config (app.summary.llm / summarize read their own LLM_* / SUMMARY_* at import). Known mix: _storage_dir()
creates the storage folder at import.
Main: HOST, PORT, DEFAULT_MODEL, STATE_FILE, INBOX_DIR, FFMPEG, MD_*, DEVICE/COMPUTE_TYPE choice; setup_logging()
(console + whisper.log, uvicorn.access filter), called by the entry point.
Depends on: ctranslate2 (GPU count for DEVICE=auto); nothing from app.* or whisper_server.
Easy to break: app is imported AFTER whisper.env is loaded (settings are read at import); read settings only as
config.X, never `from app.config import X`, or test patches (monkeypatch.setattr(config, ...)) do not apply.
"""

import logging
import os
import shutil
from pathlib import Path

import ctranslate2

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------- CONFIG ----------------
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "9000"))
DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
ALLOWED_MODELS = [
    m.strip()
    for m in os.getenv("ALLOWED_MODELS", "large-v3,large-v3-turbo,ivrit-ai/whisper-large-v3-turbo-ct2").split(",")
    if m.strip()
]
LANGUAGES = [l.strip() for l in os.getenv("LANGUAGES", "ru,en,he").split(",") if l.strip()]
IDLE_TIMEOUT = int(os.getenv("IDLE_TIMEOUT", "1800"))
# free VRAM as soon as the queue of jobs is empty; 0 — only after IDLE_TIMEOUT
UNLOAD_AFTER_QUEUE = os.getenv("UNLOAD_AFTER_QUEUE", "1").strip().lower() not in ("0", "false", "no", "off")
DEVICE = os.getenv("DEVICE", "auto")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "")
CPU_THREADS = int(os.getenv("CPU_THREADS", "0"))
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))
BATCH_SIZE = max(1, int(os.getenv("BATCH_SIZE", "16")))  # chunks per step in batched mode (batched=true)
MODEL_DIR = os.getenv("MODEL_DIR", str(BASE_DIR / "models"))
API_KEY = os.getenv("API_KEY", "")
# Folders mode A may read audio from and write results to. Separated by ';'. Empty = any.
ALLOWED_ROOTS = [
    os.path.normcase(str(Path(p.strip()).resolve())) for p in os.getenv("ALLOWED_ROOTS", "").split(";") if p.strip()
]
MAX_JOBS_KEPT = int(os.getenv("MAX_JOBS_KEPT", "200"))
# Queue on disk: after a restart or power loss unfinished jobs continue.
STATE_FILE = os.getenv("STATE_FILE", str(BASE_DIR / "jobs_state.json"))  # empty = do not save
MAX_RESUMES = int(
    os.getenv("MAX_RESUMES", "3")
)  # how many times in a row a job may be interrupted before it becomes an error
URL_RETRIES = int(os.getenv("URL_RETRIES", "3"))  # retries on a lost connection (links, mode C)
COOKIES_FILE = os.getenv(
    "COOKIES_FILE", str(BASE_DIR / "cookies.txt")
)  # YouTube cookies (sent by the Chrome extension)
# YouTube took the server for a bot: pauses before auto-retry, minutes; empty = fail at once
YT_BLOCK_DELAYS = [float(x) * 60 for x in os.getenv("YT_BLOCK_DELAYS", "30,60,120,240").split(",") if x.strip()]
# ID of the chrome-extension/ extension (set by the key field in its manifest.json): cookies are accepted only from it
EXTENSION_ID = os.getenv("EXTENSION_ID", "piofoippdcapfejdhdenldhoocpifhka")
URL_RETRY_DELAY = float(os.getenv("URL_RETRY_DELAY", "30"))  # pause before a retry, growing: 30, 60, 90 s


def _storage_dir():
    """Everything the server saves itself (uploads, link results, temp files):
    INBOX_DIR if set; otherwise D:\\Storage\\Whisper; if there is no drive D: (or it is not writable) — inbox next to the code."""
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
TMP_DIR = Path(INBOX_DIR) / "_tmp"  # mode B temp files (deleted right after decoding)
URL_MAX_ITEMS = int(os.getenv("URL_MAX_ITEMS", "500"))  # max files per link (folder/playlist)
YTDLP_FORMAT = os.getenv("YTDLP_FORMAT", "bestaudio/best")  # yt-dlp format: audio only if the site offers it
DEFAULT_FORMATS = os.getenv("DEFAULT_FORMATS", "md,srt")
MD_BLOCK_MINUTES = int(os.getenv("MD_BLOCK_MINUTES", "10"))  # block size in .md and index rows
MD_PARAGRAPH_GAP = float(os.getenv("MD_PARAGRAPH_GAP", "2.0"))  # pause (s) that starts a new paragraph
MD_PARAGRAPH_MAX = float(os.getenv("MD_PARAGRAPH_MAX", "60"))  # max paragraph length (s)
AUDIO_EXTS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".opus",
    ".flac",
    ".aac",
    ".wma",
    ".webm",
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".m4v",
    ".amr",
    ".3gp",
}

FFMPEG = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")

if DEVICE == "auto":
    DEVICE = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
if not COMPUTE_TYPE:
    COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

LOG_FILE = os.getenv("LOG_FILE", str(BASE_DIR / "whisper.log"))  # empty = console only
log = logging.getLogger("whisper")


class _QuietPolling(logging.Filter):
    """Do not log frequent status polls (GET /v1/jobs, /health)."""

    def filter(self, record):
        msg = record.getMessage()
        return not ('"GET /v1/jobs' in msg or '"GET /health' in msg)


def setup_logging():
    """Console + LOG_FILE (rotated, 10 MB x 5), INFO, and the polling filter on uvicorn.access. Called once by
    the entry point (and the test facade), never at import: the log file is opened here."""
    handlers = [logging.StreamHandler()]
    if LOG_FILE:
        from logging.handlers import RotatingFileHandler

        handlers.append(RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _QuietPolling) for f in access.filters):
        access.addFilter(_QuietPolling())


PROMPT_FILE = os.getenv("PROMPT_FILE", "whisper_prompt.txt")
HOTWORDS_FILE = os.getenv("HOTWORDS_FILE", "whisper_hotwords.txt")
