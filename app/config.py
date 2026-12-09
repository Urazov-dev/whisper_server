"""Настройки сервера: переменные окружения, пути, логирование.

Главное: константы (HOST, PORT, DEFAULT_MODEL, STATE_FILE, INBOX_DIR, FFMPEG, MD_*, ...), выбор DEVICE
и COMPUTE_TYPE, логгер "whisper" (консоль + whisper.log), фильтр шума uvicorn.access.
Зависимости: ctranslate2 (число GPU для DEVICE=auto); ничего из app.* и whisper_server.
Легко сломать: пакет app импортируется ПОСЛЕ загрузки whisper.env в whisper_server.py (настройки
читаются при импорте); читать настройки только как config.X (не from app.config import X),
иначе подмена в тестах (monkeypatch.setattr(config, ...)) не подействует.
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
PROMPT_FILE = os.getenv("PROMPT_FILE", "whisper_prompt.txt")
HOTWORDS_FILE = os.getenv("HOTWORDS_FILE", "whisper_hotwords.txt")
