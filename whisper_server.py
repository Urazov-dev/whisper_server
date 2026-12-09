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

Точка входа: загружает whisper.env, подключает пакет app (API — app/api.py, задачи — app/jobs/),
поднимает воркер очереди и запускает uvicorn. Имя файла менять нельзя: его ищут планировщик и
whisper_service.ps1.
"""
import logging
import os
from pathlib import Path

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

import uvicorn  # noqa: E402
from fastapi import HTTPException  # noqa: E402,F401

# Пакет app: импортировать только ПОСЛЕ загрузки whisper.env выше (LLM_* и SUMMARY_* читаются при импорте).
from app import config  # noqa: E402  (настройки; log и логирование настраиваются при его импорте)
from app.api import (  # noqa: E402,F401
    LocalRequest, UrlRequest, app, get_job, health, list_jobs, rerun_job, stop_all_jobs, stop_job,
    delete_job, web_page, WEB_PAGE)
from app.errors import JobStopped, YtBlocked, err_text  # noqa: E402,F401
from app.jobs import worker  # noqa: E402
from app.jobs.runners import _item_key, is_network_error, with_retries  # noqa: E402,F401
from app.jobs.store import (  # noqa: E402,F401
    JOB_EVENTS, JOBS, JOBS_LOCK, _job_result_paths, _stop_check, delete_job_files, prune_jobs, public,
    restore_jobs, summary_lang_for)
from app.jobs.worker import (  # noqa: E402,F401
    _more_summary_jobs, drop_replaced, enqueue_job, enqueue_url_job, job_worker, release_blocked)
from app.render import main_language, now_iso, render_md  # noqa: E402,F401
from app.sources.cloud import gdrive_audio  # noqa: E402,F401
from app.sources.common import _part, _safe_name, _split_rel  # noqa: E402,F401
from app.sources.youtube import clean_cookie_copies, decode_ytdlp, has_cookies, is_bot_check, yt_call  # noqa: E402,F401
from app.summary.llm import LLMTruncated  # noqa: E402,F401
from app.summary.summarize import summarize_md, write_summary  # noqa: E402,F401
from app.transcribe import _decode_segments  # noqa: E402,F401

# Только для чтения (тесты, скрипты). Имена, которые тесты подменяют (transcribe_audio, load_audio, JOB_QUEUE,
# save_jobs, run_*_job, item_audio, retry_pause, ...), здесь НЕ экспортируются: подменять их нужно в модулях,
# где они вызываются (app.jobs.runners / store / worker, app.api, app.audio, app.transcribe).

log = logging.getLogger("whisper")

worker.start()  # воркер очереди и retry_loop стартуют при импорте, как и раньше (модель не грузится)


if __name__ == "__main__":
    log.info("Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
             config.DEVICE, config.COMPUTE_TYPE, config.DEFAULT_MODEL, config.IDLE_TIMEOUT, config.FFMPEG or "PyAV", config.INBOX_DIR)
    clean_cookie_copies()
    restore_jobs()  # незаконченная очередь после перезапуска / отключения питания
    # log_config=None: uvicorn не перенастраивает логи, всё идёт в наши обработчики (консоль + файл)
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_config=None)
