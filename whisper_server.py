"""
Whisper server (faster-whisper + FastAPI). Manual: MANUAL.md
Layer: entry point (wires the app package, starts the worker and uvicorn). Known mix: parses whisper.env
(_load_env_file) and adds the CUDA DLL folders itself; candidates for app.config.

Modes:
  A) A file or folder on the server disk -> results (md/txt/srt/vtt/json) next to the audio:
     POST /v1/local/transcribe  (JSON), status: GET /v1/jobs/{id}
  B) File upload over HTTP, result in the response (OpenAI-compatible):
     POST /v1/audio/transcriptions (multipart)
  C) A link: online video/playlist (yt-dlp), Google Drive, Yandex Disk (file or folder with subfolders).
     Media is streamed into ffmpeg and never written to disk; several files -> zip with the folder structure.
     POST /v1/url/transcribe (JSON)

The model loads on the first request and unloads after IDLE_TIMEOUT seconds idle.

Entry point: loads whisper.env, imports the app package (API — app/api.py, jobs — app/jobs/),
starts the queue worker and runs uvicorn. Do not rename this file: the Task Scheduler and
whisper_service.ps1 look for it.
"""
import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# --- Settings from whisper.env (KEY=VALUE) next to the script; environment variables take priority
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


# --- Windows: add CUDA DLLs from the pip packages nvidia-cublas-cu12 / nvidia-cudnn-cu12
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

# The app package: import only AFTER whisper.env is loaded above (LLM_* and SUMMARY_* are read at import).
from app import config  # noqa: E402  (settings; log and logging are configured when it is imported)
from app.api import (  # noqa: E402,F401
    LocalRequest, UrlRequest, app, get_job, health, list_jobs, rerun_job, stop_all_jobs, stop_job,
    delete_job, web_page, WEB_PAGE)
from app.errors import JobStopped, YtBlocked, err_text  # noqa: E402,F401
from app.jobs import worker  # noqa: E402
from app.jobs.retries import is_network_error, with_retries  # noqa: E402,F401
from app.jobs.url_job import _item_key  # noqa: E402,F401
from app.jobs.store import (  # noqa: E402,F401
    JOB_EVENTS, JOBS, JOBS_LOCK, _job_result_paths, _stop_check, delete_job_files, prune_jobs, public,
    restore_jobs)
from app.jobs.summary_step import summary_lang_for  # noqa: E402,F401
from app.jobs.worker import (  # noqa: E402,F401
    _more_summary_jobs, drop_replaced, enqueue_job, enqueue_url_job, job_worker, release_blocked)
from app.clock.timestamps import now_iso  # noqa: E402,F401
from app.results.render import main_language, render_md  # noqa: E402,F401
from app.sources.cloud import gdrive_audio  # noqa: E402,F401
from app.sources.link_items import _part, _safe_name, _split_rel  # noqa: E402,F401
from app.sources.youtube import clean_cookie_copies, decode_ytdlp, has_cookies, is_bot_check, yt_call  # noqa: E402,F401
from app.summary.llm import LLMTruncated  # noqa: E402,F401
from app.summary.summarize import summarize_md, write_summary  # noqa: E402,F401
from app.transcription.transcribe import _decode_segments  # noqa: E402,F401

# Read-only (tests, scripts). Names tests patch (transcribe_audio, load_audio, JOB_QUEUE,
# save_jobs, run_*_job, item_audio, retry_pause, ...) are NOT exported here: patch them in the modules
# where they are called (app.jobs.runners / url_job / retries / store / worker, app.api, app.transcription.audio, app.transcription.transcribe).

log = logging.getLogger("whisper")

worker.start()  # the queue worker and retry_loop start at import, as before (the model is not loaded)


if __name__ == "__main__":
    log.info("Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
             config.DEVICE, config.COMPUTE_TYPE, config.DEFAULT_MODEL, config.IDLE_TIMEOUT, config.FFMPEG or "PyAV", config.INBOX_DIR)
    clean_cookie_copies()
    restore_jobs()  # an unfinished queue after a restart / power loss
    # log_config=None: uvicorn does not reconfigure logging, everything goes to our handlers (console + file)
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_config=None)
