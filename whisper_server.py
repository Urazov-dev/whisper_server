"""Whisper server (faster-whisper + FastAPI) — entry point. Manual: MANUAL.md
Layer: entry point. Importing this file does nothing; main() loads whisper.env and CUDA DLLs (app.startup), then
imports the app package (its settings are read at import: never import app at the top here), sets up logging,
starts the queue worker, restores saved jobs and runs uvicorn.
Modes: A) a file / folder on the server disk (POST /v1/local/transcribe); B) an upload, OpenAI-compatible
(POST /v1/audio/transcriptions); C) a link: video, playlist, Google Drive, Yandex Disk (POST /v1/url/transcribe);
media is streamed into ffmpeg, never written to disk; several files -> a zip with the folder structure.
The model loads on the first request and unloads after IDLE_TIMEOUT seconds idle.
Easy to break: do not rename this file — the Task Scheduler and whisper_service.ps1 look for it.
"""

import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def prepare():
    """whisper.env (environment variables take priority) and the CUDA DLL folders: before the settings are read.
    app.startup reads no settings, so importing it here is safe."""
    from app.startup import cuda_dlls, env_file

    env_file.load_env_file(Path(os.getenv("WHISPER_ENV_FILE", str(BASE_DIR / "whisper.env"))))
    cuda_dlls.add_nvidia_dll_dirs()


def main():
    prepare()
    # the app package only now: its settings are read at import
    import uvicorn

    from app import config

    config.setup_logging()
    from app.api import app
    from app.jobs import store, worker
    from app.sources.youtube import clean_cookie_copies

    log = logging.getLogger("whisper")
    worker.start()  # the queue worker and retry_loop (the model is not loaded)
    log.info(
        "Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
        config.DEVICE,
        config.COMPUTE_TYPE,
        config.DEFAULT_MODEL,
        config.IDLE_TIMEOUT,
        config.FFMPEG or "PyAV",
        config.INBOX_DIR,
    )
    clean_cookie_copies()
    store.restore_jobs()  # an unfinished queue after a restart / power loss
    # log_config=None: uvicorn does not reconfigure logging, everything goes to our handlers (console + file)
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_config=None)


if __name__ == "__main__":
    main()
