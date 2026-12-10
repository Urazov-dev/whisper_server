"""
Whisper server (faster-whisper + FastAPI). Manual: MANUAL.md
Layer: entry point (main() wires the parts in order: whisper.env and CUDA DLLs through app.startup, then the app
package, logging, the worker, saved jobs, uvicorn). Importing this file does nothing: everything starts in main().

Modes:
  A) A file or folder on the server disk -> results (md/txt/srt/vtt/json) next to the audio:
     POST /v1/local/transcribe  (JSON), status: GET /v1/jobs/{id}
  B) File upload over HTTP, result in the response (OpenAI-compatible):
     POST /v1/audio/transcriptions (multipart)
  C) A link: online video/playlist (yt-dlp), Google Drive, Yandex Disk (file or folder with subfolders).
     Media is streamed into ffmpeg and never written to disk; several files -> zip with the folder structure.
     POST /v1/url/transcribe (JSON)

The model loads on the first request and unloads after IDLE_TIMEOUT seconds idle.

Entry point: main() loads whisper.env, then imports the app package (its settings are read at import, so
never import app at the top of this file), configures logging, starts the queue worker, restores the saved
jobs and runs uvicorn. Do not rename this file: the Task Scheduler and whisper_service.ps1 look for it.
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
    log.info("Device=%s compute=%s default_model=%s idle=%ss decoder=%s storage=%s",
             config.DEVICE, config.COMPUTE_TYPE, config.DEFAULT_MODEL, config.IDLE_TIMEOUT, config.FFMPEG or "PyAV", config.INBOX_DIR)
    clean_cookie_copies()
    store.restore_jobs()  # an unfinished queue after a restart / power loss
    # log_config=None: uvicorn does not reconfigure logging, everything goes to our handlers (console + file)
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_config=None)


if __name__ == "__main__":
    main()
