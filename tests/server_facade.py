"""Test facade: the names tests read from one place (formerly re-exported by whisper_server.py).
Layer: test helper (not shipped code). Importing it configures logging and starts the queue worker and
retry_loop, as importing whisper_server did before (the model is not loaded); conftest sets the environment
first. Names tests patch (transcribe_audio, load_audio, JOB_QUEUE, save_jobs, run_*_job, item_audio,
retry_pause, ...) are NOT patched here: patch them in the modules where they are called.
"""

import logging

from fastapi import HTTPException  # noqa: F401

from app import config
from app.api import (  # noqa: F401
    WEB_PAGE,
    LocalRequest,
    UrlRequest,
    app,
    delete_job,
    get_job,
    health,
    list_jobs,
    rerun_job,
    stop_all_jobs,
    stop_job,
    web_page,
)
from app.clock.timestamps import now_iso  # noqa: F401
from app.errors.job_errors import JobStopped, YtBlocked, err_text  # noqa: F401
from app.jobs import worker
from app.jobs.retries import is_network_error, with_retries  # noqa: F401
from app.jobs.store import (  # noqa: F401
    JOB_EVENTS,
    JOBS,
    JOBS_LOCK,
    _job_result_paths,
    delete_job_files,
    prune_jobs,
    public,
    restore_jobs,
    stop_check,
)
from app.jobs.summary_step import summary_lang_for  # noqa: F401
from app.jobs.url_job import _item_key  # noqa: F401
from app.jobs.worker import _more_summary_jobs, drop_replaced, enqueue_job, enqueue_url_job, job_worker, release_blocked  # noqa: F401
from app.names.safe_names import name_part, safe_name  # noqa: F401
from app.results.render import main_language, render_md  # noqa: F401
from app.sources.cloud import gdrive_audio  # noqa: F401
from app.sources.link_items import split_rel  # noqa: F401
from app.sources.youtube import clean_cookie_copies, decode_ytdlp, has_cookies, is_bot_check, yt_call  # noqa: F401
from app.summary.llm import LLMTruncated  # noqa: F401
from app.summary.summarize import summarize_md, write_summary  # noqa: F401
from app.transcription.transcribe import _decode_segments  # noqa: F401

config.setup_logging()
log = logging.getLogger("whisper")
worker.start()
