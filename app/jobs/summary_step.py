"""Summary step of a job: the language, stage and progress of the summary, its files and its errors.
Layer: service (the job rules around app.summary.summarize; the LLM and the files are behind that module).

Main: job_summary(job, md_text, out_dir, stem, where, base, span, detected) — the summary files, or [] with
job["summary_error"] when the model fails (the transcript stays); summary_lang_for(job, detected) — the
language asked in job["summary_target"] (ru / en) wins, "auto" follows the recording.
Used by: runners, url_job, md_summary as summary_step.job_summary (tests patch it, summarize_md, write_summary here).
Depends on: app.transcription.models (Whisper is unloaded before a summary), app.jobs.store (stop_check), app.summary.summarize, app.errors.job_errors.
Easy to break: a stop (JobStopped, or any error after "Stop") is re-raised, never stored as summary_error.
"""

import logging
import re

from app.errors.job_errors import JobStopped
from app.jobs import store
from app.summary.summarize import md_language, summarize_md, summary_target, write_summary
from app.transcription import models

log = logging.getLogger("whisper")


def summary_lang_for(job, detected=None):
    """Summary language = the one the client asked for (job["summary_target"]: ru / en). With "auto" (or a job
    saved before the field existed) — the language Whisper detected (the recording's main language), any. If
    unknown (finishing after a failure) — the finished job's language or the one set at start; otherwise en."""
    target = summary_target(job.get("summary_target"))
    if target != "auto":
        return target
    for l in (detected, job.get("language")):
        l = (l or "").strip().lower()
        if l not in ("auto", "multi") and re.fullmatch(r"[a-z]{2,3}(-[a-z]+)?", l):
            return l
    return "en"


def job_summary(job, md_text, out_dir, stem, where, base=50, span=50, detected=None):
    """Summary for a job with summary=true. A model error does not ruin the transcript: the text goes to
    job["summary_error"], [] is returned. A stop (JobStopped) is re-raised."""
    lang = summary_lang_for(job, detected or md_language(md_text))
    job["summary_lang"] = lang  # the actual summary language (visible in GET /v1/jobs)
    job["stage"] = f"делаю саммари: {where}"
    # job progress: transcription is the first half, the summary the second (base..base+span)
    job["progress"] = int(base)
    if any(slot.get("loaded") for slot in models.manager.status().values()):
        models.manager.unload()  # the text model and Whisper take turns on the GPU; a slot in use stays
    try:
        text = summarize_md(
            md_text,
            lang,
            should_stop=store.stop_check(job),
            progress=lambda f: job.__setitem__("progress", int(base + span * f)),
        )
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
