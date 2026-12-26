"""Job "summary from a ready .md": no transcription, Whisper is not needed.
Layer: service (summary-only job); the file is read through app.results.result_files.
Main: read_md(path) — text or MdError (missing, not a file, unreadable, over MAX_MD_BYTES, not UTF-8, empty);
enqueue_md_summary(md_path, out_dir, deferred) — a kind="md" job; run_md_job(job) — summary_step.job_summary,
progress 0–100, a summary error = a job error. Several .md form a batch: enter_summary_phase first (variant A).
Depends on: app.jobs.store, app.jobs.summary_step, app.jobs.runners (enter_summary_phase), app.clock.timestamps,
app.results.result_files, app.summary.summarize.
Easy to break: the result is summary_<name>.<format> next to the .md (a same-named one is overwritten).
"""

import logging
import uuid
from pathlib import Path

from app.clock.timestamps import now_iso
from app.jobs import runners, store, summary_step
from app.results import result_files
from app.summary.summarize import md_language, summary_prompt_lang, summary_target

log = logging.getLogger("whisper")

MAX_MD_BYTES = 10 * 1024 * 1024  # a 4 h transcript is about 250 KB


class MdError(ValueError):
    pass


def read_md(path):
    p = Path(path)
    try:
        if result_files.exists(p) and not result_files.is_file(p):
            raise MdError(f"{p.name}: это не файл")
        if result_files.size(p) > MAX_MD_BYTES:
            raise MdError(f"{p.name}: больше {MAX_MD_BYTES // (1024 * 1024)} МБ")
        text = result_files.read_bytes(p).decode("utf-8-sig")
    except FileNotFoundError:
        raise MdError(f"{p.name}: файл не найден") from None
    except UnicodeDecodeError:
        raise MdError(f"{p.name}: не текст в UTF-8") from None
    except OSError as e:
        raise MdError(f"{p.name}: не удалось прочитать ({e.strerror or e})") from None
    if not text.strip():
        raise MdError(f"{p.name}: пустой файл")
    return text


def enqueue_md_summary(md_path, out_dir, summary_lang="auto", deferred=False):
    md = Path(md_path)
    job = {
        "id": uuid.uuid4().hex[:8],
        "kind": "md",
        "path": str(md),
        "status": "queued",
        "progress": 0,
        "stage": "",
        "model": None,
        "language": None,
        "task": "summary",
        "prompt": None,
        "prompt_source": None,
        "hotwords": None,
        "hotwords_source": None,
        "vad_filter": False,
        "formats": ["md"],
        "output_dir": str(out_dir),
        "overwrite": False,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": now_iso(),
        "started": None,
        "finished": None,
        "source": "web",
        "batched": False,
        "resumed": 0,
        "summary": True,
        "summary_lang": summary_prompt_lang(summary_target(summary_lang)),
        "summary_outputs": [],
        "summary_target": summary_target(summary_lang),
    }
    if deferred:
        job["summary_deferred"] = True
    ev = store.add_job(job)
    log.info("Queued summary job %s: %s", job["id"], md)
    return job, ev


def run_md_job(job):
    job.update(status="running", started=now_iso())
    md = Path(job["path"])
    text = read_md(md)
    if job.get("summary_deferred"):  # cleared at the end: after a restart the batch prepares the GPU again
        runners.enter_summary_phase(job)
    job.pop("summary_error", None)
    # summary language: the one asked for (summary_target); with "auto" — from the .md header (language:), else en
    outputs = summary_step.job_summary(
        job,
        text,
        Path(job["output_dir"]),
        md.stem,
        md.name,
        base=0,
        span=100,
        detected=md_language(text) or job.get("summary_lang"),
    )
    if not outputs:  # a summary-only job has no other result — this is a job error
        raise RuntimeError(job.pop("summary_error", None) or "саммари не сделано")
    job.pop("summary_deferred", None)
    job.update(status="done", progress=100, outputs=list(outputs), summary_outputs=list(outputs), stage="")
