"""Job storage: JOBS, locks, the queue, saving to STATE_FILE and restoring after a restart.
Layer: shared state (owns JOBS, the queue and the locks). Known mix: also the adapter for
STATE_FILE and for deleting result files.

Main: JOBS/JOB_EVENTS/JOB_QUEUE/JOBS_LOCK/STATE_LOCK, save_jobs (tmp + replace under STATE_LOCK),
add_job (new job: list, event, queue), summary_jobs_queued, restore_jobs, prune_jobs, public (API response
without internal keys), job_summary (summary for a job),
delete_job_files/_job_result_paths/prune_empty_dirs (result files; restore_jobs needs them).
Depends on: app.config, app.render, app.errors, app.summary.summarize. No other app.jobs modules here (cycle).
Easy to break: JOBS/JOBS_LOCK/JOB_EVENTS — one object per process (never recreate); tests patch JOB_QUEUE,
so read it only as store.JOB_QUEUE; save_jobs/json/job_summary — through this module.
"""
import json
import logging
import os
import queue
import re
import threading
import time
from pathlib import Path

from app import config
from app.errors import JobStopped
from app.render import now_iso
from app.summary.summarize import _md_lang, summarize_md, write_summary

log = logging.getLogger("whisper")

JOBS = {}
JOB_EVENTS = {}
JOB_QUEUE = queue.Queue()
JOBS_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
PERSIST_STATUSES = ("queued", "running", "done", "error", "stopped")


def _stop_check(job):
    """Callback for transcribe_audio: the user pressed "Stop"."""
    return lambda: bool(job.get("stop_requested"))


def public(job):
    """A job for the API response: without the internal resume state."""
    job = dict(job)  # a snapshot: the worker may be adding keys right now
    return {k: v for k, v in job.items() if k not in ("resume", "planned_outputs", "stop_requested",
                                                     "transcript_done", "replaces", "pending_delete", "written_files")}


def _replace_with_retry(tmp, dst, attempts=5, pause=0.08):
    """os.replace with retries: on Windows the target is briefly held by an antivirus/indexer (PermissionError,
    WinError 5/32/33). Up to ~0.3 s in total; the last error is raised."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, dst)
            return
        except OSError as e:
            transient = isinstance(e, PermissionError) or getattr(e, "winerror", None) in (5, 32, 33)
            if not transient or attempt == attempts - 1:
                raise
            time.sleep(pause)


def save_jobs():
    """Atomically writes the job list to STATE_FILE (tmp + replace). Do not call under JOBS_LOCK."""
    if not config.STATE_FILE:
        return
    with STATE_LOCK:  # snapshot and write under one lock: an older snapshot never overwrites a newer one
        with JOBS_LOCK:
            snap = [dict(j) for j in JOBS.values() if j.get("status") in PERSIST_STATUSES]
        try:
            data = json.dumps({"version": 1, "saved": now_iso(), "jobs": snap}, ensure_ascii=False)
            tmp = config.STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            _replace_with_retry(tmp, config.STATE_FILE)
        except Exception:
            log.exception("Cannot save job state to %s", config.STATE_FILE)


def restore_jobs():
    """At start: finished and failed jobs go back to the list (result links keep working),
    unfinished ones (queued / interrupted while running) go back to the queue. Returns the number resumed."""
    if not config.STATE_FILE or not os.path.isfile(config.STATE_FILE):
        return 0
    try:
        with open(config.STATE_FILE, encoding="utf-8") as f:
            saved = json.load(f).get("jobs", [])
        if not isinstance(saved, list):
            raise ValueError("jobs is not a list")
    except Exception:
        log.exception("Cannot read job state %s, renaming it to .bad", config.STATE_FILE)
        try:
            os.replace(config.STATE_FILE, config.STATE_FILE + ".bad")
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
            if j.get("pending_delete") is not None:  # ✕ on a running job, the service restarted before it was removed
                if isinstance(j["pending_delete"], dict) and j["pending_delete"].get("files"):
                    purge.append(j)
                continue
            if j["status"] == "running" and j.get("stop_requested"):  # the stop did not get to finish
                j.update(status="stopped", stage="", finished=now_iso())
                j.pop("stop_requested", None)
                j.pop("planned_outputs", None)
            if j["status"] in ("queued", "running"):
                if j["status"] == "running":  # interrupted while running: shutdown, crash, restart
                    # resumed — total (for the list), interrupts — in a row without progress (for MAX_RESUMES);
                    # for a folder link interrupts is reset after each finished file
                    j["interrupts"] = (j.get("interrupts", j.get("resumed")) or 0) + 1
                    j["resumed"] = (j.get("resumed") or 0) + 1
                if (j.get("interrupts", j.get("resumed")) or 0) > config.MAX_RESUMES:
                    j.update(status="error", stage="", finished=now_iso(),
                             error=f"задача прерывалась {j.get('interrupts', j['resumed'])} раз подряд — пропущена")
                    j.pop("resume", None)
                    j.pop("planned_outputs", None)
                else:
                    if not j.get("retry_at"):  # a job deferred because of YouTube keeps its retry time
                        j["stage"] = "ждёт продолжения после перезапуска" if j.get("resumed") else ""
                    j["status"] = "queued"
                    resume.append(j)
            JOBS[j["id"]] = j
    # first those that were running (they were earliest in the queue), then by queueing time;
    # deferred batch summaries — after all transcriptions (Whisper and the full-GPU model do not fit together)
    resume.sort(key=lambda j: (bool(j.get("summary_deferred")), j.get("started") is None, j.get("created") or ""))
    for j in resume:
        JOB_QUEUE.put(j["id"])
    save_jobs()
    for j in purge:
        delete_job_files(j)
    if saved:
        log.info("Restored %d job(s) from %s, %d resumed", len(saved), config.STATE_FILE, len(resume))
    return len(resume)


def add_job(job):
    """New job: into the list, a "done" event (for a request with wait), into the queue. Returns the event."""
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    JOB_QUEUE.put(job["id"])
    return ev


def summary_jobs_queued(exclude=None):
    """The queue has jobs with a summary (except exclude) that are not waiting for a YouTube block to lift."""
    with JOBS_LOCK:
        return any(j.get("summary") and j["status"] == "queued" and not j.get("retry_at")
                   and j["id"] != exclude for j in JOBS.values())


def prune_jobs():
    with JOBS_LOCK:
        # stopped jobs are not pruned: they will be run again
        finished = [j for j in JOBS.values() if j["status"] in ("done", "error")]
        for j in sorted(finished, key=lambda j: j["created"])[:max(0, len(JOBS) - config.MAX_JOBS_KEPT)]:
            JOBS.pop(j["id"], None)
    save_jobs()


def prune_empty_dirs(d):
    """Delete a results folder only if no files are left in it (and its subfolders) — rmtree is not
    used: the folder may hold other files (uploads, results of other jobs).
    The storage and day folders (INBOX/<date>) are never deleted."""
    inbox = Path(config.INBOX_DIR).resolve()
    try:
        root = Path(d).resolve()
        if root == inbox or root.parent == inbox or inbox not in root.parents or not root.is_dir():
            return False
        for sub in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            try:
                sub.rmdir()  # only an empty one
            except OSError:
                pass
        root.rmdir()
        return True
    except OSError:
        return False


def _job_result_paths(job):
    """Result files and folders of a job (all runs, including unfinished and replaced ones).
    The source (job["path"]) is never included; folders only inside INBOX_DIR."""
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
    inbox = str(Path(config.INBOX_DIR).resolve()).lower()
    files = {f for f in files if f and str(Path(f).resolve()).lower() != src}
    dirs = {d for d in dirs if str(Path(d).resolve()).lower().startswith(inbox + os.sep)}
    return files, dirs


def delete_job_files(job):
    files, dirs = _job_result_paths(job)
    with JOBS_LOCK:  # a file another job refers to (the same file queued again) is left alone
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
    """Remove a job from the list (under the caller's JOBS_LOCK) — files are deleted afterwards, outside the lock."""
    job["status"] = "removed"  # a wait=true response will show the job was removed
    JOBS.pop(job_id, None)


def summary_lang_for(job, detected=None):
    """Summary language = the language Whisper detected (the recording's main language), any. If unknown
    (finishing after a failure) — the finished job's language or the one set at start; otherwise en."""
    for l in (detected, job.get("language")):
        l = (l or "").strip().lower()
        if l not in ("auto", "multi") and re.fullmatch(r"[a-z]{2,3}(-[a-z]+)?", l):
            return l
    return "en"


def job_summary(job, md_text, out_dir, stem, where, base=50, span=50, detected=None):
    """Summary for a job with summary=true. A model error does not ruin the transcript: the text goes to
    job["summary_error"], [] is returned. A stop (JobStopped) is re-raised."""
    lang = summary_lang_for(job, detected or _md_lang(md_text))
    job["summary_lang"] = lang  # the actual summary language (visible in GET /v1/jobs)
    job["stage"] = f"делаю саммари: {where}"
    # job progress: transcription is the first half, the summary the second (base..base+span)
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
