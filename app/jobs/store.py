"""Job storage: JOBS, locks, the queue, saving to STATE_FILE and restoring after a restart.
Layer: shared state (owns JOBS, the queue and the locks). The state file goes through
app.jobs.state_file, result files through app.results.result_files.

Main: JOBS/JOB_EVENTS/JOB_QUEUE/JOBS_LOCK/STATE_LOCK, save_jobs (snapshot + state_file.write_jobs under STATE_LOCK;
an unread state file is first set aside as .locked-<time>, the save is skipped while that fails),
add_job (new job: list, event, queue), summary_jobs_queued, restore_jobs, prune_jobs, public (API response
without internal keys), job_summary (summary for a job),
delete_job_files/_job_result_paths (which result files a job owns; restore_jobs needs them).
Depends on: app.config, app.results.render, app.errors, app.summary.summarize, app.jobs.state_file, app.results.result_files. No other app.jobs modules here (cycle).
Easy to break: JOBS/JOBS_LOCK/JOB_EVENTS — one object per process (never recreate); tests patch JOB_QUEUE,
so read it only as store.JOB_QUEUE; save_jobs/job_summary — through this module.
"""
import logging
import os
import queue
import re
import threading
from pathlib import Path

from app import config
from app.results import result_files
from app.errors import JobStopped
from app.jobs import state_file
from app.results.render import now_iso
from app.summary.summarize import _md_lang, summarize_md, write_summary

log = logging.getLogger("whisper")

JOBS = {}
JOB_EVENTS = {}
JOB_QUEUE = queue.Queue()
JOBS_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
# True after restore_jobs could not read STATE_FILE: the file may hold valid jobs, so save_jobs first sets it
# aside (.locked-<time>) and skips the save while that fails. Changed only under STATE_LOCK.
_state_unread = False
_state_held_logged = False  # the "still unreadable" error is logged once, not on every save
PERSIST_STATUSES = ("queued", "running", "done", "error", "stopped")


def _stop_check(job):
    """Callback for transcribe_audio: the user pressed "Stop"."""
    return lambda: bool(job.get("stop_requested"))


def public(job):
    """A job for the API response: without the internal resume state."""
    job = dict(job)  # a snapshot: the worker may be adding keys right now
    return {k: v for k, v in job.items() if k not in ("resume", "planned_outputs", "stop_requested",
                                                     "transcript_done", "replaces", "pending_delete", "written_files")}


def save_jobs():
    """Atomically writes the job list to STATE_FILE (tmp + replace). Do not call under JOBS_LOCK."""
    if not config.STATE_FILE:
        return
    with STATE_LOCK:  # snapshot and write under one lock: an older snapshot never overwrites a newer one
        if not _set_aside_unread_state():
            return
        with JOBS_LOCK:
            snap = [dict(j) for j in JOBS.values() if j.get("status") in PERSIST_STATUSES]
        try:
            state_file.write_jobs(config.STATE_FILE, snap, now_iso())
        except Exception:
            log.exception("Cannot save job state to %s", config.STATE_FILE)


def _set_aside_unread_state():
    """Under STATE_LOCK. True when saving may go on: the state file was read at start, or it is now renamed
    to .locked-<time> (kept for the user). False while it is still held: the save is skipped."""
    global _state_unread, _state_held_logged
    if not _state_unread:
        return True
    try:
        dst = state_file.set_aside(config.STATE_FILE)
    except OSError:
        if not _state_held_logged:
            log.exception("Job state %s is still unreadable, not saving over it", config.STATE_FILE)
            _state_held_logged = True
        return False
    if dst:
        log.warning("Unread job state kept as %s", dst)
    _state_unread = _state_held_logged = False
    return True


def restore_jobs():
    """At start: finished and failed jobs go back to the list (result links keep working),
    unfinished ones (queued / interrupted while running) go back to the queue. Returns the number resumed."""
    global _state_unread
    if not config.STATE_FILE:
        return 0
    try:
        saved = state_file.read_jobs(config.STATE_FILE)
    except ValueError:  # broken content: set it aside so the next start begins clean
        log.exception("Broken job state %s, renaming it to .bad", config.STATE_FILE)
        state_file.quarantine(config.STATE_FILE)
        return 0
    except OSError:  # held or unreadable: the content may be valid, the first save sets it aside
        log.exception("Cannot read job state %s, keeping the file", config.STATE_FILE)
        with STATE_LOCK:
            _state_unread = True
        return 0
    if saved is None:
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
            if result_files.remove_file(f):
                n += 1
        except OSError:
            log.warning("job %s: cannot delete %s", job["id"], f)
    for d in dirs:
        if result_files.prune_empty_dirs(d, config.INBOX_DIR):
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
