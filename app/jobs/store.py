"""Job storage: JOBS, locks, the queue, saving to STATE_FILE and restoring after a restart.
Layer: shared state (owns JOBS, the queue, the locks); the state file through app.jobs.state_file.
Main: JOBS/JOB_EVENTS/JOB_QUEUE/JOBS_LOCK/STATE_LOCK, save_jobs (an unread state file is first set aside as
.locked-<time>), add_job, get_job, jobs_snapshot, summary_jobs_queued, work_left, restore_jobs, prune_jobs, public, delete_job_files.
Depends on: app.config, app.clock.timestamps, app.jobs.state_file, app.results.result_files; no other app.jobs
module and no service (the summary step is app.jobs.summary_step).
Easy to break: JOBS/JOBS_LOCK/JOB_EVENTS — one object per process (never recreate); tests patch JOB_QUEUE, so read
it as store.JOB_QUEUE; save_jobs only through this module and never under JOBS_LOCK.
"""

import logging
import os
import queue
import threading
from pathlib import Path

from app import config
from app.clock.timestamps import now_iso
from app.jobs import state_file
from app.results import result_files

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


def stop_check(job):
    """Callback for transcribe_audio: the user pressed "Stop"."""
    return lambda: bool(job.get("stop_requested"))


def public(job):
    """A job for the API response: without the internal resume state."""
    job = dict(job)  # a snapshot: the worker may be adding keys right now
    return {
        k: v
        for k, v in job.items()
        if k
        not in (
            "resume",
            "planned_outputs",
            "stop_requested",
            "transcript_done",
            "replaces",
            "pending_delete",
            "written_files",
        )
    }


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
    if not config.STATE_FILE:
        return 0
    saved = _read_saved_state()
    if saved is None:
        return 0
    resume, purge = [], []
    with JOBS_LOCK:
        for j in saved:
            kind = _restored_kind(j)
            if kind == "purge":
                purge.append(j)
            if kind in ("keep", "resume"):
                JOBS[j["id"]] = j
            if kind == "resume":
                resume.append(j)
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


def _read_saved_state():
    """The saved job list, or None: no file, broken content (renamed to .bad), or a held / unreadable file
    (kept; the first save sets it aside)."""
    global _state_unread
    try:
        return state_file.read_jobs(config.STATE_FILE)
    except ValueError:  # broken content: set it aside so the next start begins clean
        log.exception("Broken job state %s, renaming it to .bad", config.STATE_FILE)
        state_file.quarantine(config.STATE_FILE)
    except OSError:  # held or unreadable: the content may be valid, the first save sets it aside
        log.exception("Cannot read job state %s, keeping the file", config.STATE_FILE)
        with STATE_LOCK:
            _state_unread = True
    return None


def _restored_kind(j):
    """Under JOBS_LOCK. What to do with a saved job: "skip", "purge" (delete its files, not listed),
    "keep" (listed) or "resume" (listed and queued). Updates j in place."""
    if not isinstance(j, dict) or not isinstance(j.get("id"), str) or j["id"] in JOBS:
        return "skip"
    if j.get("status") not in PERSIST_STATUSES:
        return "skip"
    if j.get("pending_delete") is not None:  # ✕ on a running job, the service restarted before it was removed
        if isinstance(j["pending_delete"], dict) and j["pending_delete"].get("files"):
            return "purge"
        return "skip"
    if j["status"] == "running" and j.get("stop_requested"):  # the stop did not get to finish
        j.update(status="stopped", stage="", finished=now_iso())
        j.pop("stop_requested", None)
        j.pop("planned_outputs", None)
    if j["status"] not in ("queued", "running"):
        return "keep"
    return "resume" if _requeue_unfinished(j) else "keep"


def _requeue_unfinished(j):
    """A queued or interrupted job: count the interrupt, give up after MAX_RESUMES in a row (error),
    otherwise mark it queued. True when it goes back to the queue."""
    if j["status"] == "running":  # interrupted while running: shutdown, crash, restart
        # resumed — total (for the list), interrupts — in a row without progress (for MAX_RESUMES);
        # for a folder link interrupts is reset after each finished file
        j["interrupts"] = (j.get("interrupts", j.get("resumed")) or 0) + 1
        j["resumed"] = (j.get("resumed") or 0) + 1
    if (j.get("interrupts", j.get("resumed")) or 0) > config.MAX_RESUMES:
        j.update(
            status="error",
            stage="",
            finished=now_iso(),
            error=f"задача прерывалась {j.get('interrupts', j.get('resumed'))} раз подряд — пропущена",
        )
        j.pop("resume", None)
        j.pop("planned_outputs", None)
        return False
    if not j.get("retry_at"):  # a job deferred because of YouTube keeps its retry time
        j["stage"] = "ждёт продолжения после перезапуска" if j.get("resumed") else ""
    j["status"] = "queued"
    return True


def get_job(job_id):
    """The job itself, or None. Its fields change only through app.jobs.transitions and the run of the job."""
    with JOBS_LOCK:
        return JOBS.get(job_id)


def jobs_snapshot():
    """The jobs that are listed now."""
    with JOBS_LOCK:
        return list(JOBS.values())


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
        return any(
            j.get("summary") and j["status"] == "queued" and not j.get("retry_at") and j["id"] != exclude
            for j in JOBS.values()
        )


def work_left():
    """A job is running or queued (not one that waits for a YouTube block to lift)."""
    with JOBS_LOCK:
        return any(
            j["status"] == "running" or (j["status"] == "queued" and not j.get("retry_at")) for j in JOBS.values()
        )


def prune_jobs():
    with JOBS_LOCK:
        # stopped jobs are not pruned: they will be run again
        finished = [j for j in JOBS.values() if j["status"] in ("done", "error")]
        for j in sorted(finished, key=lambda j: j["created"])[: max(0, len(JOBS) - config.MAX_JOBS_KEPT)]:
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


def remove_job(job_id, job):
    """Remove a job from the list (under the caller's JOBS_LOCK) — files are deleted afterwards, outside the lock."""
    job["status"] = "removed"  # a wait=true response will show the job was removed
    JOBS.pop(job_id, None)
