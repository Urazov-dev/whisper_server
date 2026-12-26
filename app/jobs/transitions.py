"""Changes of a job's state that race with a user's request, each under JOBS_LOCK: take, stop, fail, defer, finish,
rerun, delete. Not here: what the run of a job writes itself (runners, url_job, md_summary): "running" with its start, progress, "done".
Layer: shared state (with app.jobs.store the only module that touches JOBS and JOB_EVENTS).
Main: take, mark_stopped, mark_failed, block, finish, release_blocked, request_delete, request_stop,
request_stop_all, requeue, defer_summary, enter_stage, wake_waiter.
Depends on: app.config, app.clock.timestamps, app.errors.job_errors, app.jobs.store.
Easy to break: nothing here saves, deletes files, queues or unloads a model: the caller does it after the lock is
released (save_jobs takes JOBS_LOCK itself). A decision and its change stay under one lock.
"""

import time
from datetime import datetime

from app import config
from app.clock.timestamps import now_iso
from app.errors.job_errors import JobNotFound, JobStateConflict, JobStopped, err_text
from app.jobs import store
from app.jobs.store import JOB_EVENTS, JOBS, JOBS_LOCK


def _listed(job_id):
    """Under JOBS_LOCK. The job, or JobNotFound."""
    job = JOBS.get(job_id)
    if not job:
        raise JobNotFound(job_id)
    return job


def take(job_id):
    """Mark a queued job running and return it; None when it must be skipped."""
    with JOBS_LOCK:  # under the lock: DELETE /v1/jobs must not remove a job the worker has already taken
        job = JOBS.get(job_id)
        # removed from the queue, stopped while queued, or a stale entry (the job was already rerun)
        if job is None or job["status"] != "queued":
            return None
        if (job.get("retry_at") or 0) > time.time():  # waiting for a YouTube block to lift: retry_loop will queue it
            return None
        job.pop("retry_at", None)
        job["status"] = "running"
        job.pop("stop_requested", None)
    return job


def mark_stopped(job):
    with JOBS_LOCK:
        job.update(status="stopped", stage="")


def mark_failed(job, error):
    with JOBS_LOCK:
        job.update(status="error", error=err_text(error))


def enter_stage(job, stage):
    """Show a new stage, unless the user has stopped the job: then JobStopped."""
    with JOBS_LOCK:
        if job.get("stop_requested"):
            raise JobStopped()
        job["stage"] = stage


def block(job, e):
    """YouTube asks to confirm this is not a bot: back to the queue with a delay (other jobs go on),
    an error after the last delay. Returns True when the user stopped the job meanwhile."""
    with JOBS_LOCK:
        n = job.get("block_retries") or 0
        if job.get("stop_requested"):
            job.update(status="stopped", stage="")
            return True
        if n >= len(config.YT_BLOCK_DELAYS):
            job.update(status="error", error=err_text(e), stage="")
            return False
        at = time.time() + config.YT_BLOCK_DELAYS[n]
        job.update(
            status="queued",
            retry_at=at,
            block_retries=n + 1,
            need_cookies=e.need_cookies,
            stage=f"{e} — повтор в {datetime.fromtimestamp(at):%H:%M}",
        )
        return False


def defer_summary(job, result):
    """The transcript is ready, the summary comes after the other files: back to the queue. JobStopped when the
    user stopped the job. result — the fields of the transcript (outputs, language, duration)."""
    with JOBS_LOCK:
        if job.get("stop_requested"):
            raise JobStopped()
        job.update(
            status="queued",
            summary_deferred=True,
            progress=50,
            stage="расшифровка готова, саммари — после остальных файлов",
            **result,
        )


def finish(job_id, job, stopped):
    """Final fields after a run. Returns (a stop was asked for, the pending delete or None); a job with a pending
    delete is off the list, its files are still there."""
    with JOBS_LOCK:  # "Run again" may have queued the job already — leave its fields alone
        if job["status"] != "queued":
            job["finished"] = now_iso()
        # the stop may have been requested on the last segment: the job managed to finish,
        # but VRAM must be freed anyway
        stop_asked = bool(job.pop("stop_requested", None)) or stopped
        if job["status"] == "done":
            # a stopped or failed job needs its state: ▶ continues with the next file
            job.pop("resume", None)
            job.pop("transcript_done", None)
        pdel = job.pop("pending_delete", None)
        if pdel is not None:  # ✕ on a running job: once stopped, remove it (and the files, if asked)
            store.remove_job(job_id, job)
        else:
            job.pop("planned_outputs", None)
    return stop_asked, pdel


def release_blocked(pred):
    """Take the delay off jobs deferred by a YouTube block for which pred(job) is true. Returns their ids."""
    with JOBS_LOCK:
        ready = [j for j in JOBS.values() if j["status"] == "queued" and j.get("retry_at") and pred(j)]
        for j in ready:
            j.pop("retry_at")
            j["stage"] = ""
        return [j["id"] for j in ready]


def request_delete(job_id, files):
    """Take a job off the list; a running one is asked to stop and goes after that.
    Returns (job, its status before)."""
    with JOBS_LOCK:
        job = _listed(job_id)
        was = job["status"]
        if was == "running":
            job["stop_requested"] = True
            prev = job.get("pending_delete") or {}
            job["pending_delete"] = {"files": bool(files) or bool(prev.get("files"))}  # a double click does not cancel
        else:
            store.remove_job(job_id, job)
    return job, was


def request_stop(job_id):
    """A queued job stops at once, a running one is asked to. Returns (job, its status before)."""
    with JOBS_LOCK:
        job = _listed(job_id)
        was = job["status"]
        if was == "queued":
            _stop_queued(job)
        elif was == "running":
            _ask_to_stop(job)
        else:
            raise JobStateConflict(f"Задача не идёт и не в очереди (статус {was})")
    return job, was


def request_stop_all():
    """The same for all jobs. Returns (stopped, asked to stop)."""
    with JOBS_LOCK:  # under the same lock the worker uses to take a job: a new one cannot slip through
        stopped = [j for j in JOBS.values() if j["status"] == "queued"]
        running = [j for j in JOBS.values() if j["status"] == "running"]
        for j in stopped:
            _stop_queued(j)
        for j in running:
            _ask_to_stop(j)
    return stopped, running


def _stop_queued(job):
    job.update(status="stopped", finished=now_iso(), stage="")


def _ask_to_stop(job):
    job["stop_requested"] = True
    job["stage"] = "останавливаю…"


def requeue(job_id):
    """Mark a finished, stopped or failed job (or one that waits for YouTube) queued again and return it."""
    with JOBS_LOCK:
        job = _listed(job_id)
        waiting = job["status"] == "queued" and job.get("retry_at")  # waiting for YouTube: "run now"
        if job["status"] not in ("stopped", "error", "done") and not waiting:
            raise JobStateConflict(
                f"Запустить снова можно только завершённую, остановленную задачу или с ошибкой (статус {job['status']})"
            )
        if job["status"] == "done":
            _start_over(job)
        job.pop("summary_error", None)
        job.update(
            status="queued", error=None, stage="", finished=None, interrupts=0, reruns=(job.get("reruns") or 0) + 1
        )
        if job.get("kind") != "url":
            job["progress"] = 0
        for k in ("stop_requested", "retry_at", "block_retries", "need_cookies"):
            job.pop(k, None)
    return job


def _start_over(job):
    """A finished job — redo it whole; the previous result is deleted after success."""
    many = job.get("kind") == "url" and (job.get("items_total") or 0) > 1
    if not job.get("replaces"):  # else the previous run did not finish: the very first result is the one to replace
        job["replaces"] = {
            "files": list(job.get("outputs") or []),
            "written": list(job.get("written_files") or []),
            "dir": job.get("output_dir") if many else None,
        }
    for k in ("transcript_done", "resume", "summary_outputs", "planned_outputs", "resumed", "summary_deferred"):
        job.pop(k, None)
    job.update(outputs=[], errors=[], items_done=0, progress=0)
    job["started"] = None  # a new run: the previous started is not its start (otherwise a crash
    # mid-run after a restart would take the old file for a finished result)
    if job.get("kind") == "url":  # new folder/names: previous results are not overwritten
        job.pop("output_dir", None)


def wake_waiter(job_id):
    """Release a request that waits for the result of the job (?wait=true)."""
    ev = JOB_EVENTS.pop(job_id, None)
    if ev:
        ev.set()
