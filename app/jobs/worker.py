"""Queue and worker: background threads, queueing jobs, stop, rerun, delete.
Layer: service (queue rules); start() starts the threads, called only by the entry point and the test facade.
Main: job_worker (runs runners.run_local_job / url_job.run_url_job / md_summary.run_md_job, handles JobStopped,
YtBlocked, errors), retry_loop + release_blocked, enqueue_job/enqueue_url_job, stop/stop_all/rerun/delete, start().
Depends on: app.jobs.{store,transitions,runners,url_job,md_summary}, app.transcription.models,
app.summary.{llm,summarize}, app.results.result_files, app.clock.timestamps, app.config, app.errors.job_errors.
Easy to break: threads start ONCE; run_*_job are patched by tests (call them through modules);
the worker reads store.JOB_QUEUE once, at its start; unload_llm_async and time — in this module;
a job is taken, stopped, requeued and removed only through app.jobs.transitions.
"""

import logging
import threading
import time
import uuid
from pathlib import Path

import app.summary.llm as llm_mod
from app import config
from app.clock.timestamps import now_iso
from app.errors.job_errors import JobNotFound, JobStateConflict, JobStopped, YtBlocked  # noqa: F401  (api.py: worker.JobNotFound)
from app.jobs import md_summary, runners, store, transitions, url_job
from app.results import result_files
from app.summary.summarize import summary_prompt_lang, summary_target
from app.transcription import models

log = logging.getLogger("whisper")


def unload_llm_async():
    """Unload the text model in the background (stop-llama.ps1 takes a few seconds)."""

    def run():
        try:
            llm_mod.llm.unload_if_idle()
        except Exception:
            log.exception("LLM unload failed")

    threading.Thread(target=run, daemon=True).start()


def drop_replaced(job):
    """A rerun of a finished job succeeded: delete the previous result (except files
    the new run wrote under the same names)."""
    old = job.pop("replaces", None)
    if not old:
        return
    keep = {str(Path(x).resolve()).lower() for x in (job.get("outputs") or []) + (job.get("written_files") or [])}
    for x in (old.get("files") or []) + (old.get("written") or []):
        try:
            if str(Path(x).resolve()).lower() not in keep:
                result_files.remove_file(x)
        except OSError:
            log.warning("job %s: cannot remove old result %s", job["id"], x)
    d = old.get("dir")
    if d and str(Path(d).resolve()).lower() != str(Path(job.get("output_dir") or "").resolve()).lower():
        result_files.prune_empty_dirs(d, config.INBOX_DIR)
    log.info("job %s: previous result replaced", job["id"])


def job_worker(q=None):
    """q — own queue (tests); by default the shared store.JOB_QUEUE, read once: a test that replaces it for a while
    must not leave the shared worker waiting on the replacement."""
    if q is None:
        q = store.JOB_QUEUE
    while True:
        job_id = q.get()
        job = transitions.take(job_id)
        if job is None:
            continue
        store.save_jobs()
        stopped = deferred = False
        try:
            stopped, deferred = _run_job(job_id, job)
        finally:
            _finish_job(job_id, job, stopped, deferred)


def _run_job(job_id, job):
    """Run the job by its kind and turn its end into a status. Returns (stopped, deferred)."""
    try:
        run = {"url": url_job.run_url_job, "md": md_summary.run_md_job}.get(job.get("kind"), runners.run_local_job)
        run(job)
        # batch: transcript ready, summary after the other files are transcribed (end of the queue)
        deferred = job["status"] == "queued" and bool(job.get("summary_deferred"))
        if not deferred:
            drop_replaced(job)
        return False, deferred
    except JobStopped:
        transitions.mark_stopped(job)
        log.info("Job %s stopped by user at %s%%", job_id, job.get("progress"))
        return True, False
    except YtBlocked as e:
        stopped = transitions.block(job, e)
        log.warning("Job %s: %s (%s)", job_id, e, job.get("stage") or job["status"])
        return stopped, False
    except Exception as e:
        log.exception("Job %s failed", job_id)
        transitions.mark_failed(job, e)
        return False, False


def _finish_job(job_id, job, stopped, deferred):
    """After a run: final fields, a pending delete, saving, freeing VRAM, requeue of a deferred summary
    or the "done" event for a caller waiting for the result."""
    unload, pdel = transitions.finish(job_id, job, stopped)
    if pdel is not None and pdel.get("files"):
        store.delete_job_files(job)
    store.save_jobs()
    if unload:  # a stop frees VRAM at once: both Whisper and the text model
        models.manager.unload()
        unload_llm_async()
    elif job.get("summary") and not _more_summary_jobs():
        unload_llm_async()  # a file or a batch with summaries is done — the text model is no longer needed
    if not unload and config.UNLOAD_AFTER_QUEUE and not store.work_left():
        try:
            models.manager.unload()  # the GPU is shared with the text model; a request being served keeps its model
        except Exception:
            log.exception("Whisper was not unloaded after the queue")  # the worker and a waiting caller go on
    if deferred and pdel is None:
        store.JOB_QUEUE.put(job_id)  # a caller waiting for the result (wait) gets it after the summary
    else:
        transitions.wake_waiter(job_id)


def release_blocked(pred):
    """Requeue jobs deferred by a YouTube block for which pred(job) is true."""
    ids = transitions.release_blocked(pred)
    for i in ids:
        store.JOB_QUEUE.put(i)
    if ids:
        store.save_jobs()
    return ids


def retry_loop():
    while True:
        time.sleep(5)
        try:
            release_blocked(lambda j: j["retry_at"] <= time.time())
        except Exception:
            log.exception("retry_loop")


def _more_summary_jobs():
    return store.summary_jobs_queued()


def enqueue_job(
    f,
    out_dir,
    model,
    formats,
    language,
    task,
    prompt,
    prompt_src,
    hotwords,
    hot_src,
    vad_filter=True,
    overwrite=False,
    source="local",
    batched=False,
    summary=False,
    summary_lang="auto",
):
    job = {
        "id": uuid.uuid4().hex[:8],
        "path": str(f),
        "status": "queued",
        "progress": 0,
        "model": model,
        "language": language,
        "task": task,
        "prompt": prompt,
        "prompt_source": prompt_src,
        "hotwords": hotwords,
        "hotwords_source": hot_src,
        "vad_filter": vad_filter,
        "formats": formats,
        "output_dir": str(out_dir),
        "overwrite": overwrite,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": now_iso(),
        "started": None,
        "finished": None,
        "source": source,
        "batched": bool(batched),
        "resumed": 0,
        "summary": bool(summary),
        "summary_lang": summary_prompt_lang(summary_target(summary_lang)),
        "summary_outputs": [],
        "summary_target": summary_target(summary_lang),
    }
    ev = store.add_job(job)
    log.info("Queued job %s: %s", job["id"], job["path"])
    return job, ev


def enqueue_url_job(
    url,
    model,
    formats,
    language,
    task,
    prompt,
    hotwords,
    vad_filter=True,
    batched=False,
    summary=False,
    summary_lang="auto",
):
    job = {
        "id": uuid.uuid4().hex[:8],
        "kind": "url",
        "path": url,
        "title": None,
        "status": "queued",
        "progress": 0,
        "stage": "",
        "items_total": None,
        "items_done": 0,
        "errors": [],
        "model": model,
        "language": language,
        "task": task,
        "prompt": prompt,
        "prompt_source": "request" if prompt else None,
        "hotwords": hotwords,
        "hotwords_source": "request" if hotwords else None,
        "vad_filter": vad_filter,
        "formats": formats,
        "output_dir": None,
        "overwrite": False,
        "outputs": [],
        "duration": None,
        "error": None,
        "created": now_iso(),
        "started": None,
        "finished": None,
        "source": "url",
        "batched": bool(batched),
        "resumed": 0,
        "summary": bool(summary),
        "summary_lang": summary_prompt_lang(summary_target(summary_lang)),
        "summary_outputs": [],
        "summary_target": summary_target(summary_lang),
    }
    ev = store.add_job(job)
    log.info("Queued URL job %s: %s", job["id"], url)
    return job, ev


def delete(job_id, files=False):
    """Removes a job from the list. Queued — taken off (the worker skips it). Running — stopped
    and removed after the stop (response "pending": true). files=true — also delete result files
    (the source is never touched); without it the files stay on disk."""
    job, was = transitions.request_delete(job_id, files)
    if was == "running":
        store.save_jobs()
        log.info("Job %s: stop + remove requested (files=%s)", job_id, files)
        return {"ok": True, "removed": job_id, "was": was, "pending": True}
    deleted = store.delete_job_files(job) if files else 0  # files first, then the job record
    store.save_jobs()
    transitions.wake_waiter(job_id)
    log.info("Job %s removed from the list (%s)", job_id, was)
    return {"ok": True, "removed": job_id, "was": was, "deleted": deleted}


def stop(job_id):
    """Stop a job: queued — at once, running — after the current segment (usually seconds),
    then the model is unloaded from VRAM. The job can be started again: POST /v1/jobs/{id}/rerun
    (a folder link continues with the next unfinished file, the current file starts over)."""
    job, was = transitions.request_stop(job_id)
    store.save_jobs()
    if was == "queued":
        transitions.wake_waiter(job_id)
        running = any(j["status"] == "running" for j in store.jobs_snapshot())
        # the last deferred batch summary was removed: the text model (fully on GPU) is no longer needed
        if job.get("summary_deferred") and not running and not _more_summary_jobs():
            unload_llm_async()
    log.info("Job %s: stop requested (%s)", job_id, was)
    return {"ok": True, "id": job_id, "was": was}


def stop_all():
    """ "Stop all": queued jobs go to stopped at once (the next job will not load the model again),
    the running one after the current segment, then the model is unloaded. If nothing ran — unload at once."""
    stopped, running = transitions.request_stop_all()
    store.save_jobs()
    for j in stopped:
        transitions.wake_waiter(j["id"])
    unloaded = [] if running else models.manager.unload()  # the running job unloads the model itself when it stops
    if not running:
        unload_llm_async()
    log.info("Stop all: %d queued stopped, %d running stopping, unloaded %s", len(stopped), len(running), unloaded)
    return {
        "ok": True,
        "stopped": [j["id"] for j in stopped],
        "stopping": [j["id"] for j in running],
        "unloaded": unloaded,
    }


def rerun(job_id):
    """Queue a stopped or failed job again (at the end of the queue)."""
    job = transitions.requeue(job_id)
    store.JOB_QUEUE.put(job_id)
    store.save_jobs()
    log.info("Job %s re-queued by user", job_id)
    return job


_started = False


def start():
    """Background threads: the queue worker and retry_loop. Called by whisper_server.main() (and the test facade); a second call does nothing."""
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=job_worker, daemon=True).start()
    threading.Thread(target=retry_loop, daemon=True).start()
