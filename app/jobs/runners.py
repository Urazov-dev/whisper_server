"""Local job execution: transcribing a file on the server disk, and the shared batch-summary switch.
Layer: service (job steps); result files are read, written and deleted through app.results.result_files.

Main: run_local_job (a file; resume after a failure, summary from a ready .md), enter_summary_phase (variant A:
unload Whisper, put the text model fully on the GPU; also used by url_job and md_summary), outputs_exist
(also used by app.api and url_job), _paths_after / _outputs_after (files written by an interrupted run).
Link jobs live in app.jobs.url_job, network retries in app.jobs.retries.
Depends on: app.jobs.store, app.jobs.summary_step, app.clock.timestamps, app.results.result_files, app.config, app.results.render, app.transcription.audio, app.transcription.transcribe, app.transcription.models, app.summary.llm.
Easy to break: take load_audio and transcribe_audio as audio_mod.* / transcribe_mod.* (tests patch them
in those modules); save_jobs as store.*, job_summary as summary_step.*; tests patch run_local_job and enter_summary_phase HERE.
For local files in a batch the summary is deferred to the end of the queue (summary_deferred).
"""
import logging
from datetime import datetime
from pathlib import Path

import app.summary.llm as llm_mod
from app.transcription import audio as audio_mod, models, transcribe as transcribe_mod
from app.results import result_files
from app.errors.job_errors import JobStopped
from app.results.formats import OUTPUT_FORMATS
from app.jobs import store, summary_step
from app.jobs.store import JOBS_LOCK, stop_check
from app.clock.timestamps import now_iso
from app.results.render import language_shares, main_language, render

log = logging.getLogger("whisper")


def _paths_after(paths, since_iso):
    """All files exist and were written no earlier than since_iso — the interrupted run managed to save them."""
    try:
        since = datetime.fromisoformat(since_iso).timestamp() - 2
        paths = [Path(x) for x in paths]
        if result_files.written_since(paths, since):
            return [str(x) for x in paths]
    except (TypeError, ValueError, OSError):
        pass
    return None


def _outputs_after(out_dir, stem, formats, since_iso):
    try:
        paths = [out_dir / f"{stem}{OUTPUT_FORMATS[f]}" for f in formats]
    except (TypeError, KeyError):
        return None
    return _paths_after(paths, since_iso)


def outputs_exist(out_dir, stem, formats):
    return any(result_files.exists(out_dir / f"{stem}{OUTPUT_FORMATS[f]}") for f in formats)


def enter_summary_phase(job):
    """Batch (variant A): all files transcribed — unload Whisper and start the text model fully
    on the GPU. If that fails (port taken by another profile etc.), the summary itself reports why."""
    job["stage"] = "готовлю саммари пачки"
    models.manager.unload()
    # Whisper is still busy (a synchronous /v1/audio/transcriptions request) — the whole model will not fit on the GPU
    full = not any(s.get("loaded") for s in models.manager.status().values())
    try:
        llm_mod.llm.ensure(full_gpu=full)
    except Exception as e:
        log.warning("job %s: cannot start text model for batch summaries: %s", job["id"], str(e)[:300])


def run_local_job(job):
    prev_started = job.get("started") if job.get("resumed") else None
    job.update(status="running", started=now_iso())
    src = Path(job["path"])
    td = job.get("transcript_done")  # transcript written, summary interrupted (stop, restart)
    deferred = job.pop("summary_deferred", None)  # batch summary: deferred until all transcriptions are done
    reuse_stem = None
    if td and result_files.all_files(td.get("outputs", [])):
        md = next((x for x in td["outputs"] if x.endswith(".md")), None)
        if md:  # summary from the ready .md, without transcribing again and without a duplicate transcript
            if deferred:
                enter_summary_phase(job)
            job["summary_outputs"] = summary_step.job_summary(job, result_files.read_text(md),
                                                              Path(md).parent, td["stem"], src.name,
                                                              detected=td.get("summary_lang") or (td.get("info") or {}).get("language"))
            job.update(status="done", progress=100, outputs=td["outputs"] + job["summary_outputs"],
                       stage="", **td.get("info", {}))
            return
        reuse_stem = td["stem"]  # .md was not requested — transcribe again into the same files
    elif prev_started:
        planned = job.get("planned_outputs")
        done = (_paths_after(planned, prev_started) if planned
                else _outputs_after(Path(job["output_dir"]), src.stem, job["formats"], prev_started))
        if done:  # the failure happened between writing the files and marking "done"
            md = next((x for x in done if x.endswith(".md")), None)
            if job.get("summary") and not job.get("summary_outputs") and md:  # the summary did not get done
                job["summary_outputs"] = summary_step.job_summary(job, result_files.read_text(md), Path(md).parent,
                                                                  Path(md).stem, src.name)
            job.update(status="done", progress=100, outputs=done + (job.get("summary_outputs") or []), stage="")
            return
        for x in planned or []:  # partial files of the interrupted run — otherwise a duplicate with a suffix appears
            try:
                if _paths_after([x], prev_started):
                    result_files.remove_file(x)
            except OSError:
                pass
    audio = audio_mod.load_audio(src)
    segs, info = transcribe_mod.transcribe_audio(
        audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
        progress=lambda p: job.__setitem__("progress", p // 2 if job.get("summary") else p),
        label=f"job {job['id']} {src.name}",
        hotwords=job["hotwords"], batched=job.get("batched", False), should_stop=stop_check(job),
    )
    out_dir = Path(job["output_dir"])
    result_files.ensure_dir(out_dir)
    stem = reuse_stem or src.stem
    if not reuse_stem and not job["overwrite"] and outputs_exist(out_dir, stem, job["formats"]):
        stem = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
    meta = {"model": job["model"], "task": job["task"], "source": str(src),
            "language_mode": "multi" if job["language"] == "multi" else None,
            "prompt_source": job["prompt_source"], "hotwords_source": job["hotwords_source"]}
    paths = [out_dir / f"{stem}{OUTPUT_FORMATS[f]}" for f in job["formats"]]
    job["planned_outputs"] = [str(x) for x in paths]  # names may carry a date suffix —
    store.save_jobs()                                        # after a failure the resume finds exactly them
    outputs = []
    for f, p in zip(job["formats"], paths):
        result_files.write_text(p, render(f, segs, info, meta))
        outputs.append(str(p))
    shares = language_shares(segs)
    res = dict(language=next(iter(shares), info.language),
               languages={l: round(v, 3) for l, v in shares.items()}, duration=round(info.duration, 1))
    if job.get("summary"):
        # transcript ready: if the summary is interrupted, "Run again" / a restart only redo the summary
        job["transcript_done"] = {"outputs": list(outputs), "stem": stem, "info": res,
                                  "summary_lang": main_language(segs, info)}
        if "md" in job["formats"] and store.summary_jobs_queued(exclude=job["id"]):
            # batch: the summary comes after the other files are transcribed, when Whisper can be unloaded
            # (from the written .md; without .md there is nothing to defer — summary at once, as before)
            with JOBS_LOCK:
                stop = bool(job.get("stop_requested"))
                if not stop:
                    job.update(status="queued", summary_deferred=True, progress=50, outputs=list(outputs),
                               stage="расшифровка готова, саммари — после остальных файлов", **res)
            if stop:
                raise JobStopped()
            store.save_jobs()
            return
        store.save_jobs()
        job["summary_outputs"] = summary_step.job_summary(job, render("md", segs, info, meta), out_dir, stem, src.name,
                                                          detected=main_language(segs, info))
        outputs += job["summary_outputs"]
    job.update(status="done", progress=100, outputs=outputs, **res)
