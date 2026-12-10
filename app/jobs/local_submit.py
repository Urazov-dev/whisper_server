"""Queueing local files: a file or a folder on the server disk becomes one job per audio/video file.
Layer: service (which files, where results go, what to skip, which hints); file system reads go through
app.files.local_files, results-exist checks through runners.outputs_exist.

Main: submit_local(src, ...) -> (jobs, events, skipped); NoAudioFiles — a folder without audio/video files.
Rules: a folder skips files that already have results unless skip_existing=False or overwrite; output_dir mirrors the
folder structure below src; prompt / hotwords from the request win over hint files (source "request").
Depends on: app.files.local_files, app.jobs.worker (enqueue_job), app.jobs.runners (outputs_exist), app.jobs.store
(prune_jobs), app.config (AUDIO_EXTS, PROMPT_FILE, HOTWORDS_FILE as config.X).
Easy to break: check_allowed_path stays in the transport and must run before this; the skip default differs for a
file (False) and a folder (True).
"""
import logging
from pathlib import Path

from app import config
from app.files import local_files
from app.jobs import runners, store, worker

log = logging.getLogger("whisper")


class NoAudioFiles(LookupError):
    pass


def submit_local(src, *, output_dir, recursive, skip_existing, overwrite, formats, model, language, task,
                 prompt, hotwords, vad_filter, batched, summary, summary_lang):
    src = Path(src)
    if local_files.path_kind(src) == "dir":
        files = local_files.audio_files(src, recursive, config.AUDIO_EXTS)
        if not files:
            raise NoAudioFiles(f"No audio/video files in folder: {src}")
        base = src.resolve()
    else:
        files, base = [src], None
    skip = (base is not None) if skip_existing is None else skip_existing
    if overwrite:
        skip = False

    jobs, skipped, events = [], [], []
    for f in files:
        f = f.resolve()
        if output_dir:
            out_dir = Path(output_dir) / (f.parent.relative_to(base) if base else "")
        else:
            out_dir = f.parent
        if skip and runners.outputs_exist(out_dir, f.stem, formats):
            skipped.append(str(f))
            continue
        p, p_src = (prompt, "request") if prompt else local_files.find_hint(f.parent, base, config.PROMPT_FILE)
        h, h_src = (hotwords, "request") if hotwords else local_files.find_hint(f.parent, base, config.HOTWORDS_FILE)
        job, ev = worker.enqueue_job(f, out_dir, model, formats, language, task, p, p_src,
                                     h, h_src, vad_filter, overwrite, batched=batched,
                                     summary=summary, summary_lang=summary_lang)
        jobs.append(job)
        events.append(ev)
    store.prune_jobs()
    if skipped:
        log.info("Skipped %d file(s) with existing results", len(skipped))
    return jobs, events, skipped
