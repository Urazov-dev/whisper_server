"""Job execution: transcribing a local file and a link (run_local_job, run_url_job) and retries.
Layer: service (job steps). Known mix: reads .md and writes result files itself (write_text, unlink).

Main: run_local_job (a file; resume after a failure, summary from a ready .md), run_url_job (a link:
file list, download, transcription, zip; resume state in job["resume"]; split into
_UrlRun with short methods), item_audio, with_retries/retry_pause/is_network_error, outputs_exist.
Depends on: app.jobs.store, app.config, app.render, app.audio, app.transcribe, app.sources.*, app.errors.
Easy to break: take load_audio and transcribe_audio as audio_mod.* / transcribe_mod.* (tests patch them
in those modules); item_audio, list_url_items, render, time, retry_pause — in THIS module; save_jobs and
job_summary — as store.*; the order of steps and save_resume after each file define resuming.
Batch with summaries (variant A): all files are transcribed first, then enter_summary_phase unloads Whisper and
starts the text model fully on the GPU; for local files the summary is deferred to the end of the queue
(summary_deferred), for a link — a second phase summarize_todo (resume["sum_todo"]).
"""
import logging
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path

import requests

import app.summary.llm as llm_mod
from app import audio as audio_mod, config, models, transcribe as transcribe_mod
from app.errors import JobStopped, YtBlocked, err_text
from app.formats import OUTPUT_FORMATS
from app.jobs import store
from app.jobs.store import JOBS_LOCK, _stop_check
from app.render import language_shares, main_language, now_iso, render
from app.sources import download as src_download
from app.sources.cloud import gdrive_audio, list_url_items, yadisk_audio
from app.sources.link_items import _part, _split_rel
from app.sources.youtube import decode_ytdlp

log = logging.getLogger("whisper")


def _paths_after(paths, since_iso):
    """All files exist and were written no earlier than since_iso — the interrupted run managed to save them."""
    try:
        since = datetime.fromisoformat(since_iso).timestamp() - 2
        paths = [Path(x) for x in paths]
        if paths and all(p.is_file() and p.stat().st_mtime >= since for p in paths):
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
    return any((out_dir / f"{stem}{OUTPUT_FORMATS[f]}").exists() for f in formats)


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
    if td and all(Path(x).is_file() for x in td.get("outputs", [])):
        md = next((x for x in td["outputs"] if x.endswith(".md")), None)
        if md:  # summary from the ready .md, without transcribing again and without a duplicate transcript
            if deferred:
                enter_summary_phase(job)
            job["summary_outputs"] = store.job_summary(job, Path(md).read_text(encoding="utf-8"),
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
                job["summary_outputs"] = store.job_summary(job, Path(md).read_text(encoding="utf-8"), Path(md).parent,
                                                     Path(md).stem, src.name)
            job.update(status="done", progress=100, outputs=done + (job.get("summary_outputs") or []), stage="")
            return
        for x in planned or []:  # partial files of the interrupted run — otherwise a duplicate with a suffix appears
            try:
                if Path(x).is_file() and _paths_after([x], prev_started):
                    Path(x).unlink()
            except OSError:
                pass
    audio = audio_mod.load_audio(src)
    segs, info = transcribe_mod.transcribe_audio(
        audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
        progress=lambda p: job.__setitem__("progress", p // 2 if job.get("summary") else p),
        label=f"job {job['id']} {src.name}",
        hotwords=job["hotwords"], batched=job.get("batched", False), should_stop=_stop_check(job),
    )
    out_dir = Path(job["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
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
        p.write_text(render(f, segs, info, meta), encoding="utf-8")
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
        job["summary_outputs"] = store.job_summary(job, render("md", segs, info, meta), out_dir, stem, src.name,
                                             detected=main_language(segs, info))
        outputs += job["summary_outputs"]
    job.update(status="done", progress=100, outputs=outputs, **res)


def item_audio(item):
    if item["kind"] == "gdrive":
        return gdrive_audio(item)
    if item["kind"] == "yadisk":
        return yadisk_audio(item)
    return decode_ytdlp(item["url"])


def _unique_path(p: Path):
    if not p.exists():
        return p
    return p.with_name(f"{p.stem}_{datetime.now():%H%M%S}{p.suffix}")


NETWORK_ERROR_RE = re.compile(
    r"timed? ?out|timeout|connection|connect|network|unreachable|reset by peer|broken pipe|"
    r"name resolution|getaddrinfo|resolve host|temporar|ssl|eof occurred|incomplete ?read|"
    r"i/o error|input/output error|http error 5\d\d|\b(429|500|502|503|504)\b|too many requests|"
    r"10054|10060|10061|10065|winerror 121", re.I)


def is_network_error(e):
    """Looks like a lost connection (worth retrying), not a permanent error (deleted video,
    unsupported link, no ffmpeg, too many files) — those do not wait 30+60+90 s."""
    if isinstance(e, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
        return True
    return bool(NETWORK_ERROR_RE.search(f"{type(e).__name__}: {e}"))


def retry_pause(job, delay):
    """Pause before a retry in 1 s steps: "Stop" does not wait for it to end."""
    left = delay
    while left > 0:
        if job.get("stop_requested"):
            raise JobStopped()
        step = min(1.0, left)
        time.sleep(step)
        left -= step
    if job.get("stop_requested"):
        raise JobStopped()


def with_retries(fn, job, what):
    """Lost connection: retry fn() up to URL_RETRIES times with a growing pause (30, 60, 90 s)."""
    for attempt in range(config.URL_RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= config.URL_RETRIES or isinstance(e, YtBlocked) or not is_network_error(e):
                raise
            delay = config.URL_RETRY_DELAY * (attempt + 1)
            log.warning("job %s: %s failed (%s), retry %d/%d in %.0fs", job["id"], what,
                        str(e)[:200], attempt + 1, config.URL_RETRIES, delay)
            job["stage"] = (f"нет связи? повтор {attempt + 1}/{config.URL_RETRIES} через {delay:.0f} с: {what}")
            retry_pause(job, delay)


def _item_key(it):
    return f"{it['rel']}|{it.get('url') or it.get('id') or it.get('path') or ''}"


class _UrlRun:
    """State of one run_url_job run. All mutable collections live here; save_resume
    puts a copy into job["resume"] (after each file); the job continues from it after a failure."""

    def __init__(self, job, items, title):
        self.job = job
        st = self.st = job.get("resume") or {}
        self.n, self.multi = len(items), len(items) > 1
        self.files_map, self.stems_map = dict(st.get("files", {})), dict(st.get("stems", {}))
        self.done_keys = set(st.get("done", []))
        self._drop_lost()
        job.update(title=title or items[0].get("title") or items[0]["rel"], items_total=self.n,
                   items_done=sum(_item_key(it) in self.done_keys for it in items), errors=[])
        self.root = self._open_root()
        self._load_written()
        self.total_dur, self.shares_acc = float(st.get("dur", 0.0)), dict(st.get("shares", {}))
        self.errors = []
        self.langs = {}  # language of the transcribed file — for the summary language (after a restart — from the .md)
        self.should_stop = _stop_check(job)
        # transcribed files that still need a summary (second phase); sum_pending — state of older versions
        self.todo = [k for k in st.get("sum_todo", []) if k in self.done_keys]
        if st.get("sum_pending") in self.done_keys and st["sum_pending"] not in self.todo:
            self.todo.append(st["sum_pending"])
        # batch with summaries: transcription is the first half of the progress, summaries the second. Only with the md format:
        # the second-phase summary reads the written .md (survives a stop and a service restart)
        self.two_phase = self.multi and bool(job.get("summary")) and "md" in job["formats"]

    def _drop_lost(self):
        lost = {k for k in self.done_keys if not all(Path(x).is_file() for x in self.files_map.get(k, []))}
        if lost:  # results were deleted between runs — transcribe these files again
            log.warning("URL job %s: %d finished item(s) lost their files, redoing", self.job["id"], len(lost))
            self.done_keys -= lost
            for k in lost:
                self.files_map.pop(k, None)
                self.stems_map.pop(k, None)

    def _open_root(self):
        job = self.job
        # continuing after a restart or after "Stop" → "Run again": the same results folder
        if job.get("output_dir") and (job.get("resumed") or job.get("reruns") or job.get("block_retries") or self.st):
            root = Path(job["output_dir"])
        else:
            day_dir = Path(config.INBOX_DIR) / datetime.now().strftime("%Y-%m-%d")
            root = _unique_path(day_dir / _part(job["title"])) if self.multi else day_dir
        root.mkdir(parents=True, exist_ok=True)
        job["output_dir"] = str(root)
        log.info("URL job %s: %d item(s) from %s%s", job["id"], self.n, job["path"],
                 f", {job['items_done']} already done" if job["items_done"] else "")
        return root

    def _load_written(self):
        st = self.st
        if self.files_map:
            self.written = [Path(x) for k in sorted(self.done_keys) for x in self.files_map.get(k, [])]
            self.used = {(self.stems_map[k][0], self.stems_map[k][1].lower())
                         for k in self.done_keys if k in self.stems_map}
        else:  # state without a per-item breakdown
            self.written = [Path(x) for x in st.get("written", []) if Path(x).is_file()]
            self.used = {(u[0], u[1].lower()) for u in st.get("used", [])}

    def save_resume(self):
        # a whole new object (not an in-place edit) — save_jobs serialises it without races
        self.job["resume"] = {"done": sorted(self.done_keys), "written": [str(x) for x in self.written],
                              "used": [list(u) for u in self.used], "files": dict(self.files_map),
                              "stems": dict(self.stems_map), "dur": self.total_dur,
                              "shares": dict(self.shares_acc), "sum_todo": list(self.todo)}
        store.save_jobs()

    def summarize_item(self, key, md_text, out_dir, stem, rel, i=0, detected=None):
        job, n = self.job, self.n
        # share of file i of n: the second half is the summary (in a batch — the second half of the whole job)
        base, span = (50 + i * 50 / n, 50 / n) if self.two_phase else ((i * 100 + 50) / n, 50 / n)
        sm = store.job_summary(job, md_text, out_dir, stem, rel, base=base, span=span, detected=detected)
        if self.multi and job.get("summary_error"):  # a summary error of one file goes to _errors.txt in the zip
            self.errors.append(f"{rel}: summary: {job.pop('summary_error')}")
            job["errors"] = list(self.errors)
        self.written.extend(Path(x) for x in sm)
        self.files_map[key] = list(self.files_map.get(key, [])) + list(sm)
        if not self.multi:
            job["summary_outputs"] = list(sm)
        self.todo.remove(key)
        self.save_resume()

    def summarize_todo(self, items):
        """Second phase: summaries of the transcribed files from the ready .md files. In a batch Whisper is
        unloaded before it and the text model goes fully on the GPU (variant A)."""
        if not self.todo:
            return
        if not self.job.get("summary"):
            self.todo.clear()
            self.save_resume()
            return
        if self.two_phase:
            enter_summary_phase(self.job)
        where = {_item_key(it): (i, it) for i, it in enumerate(items)}
        for key in list(self.todo):
            if self.should_stop():
                raise JobStopped()
            i, it = where.get(key, (None, None))
            md = next((x for x in self.files_map.get(key, []) if x.endswith(".md")
                       and not Path(x).name.startswith("summary_")), None)
            if it is None or not md:  # the file is no longer in the list or .md was not requested (the summary was done at once)
                self.todo.remove(key)
                self.save_resume()
                continue
            self.job["stage"] = f"делаю саммари: {it['rel']}"
            self.summarize_item(key, Path(md).read_text(encoding="utf-8"), Path(md).parent,
                                self.stems_map.get(key, ["", Path(md).stem])[1], it["rel"], i,
                                detected=self.langs.get(key))

    def download(self, it, dl_stage):
        job = self.job
        with JOBS_LOCK:  # retry after a lost connection: instead of "no connection? retry…"
            if job.get("stop_requested"):
                raise JobStopped()
            job["stage"] = dl_stage
        src_download._DL.job = job
        try:
            return item_audio(it)
        finally:
            src_download._DL.job = None

    def recognize(self, i, it, where, dl_stage):
        job, n = self.job, self.n
        audio = with_retries(lambda: self.download(it, dl_stage), job, where)
        job["stage"] = f"распознаю: {where}"
        return transcribe_mod.transcribe_audio(
            audio, job["model"], job["language"], job["task"], job["prompt"], job["vad_filter"],
            progress=lambda p, i=i: job.__setitem__(
                "progress", int((i * 100 + p) / n / 2) if self.two_phase
                else int((i * 100 + (p / 2 if job.get("summary") else p)) / n)),
            label=f"job {job['id']} {where}", hotwords=job["hotwords"],
            batched=job.get("batched", False), should_stop=self.should_stop)

    def _pick_stem(self, out_dir, rel_dir, stem):
        base_stem, k = stem, 2
        if self.multi:  # same names in one folder (a.mp4 and a.mkv, same-named playlist videos)
            while (rel_dir, stem.lower()) in self.used:
                stem, k = f"{base_stem} ({k})", k + 1
        elif outputs_exist(out_dir, stem, self.job["formats"]):
            stem = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
        self.used.add((rel_dir, stem.lower()))
        return stem

    def save_item(self, i, it, key, segs, info, rel_dir, stem):
        """Write the format files, mark the file done and (if needed) make the summary."""
        job = self.job
        out_dir = self.root / rel_dir if rel_dir else self.root
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = self._pick_stem(out_dir, rel_dir, stem)
        meta = {"model": job["model"], "task": job["task"], "source": it["rel"],
                "source_url": it.get("url"), "title": it.get("title"),
                "language_mode": "multi" if job["language"] == "multi" else None,
                "prompt_source": job["prompt_source"], "hotwords_source": job["hotwords_source"]}
        item_files = []
        for f in job["formats"]:
            p = out_dir / f"{stem}{OUTPUT_FORMATS[f]}"
            p.write_text(render(f, segs, info, meta), encoding="utf-8")
            self.written.append(p)
            item_files.append(str(p))
        self.files_map[key], self.stems_map[key] = item_files, [rel_dir, stem]
        self.total_dur += info.duration or 0
        for l, v in language_shares(segs).items():
            self.shares_acc[l] = self.shares_acc.get(l, 0) + v * (info.duration or 0)
        job["items_done"] += 1
        job["block_retries"] = 0
        job["interrupts"] = 0  # progress made: the count of interruptions in a row starts over
        self.done_keys.add(key)
        # the file transcript is saved before the summary: a stop or restart during the summary
        # will not force transcribing the file again (sum_todo — summary still needed, done after all files)
        if job.get("summary"):
            self.todo.append(key)
            self.langs[key] = main_language(segs, info)
        self.save_resume()
        if job.get("summary") and not self.two_phase:  # one file or no .md — summary at once, as before
            self.summarize_item(key, render("md", segs, info, meta), out_dir, stem, it["rel"], i,
                                detected=self.langs[key])

    def process_item(self, i, it):
        job, n = self.job, self.n
        key = _item_key(it)
        if key in self.done_keys:
            return
        if self.should_stop():
            raise JobStopped()
        rel_dir, stem = _split_rel(it["rel"])
        where = f"{i + 1}/{n} {it['rel']}" if self.multi else it["rel"]
        # post_live: the stream is over, but YouTube has not assembled the recording yet — it serves hundreds of small chunks
        slow = " недавнего стрима (медленно)" if it.get("live_status") == "post_live" else ""
        dl_stage = f"скачиваю звук{slow}: {where}"
        job.update(stage=dl_stage, progress=int(i * (50 if self.two_phase else 100) / n))
        try:
            segs, info = self.recognize(i, it, where, dl_stage)
            self.save_item(i, it, key, segs, info, rel_dir, stem)
        except JobStopped:
            raise
        except Exception as e:
            if self.should_stop():  # an error caused by the stop (aborted download) — not a file error
                raise JobStopped() from e
            if not self.multi or isinstance(e, YtBlocked):  # blocked: do not try the remaining videos
                raise
            log.exception("URL job %s: item failed: %s", job["id"], it["rel"])
            self.errors.append(f"{it['rel']}: {err_text(e)}")
            job["errors"] = list(self.errors)

    def finish(self):
        job, written, root = self.job, self.written, self.root
        if job["items_done"] == 0:
            raise RuntimeError("Ни один файл не распознан: " + "; ".join(self.errors[:3]))
        outputs = [str(p) for p in written]
        if self.multi:
            job["stage"] = "упаковываю zip"
            zpath = _unique_path(root.with_suffix(".zip"))
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                for p in written:
                    z.write(p, p.relative_to(root).as_posix())
                if self.errors:
                    z.writestr("_errors.txt", "\n".join(self.errors) + "\n")
            outputs = [str(zpath)]
            job["written_files"] = [str(p) for p in written]  # files in the folder — for ✕ "with files" and ↻
        tot = sum(self.shares_acc.values()) or 1
        shares = dict(sorted(((l, v / tot) for l, v in self.shares_acc.items()), key=lambda x: -x[1]))
        job.update(status="done", progress=100, outputs=outputs, stage="", errors=self.errors,
                   language=next(iter(shares), None), languages={l: round(v, 3) for l, v in shares.items()},
                   duration=round(self.total_dur, 1))


def run_url_job(job):
    """Resume state lives in job["resume"] (saved to STATE_FILE after each file):
    after a restart finished files of a folder/playlist are not transcribed again, failed ones are retried."""
    job.update(status="running", started=now_iso(), stage="получаю список файлов по ссылке")
    title, items = with_retries(lambda: list_url_items(job["path"]), job, "список файлов")
    if not items:
        raise RuntimeError("По ссылке не найдено аудио или видео")
    run = _UrlRun(job, items, title)
    for i, it in enumerate(items):
        run.process_item(i, it)
    run.summarize_todo(items)
    run.finish()
