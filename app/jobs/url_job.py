"""Link job execution: a video, playlist or cloud folder -> download, transcription, files, zip; resume after a failure.
Layer: service (job steps); result files and the zip go through app.results.result_files.
Main: run_url_job (file list with retries, then _UrlRun), _UrlRun (one run; resume state in job["resume"], saved
after each file), item_audio (picks the source adapter). Batch summaries after all files (variant A, sum_todo).
Depends on: app.jobs.{store,summary_step,runners,retries}, app.sources.*, app.names.safe_names, app.transcription.transcribe,
app.results.*, app.clock.timestamps, app.config, app.errors.job_errors.
Easy to break: tests patch item_audio, list_url_items, render, _UrlRun, run_url_job HERE and enter_summary_phase /
outputs_exist in runners; the order of steps and save_resume after each file define resuming.
"""

import logging
from datetime import datetime
from pathlib import Path

from app import config
from app.clock.timestamps import now_iso
from app.errors.job_errors import JobStopped, YtBlocked, err_text
from app.jobs import runners, store, summary_step
from app.jobs.retries import with_retries
from app.jobs.store import JOBS_LOCK, stop_check
from app.names.safe_names import name_part
from app.results import result_files
from app.results.formats import OUTPUT_FORMATS
from app.results.render import language_shares, main_language, render
from app.sources import download as src_download
from app.sources.cloud import gdrive_audio, list_url_items, yadisk_audio
from app.sources.link_items import split_rel
from app.sources.youtube import decode_ytdlp
from app.transcription import transcribe as transcribe_mod

log = logging.getLogger("whisper")


def item_audio(item):
    if item["kind"] == "gdrive":
        return gdrive_audio(item)
    if item["kind"] == "yadisk":
        return yadisk_audio(item)
    return decode_ytdlp(item["url"])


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
        job.update(
            title=title or items[0].get("title") or items[0]["rel"],
            items_total=self.n,
            items_done=sum(_item_key(it) in self.done_keys for it in items),
            errors=[],
        )
        self.root = self._open_root()
        self._load_written()
        self.total_dur, self.shares_acc = float(st.get("dur", 0.0)), dict(st.get("shares", {}))
        self.errors = []
        self.langs = {}  # language of the transcribed file — for the summary language (after a restart — from the .md)
        self.should_stop = stop_check(job)
        # transcribed files that still need a summary (second phase); sum_pending — state of older versions
        self.todo = [k for k in st.get("sum_todo", []) if k in self.done_keys]
        if st.get("sum_pending") in self.done_keys and st["sum_pending"] not in self.todo:
            self.todo.append(st["sum_pending"])
        # batch with summaries: transcription is the first half of the progress, summaries the second. Only with the md format:
        # the second-phase summary reads the written .md (survives a stop and a service restart)
        self.two_phase = self.multi and bool(job.get("summary")) and "md" in job["formats"]

    def _drop_lost(self):
        lost = {k for k in self.done_keys if not result_files.all_files(self.files_map.get(k, []))}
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
            root = result_files.unique_path(day_dir / name_part(job["title"])) if self.multi else day_dir
        result_files.ensure_dir(root)
        job["output_dir"] = str(root)
        log.info(
            "URL job %s: %d item(s) from %s%s",
            job["id"],
            self.n,
            job["path"],
            f", {job['items_done']} already done" if job["items_done"] else "",
        )
        return root

    def _load_written(self):
        st = self.st
        if self.files_map:
            self.written = [Path(x) for k in sorted(self.done_keys) for x in self.files_map.get(k, [])]
            self.used = {
                (self.stems_map[k][0], self.stems_map[k][1].lower()) for k in self.done_keys if k in self.stems_map
            }
        else:  # state without a per-item breakdown
            self.written = [Path(x) for x in st.get("written", []) if result_files.is_file(x)]
            self.used = {(u[0], u[1].lower()) for u in st.get("used", [])}

    def save_resume(self):
        # a whole new object (not an in-place edit) — save_jobs serialises it without races
        self.job["resume"] = {
            "done": sorted(self.done_keys),
            "written": [str(x) for x in self.written],
            "used": [list(u) for u in self.used],
            "files": dict(self.files_map),
            "stems": dict(self.stems_map),
            "dur": self.total_dur,
            "shares": dict(self.shares_acc),
            "sum_todo": list(self.todo),
        }
        store.save_jobs()

    def summarize_item(self, key, md_text, out_dir, stem, rel, i=0, detected=None):
        job, n = self.job, self.n
        # share of file i of n: the second half is the summary (in a batch — the second half of the whole job)
        base, span = (50 + i * 50 / n, 50 / n) if self.two_phase else ((i * 100 + 50) / n, 50 / n)
        sm = summary_step.job_summary(job, md_text, out_dir, stem, rel, base=base, span=span, detected=detected)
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
            runners.enter_summary_phase(self.job)
        where = {_item_key(it): (i, it) for i, it in enumerate(items)}
        for key in list(self.todo):
            if self.should_stop():
                raise JobStopped()
            i, it = where.get(key, (None, None))
            md = next(
                (
                    x
                    for x in self.files_map.get(key, [])
                    if x.endswith(".md") and not Path(x).name.startswith("summary_")
                ),
                None,
            )
            if (
                it is None or not md
            ):  # the file is no longer in the list or .md was not requested (the summary was done at once)
                self.todo.remove(key)
                self.save_resume()
                continue
            self.job["stage"] = f"делаю саммари: {it['rel']}"
            self.summarize_item(
                key,
                result_files.read_text(md),
                Path(md).parent,
                self.stems_map.get(key, ["", Path(md).stem])[1],
                it["rel"],
                i,
                detected=self.langs.get(key),
            )

    def download(self, it, dl_stage):
        job = self.job
        with JOBS_LOCK:  # retry after a lost connection: instead of "no connection? retry…"
            if job.get("stop_requested"):
                raise JobStopped()
            job["stage"] = dl_stage
        with src_download.for_job(job, JOBS_LOCK):  # "Stop" kills this download at once (download.killable)
            return item_audio(it)

    def recognize(self, i, it, where, dl_stage):
        job, n = self.job, self.n
        audio = with_retries(lambda: self.download(it, dl_stage), job, where)
        job["stage"] = f"распознаю: {where}"
        return transcribe_mod.transcribe_audio(
            audio,
            job["model"],
            job["language"],
            job["task"],
            job["prompt"],
            job["vad_filter"],
            progress=lambda p, i=i: job.__setitem__(
                "progress",
                int((i * 100 + p) / n / 2)
                if self.two_phase
                else int((i * 100 + (p / 2 if job.get("summary") else p)) / n),
            ),
            label=f"job {job['id']} {where}",
            hotwords=job["hotwords"],
            batched=job.get("batched", False),
            should_stop=self.should_stop,
        )

    def _pick_stem(self, out_dir, rel_dir, stem):
        base_stem, k = stem, 2
        if self.multi:  # same names in one folder (a.mp4 and a.mkv, same-named playlist videos)
            while (rel_dir, stem.lower()) in self.used:
                stem, k = f"{base_stem} ({k})", k + 1
        elif runners.outputs_exist(out_dir, stem, self.job["formats"]):
            stem = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
        self.used.add((rel_dir, stem.lower()))
        return stem

    def save_item(self, i, it, key, segs, info, rel_dir, stem):
        """Write the format files, mark the file done and (if needed) make the summary."""
        job = self.job
        out_dir = self.root / rel_dir if rel_dir else self.root
        result_files.ensure_dir(out_dir)
        stem = self._pick_stem(out_dir, rel_dir, stem)
        meta = {
            "model": job["model"],
            "task": job["task"],
            "source": it["rel"],
            "source_url": it.get("url"),
            "title": it.get("title"),
            "language_mode": "multi" if job["language"] == "multi" else None,
            "prompt_source": job["prompt_source"],
            "hotwords_source": job["hotwords_source"],
        }
        item_files = []
        for f in job["formats"]:
            p = out_dir / f"{stem}{OUTPUT_FORMATS[f]}"
            result_files.write_text(p, render(f, segs, info, meta))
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
            self.summarize_item(
                key, render("md", segs, info, meta), out_dir, stem, it["rel"], i, detected=self.langs[key]
            )

    def process_item(self, i, it):
        job, n = self.job, self.n
        key = _item_key(it)
        if key in self.done_keys:
            return
        if self.should_stop():
            raise JobStopped()
        rel_dir, stem = split_rel(it["rel"])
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
            zpath = result_files.unique_path(root.with_suffix(".zip"))
            extra = {"_errors.txt": "\n".join(self.errors) + "\n"} if self.errors else None
            result_files.write_zip(zpath, root, written, extra)
            outputs = [str(zpath)]
            job["written_files"] = [str(p) for p in written]  # files in the folder — for ✕ "with files" and ↻
        tot = sum(self.shares_acc.values()) or 1
        shares = dict(sorted(((l, v / tot) for l, v in self.shares_acc.items()), key=lambda x: -x[1]))
        job.update(
            status="done",
            progress=100,
            outputs=outputs,
            stage="",
            errors=self.errors,
            language=next(iter(shares), None),
            languages={l: round(v, 3) for l, v in shares.items()},
            duration=round(self.total_dur, 1),
        )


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
