"""Очередь и воркер: фоновые потоки, постановка задач, остановка, повторный запуск, удаление.

Главное: job_worker (берёт задачу из store.JOB_QUEUE, вызывает runners.run_*_job, разбирает JobStopped/
YtBlocked/ошибки), retry_loop + release_blocked (отложенные из-за блокировки YouTube), enqueue_job/
enqueue_url_job, stop/stop_all/rerun/delete (логика эндпоинтов; api.py лишь проверяет ключ), start().
Зависимости: app.jobs.store, app.jobs.runners, app.models, app.summary.llm, app.config, app.errors.
Легко сломать: потоки стартуют ОДИН раз через start() (его зовёт whisper_server при импорте); run_*_job
вызывать как runners.run_*_job, очередь — как store.JOB_QUEUE (тесты подменяют их); unload_llm_async и time —
в этом модуле; замок JOBS_LOCK берётся при взятии задачи и в stop/delete: не вызывать save_jobs под ним.
"""
import logging
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException

import app.summary.llm as llm_mod
from app import config, models
from app.errors import JobStopped, YtBlocked, err_text
from app.jobs import runners, store
from app.jobs.store import JOB_EVENTS, JOBS, JOBS_LOCK
from app.render import now_iso
from app.summary.summarize import _summary_lang

log = logging.getLogger("whisper")


def unload_llm_async():
    """Выгрузка текстовой модели в фоне (stop-llama.ps1 — несколько секунд)."""
    def run():
        try:
            llm_mod.llm.unload_if_idle()
        except Exception:
            log.exception("LLM unload failed")
    threading.Thread(target=run, daemon=True).start()


def drop_replaced(job):
    """Перезапуск готовой задачи закончился успешно: удалить прежний результат (кроме файлов,
    которые новый прогон записал под теми же именами)."""
    old = job.pop("replaces", None)
    if not old:
        return
    keep = {str(Path(x).resolve()).lower() for x in (job.get("outputs") or []) + (job.get("written_files") or [])}
    for x in (old.get("files") or []) + (old.get("written") or []):
        try:
            if str(Path(x).resolve()).lower() not in keep and Path(x).is_file():
                Path(x).unlink()
        except OSError:
            log.warning("job %s: cannot remove old result %s", job["id"], x)
    d = old.get("dir")
    if d and str(Path(d).resolve()).lower() != str(Path(job.get("output_dir") or "").resolve()).lower():
        store.prune_empty_dirs(d)
    log.info("job %s: previous result replaced", job["id"])


def job_worker(q=None):
    """q — своя очередь (тесты); по умолчанию общая store.JOB_QUEUE."""
    while True:
        job_id = (q if q is not None else store.JOB_QUEUE).get()
        with JOBS_LOCK:  # под замком: DELETE /v1/jobs не должен снять задачу, которую воркер уже взял
            job = JOBS.get(job_id)
            # снята из очереди, остановлена в очереди или устаревшая запись (задачу уже перезапускали)
            if job is None or job["status"] != "queued":
                continue
            if (job.get("retry_at") or 0) > time.time():  # ждёт снятия блокировки YouTube: поставит retry_loop
                continue
            job.pop("retry_at", None)
            job["status"] = "running"
            job.pop("stop_requested", None)
        store.save_jobs()
        stopped = deferred = False
        try:
            (runners.run_url_job if job.get("kind") == "url" else runners.run_local_job)(job)
            # пачка: расшифровка готова, саммари — после распознавания остальных файлов (в конец очереди)
            deferred = job["status"] == "queued" and bool(job.get("summary_deferred"))
            if not deferred:
                drop_replaced(job)
        except JobStopped:
            stopped = True
            with JOBS_LOCK:
                job.update(status="stopped", stage="")
            log.info("Job %s stopped by user at %s%%", job_id, job.get("progress"))
        except YtBlocked as e:
            with JOBS_LOCK:
                n = job.get("block_retries") or 0
                if job.get("stop_requested"):
                    stopped = True
                    job.update(status="stopped", stage="")
                elif n >= len(config.YT_BLOCK_DELAYS):
                    job.update(status="error", error=err_text(e), stage="")
                else:  # обратно в очередь с отсрочкой: остальные задачи идут дальше
                    at = time.time() + config.YT_BLOCK_DELAYS[n]
                    job.update(status="queued", retry_at=at, block_retries=n + 1,
                               need_cookies=e.need_cookies,
                               stage=f"{e} — повтор в {datetime.fromtimestamp(at):%H:%M}")
            log.warning("Job %s: %s (%s)", job_id, e, job.get("stage") or job["status"])
        except Exception as e:
            log.exception("Job %s failed", job_id)
            with JOBS_LOCK:
                job.update(status="error", error=err_text(e))
        finally:
            with JOBS_LOCK:  # «Запустить снова» мог уже поставить задачу в очередь — её поля не трогать
                if job["status"] != "queued":
                    job["finished"] = now_iso()
                # остановку могли запросить на последнем сегменте: задача успела завершиться,
                # но видеопамять всё равно надо освободить
                unload = bool(job.pop("stop_requested", None)) or stopped
                if job["status"] == "done":
                    # у остановленной и упавшей состояние нужно: ▶ продолжит со следующего файла
                    job.pop("resume", None)
                    job.pop("transcript_done", None)
                pdel = job.pop("pending_delete", None)
                if pdel is not None:  # ✕ на идущей задаче: остановлена — убрать (и файлы, если просили)
                    store._remove_job(job_id, job)
                else:
                    job.pop("planned_outputs", None)
            if pdel is not None and pdel.get("files"):
                store.delete_job_files(job)
            store.save_jobs()
            if unload:  # остановка = сразу освободить видеопамять: и Whisper, и текстовую модель
                models.manager.unload()
                unload_llm_async()
            elif job.get("summary") and not _more_summary_jobs():
                unload_llm_async()  # файл или пачка с саммари готовы — текстовая модель больше не нужна
            if deferred and pdel is None:
                store.JOB_QUEUE.put(job_id)  # ждущий результата (wait) получит его после саммари
            else:
                ev = JOB_EVENTS.pop(job_id, None)
                if ev:
                    ev.set()


def release_blocked(pred):
    """Вернуть в очередь отложенные из-за блокировки YouTube задачи, для которых pred(job)."""
    with JOBS_LOCK:
        ids = [j["id"] for j in JOBS.values()
               if j["status"] == "queued" and j.get("retry_at") and pred(j)]
        for i in ids:
            JOBS[i].pop("retry_at")
            JOBS[i]["stage"] = ""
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


def find_hint(start_dir, stop_dir, filename):
    """Ищет файл-подсказку в папке аудио и выше, но не выше stop_dir (папки запроса)."""
    d = Path(start_dir)
    stop = Path(stop_dir) if stop_dir else d
    while True:
        f = d / filename
        if f.is_file():
            text = " ".join(f.read_text(encoding="utf-8-sig").split())
            return (text or None), str(f)
        if d == stop or d.parent == d:
            return None, None
        d = d.parent


def enqueue_job(f, out_dir, model, formats, language, task, prompt, prompt_src, hotwords, hot_src,
                vad_filter=True, overwrite=False, source="local", batched=False, summary=False,
                summary_lang="en"):
    job = {
        "id": uuid.uuid4().hex[:8], "path": str(f), "status": "queued", "progress": 0,
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": prompt_src, "hotwords": hotwords, "hotwords_source": hot_src,
        "vad_filter": vad_filter, "formats": formats, "output_dir": str(out_dir),
        "overwrite": overwrite, "outputs": [], "duration": None, "error": None,
        "created": now_iso(), "started": None, "finished": None, "source": source,
        "batched": bool(batched), "resumed": 0,
        "summary": bool(summary), "summary_lang": _summary_lang(summary_lang), "summary_outputs": [],
    }
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    store.JOB_QUEUE.put(job["id"])
    log.info("Queued job %s: %s", job["id"], job["path"])
    return job, ev


def enqueue_url_job(url, model, formats, language, task, prompt, hotwords, vad_filter=True,
                    batched=False, summary=False, summary_lang="en"):
    job = {
        "id": uuid.uuid4().hex[:8], "kind": "url", "path": url, "title": None, "status": "queued",
        "progress": 0, "stage": "", "items_total": None, "items_done": 0, "errors": [],
        "model": model, "language": language, "task": task, "prompt": prompt,
        "prompt_source": "request" if prompt else None, "hotwords": hotwords,
        "hotwords_source": "request" if hotwords else None, "vad_filter": vad_filter,
        "formats": formats, "output_dir": None, "overwrite": False, "outputs": [], "duration": None,
        "error": None, "created": now_iso(), "started": None, "finished": None, "source": "url",
        "batched": bool(batched), "resumed": 0,
        "summary": bool(summary), "summary_lang": _summary_lang(summary_lang), "summary_outputs": [],
    }
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    store.JOB_QUEUE.put(job["id"])
    log.info("Queued URL job %s: %s", job["id"], url)
    return job, ev


def delete(job_id, files=False):
    """Убирает задачу из списка. В очереди — снимается (воркер её пропустит). Идущая — останавливается
    и убирается после остановки (ответ "pending": true). files=true — удалить и файлы результатов
    (исходник не трогается); без него файлы остаются на диске."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        was = job["status"]
        if was == "running":
            job["stop_requested"] = True
            prev = job.get("pending_delete") or {}
            job["pending_delete"] = {"files": bool(files) or bool(prev.get("files"))}  # двойной клик не отменяет
            pending = True
        else:
            store._remove_job(job_id, job)
            pending = False
    if pending:
        store.save_jobs()
        log.info("Job %s: stop + remove requested (files=%s)", job_id, files)
        return {"ok": True, "removed": job_id, "was": was, "pending": True}
    deleted = store.delete_job_files(job) if files else 0  # сначала файлы, потом запись о задаче
    store.save_jobs()
    ev = JOB_EVENTS.pop(job_id, None)
    if ev:
        ev.set()
    log.info("Job %s removed from the list (%s)", job_id, was)
    return {"ok": True, "removed": job_id, "was": was, "deleted": deleted}


def stop(job_id):
    """Остановить задачу: в очереди — сразу, идущую — после текущего сегмента (обычно секунды),
    затем модель выгружается из видеопамяти. Задачу можно запустить снова: POST /v1/jobs/{id}/rerun
    (ссылка на папку продолжит со следующего непройденного файла, текущий файл — заново)."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        was = job["status"]
        if was == "queued":
            job.update(status="stopped", finished=now_iso(), stage="")
        elif was == "running":
            job["stop_requested"] = True
            job["stage"] = "останавливаю…"
        else:
            raise HTTPException(409, f"Задача не идёт и не в очереди (статус {was})")
    store.save_jobs()
    if was == "queued":
        ev = JOB_EVENTS.pop(job_id, None)
        if ev:
            ev.set()
        with JOBS_LOCK:
            running = any(j["status"] == "running" for j in JOBS.values())
        # снята последняя отложенная саммари пачки: текстовая модель (целиком на GPU) больше не нужна
        if job.get("summary_deferred") and not running and not _more_summary_jobs():
            unload_llm_async()
    log.info("Job %s: stop requested (%s)", job_id, was)
    return {"ok": True, "id": job_id, "was": was}


def stop_all():
    """«Остановить все»: очередь — сразу в stopped (следующая задача не загрузит модель снова),
    идущая — после текущего сегмента, затем модель выгружается. Если ничего не шло — выгрузка сразу."""
    with JOBS_LOCK:  # под тем же замком, под которым воркер берёт задачу: новая не проскочит
        stopped = [j for j in JOBS.values() if j["status"] == "queued"]
        running = [j for j in JOBS.values() if j["status"] == "running"]
        for j in stopped:
            j.update(status="stopped", finished=now_iso(), stage="")
        for j in running:
            j["stop_requested"] = True
            j["stage"] = "останавливаю…"
    store.save_jobs()
    for j in stopped:
        ev = JOB_EVENTS.pop(j["id"], None)
        if ev:
            ev.set()
    unloaded = [] if running else models.manager.unload()  # идущая выгрузит модель сама, когда остановится
    if not running:
        unload_llm_async()
    log.info("Stop all: %d queued stopped, %d running stopping, unloaded %s",
             len(stopped), len(running), unloaded)
    return {"ok": True, "stopped": [j["id"] for j in stopped], "stopping": [j["id"] for j in running],
            "unloaded": unloaded}


def rerun(job_id):
    """Снова поставить в очередь остановленную задачу или задачу с ошибкой (в конец очереди)."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        waiting = job["status"] == "queued" and job.get("retry_at")  # ждёт YouTube: «запустить сейчас»
        if job["status"] not in ("stopped", "error", "done") and not waiting:
            raise HTTPException(409, f"Запустить снова можно только завершённую, остановленную задачу "
                                     f"или с ошибкой (статус {job['status']})")
        if job["status"] == "done":  # готовую — заново целиком; прежний результат удалится после успеха
            if not job.get("replaces"):  # прежний прогон не завершился — заменять всё ещё самый первый
                job["replaces"] = {"files": list(job.get("outputs") or []),
                                   "written": list(job.get("written_files") or []),
                                   "dir": job.get("output_dir") if job.get("kind") == "url"
                                   and (job.get("items_total") or 0) > 1 else None}
            for k in ("transcript_done", "resume", "summary_outputs", "planned_outputs", "resumed",
                      "summary_deferred"):
                job.pop(k, None)
            job.update(outputs=[], errors=[], items_done=0, progress=0)
            job["started"] = None  # новый прогон: прежний started не считается его началом (иначе сбой
            # посреди прогона после перезапуска примет старый файл за готовый результат)
            if job.get("kind") == "url":  # новая папка/имена: прежние результаты не перезаписываются
                job.pop("output_dir", None)
        job.pop("summary_error", None)
        job.update(status="queued", error=None, stage="", finished=None, interrupts=0,
                   reruns=(job.get("reruns") or 0) + 1)
        if job.get("kind") != "url":
            job["progress"] = 0
        for k in ("stop_requested", "retry_at", "block_retries", "need_cookies"):
            job.pop(k, None)
    store.JOB_QUEUE.put(job_id)
    store.save_jobs()
    log.info("Job %s re-queued by user", job_id)
    return job


_started = False


def start():
    """Фоновые потоки: воркер очереди и retry_loop. Зовётся один раз при импорте whisper_server."""
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=job_worker, daemon=True).start()
    threading.Thread(target=retry_loop, daemon=True).start()
