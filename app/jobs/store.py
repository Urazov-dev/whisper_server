"""Хранилище задач: JOBS, замки, очередь, сохранение в STATE_FILE и восстановление после перезапуска.

Главное: JOBS/JOB_EVENTS/JOB_QUEUE/JOBS_LOCK/STATE_LOCK, save_jobs (tmp + replace под STATE_LOCK),
add_job (новая задача: список, событие, очередь), summary_jobs_queued, restore_jobs, prune_jobs, public (ответ API
без служебных ключей), job_summary (саммари для задачи),
delete_job_files/_job_result_paths/prune_empty_dirs (файлы результатов; нужны restore_jobs).
Зависимости: app.config, app.render, app.errors, app.summary.summarize. Других модулей app.jobs тут нет (цикл).
Легко сломать: JOBS/JOBS_LOCK/JOB_EVENTS — по одному объекту на процесс (не пересоздавать); JOB_QUEUE
подменяют тесты, поэтому читать только как store.JOB_QUEUE; save_jobs/json/job_summary — через этот модуль.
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
    """Функция для transcribe_audio: пользователь нажал «Остановить»."""
    return lambda: bool(job.get("stop_requested"))


def public(job):
    """Задача для ответа API: без служебного состояния возобновления."""
    job = dict(job)  # снимок: воркер может добавлять ключи прямо сейчас
    return {k: v for k, v in job.items() if k not in ("resume", "planned_outputs", "stop_requested",
                                                     "transcript_done", "replaces", "pending_delete", "written_files")}


def _replace_with_retry(tmp, dst, attempts=5, pause=0.08):
    """os.replace с повтором: на Windows цель на миг занята антивирусом/индексатором (PermissionError,
    WinError 5/32/33). Всего до ~0.3 с; последняя ошибка пробрасывается наверх."""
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
    """Атомарно пишет список задач в STATE_FILE (tmp + replace). Не вызывать под JOBS_LOCK."""
    if not config.STATE_FILE:
        return
    with STATE_LOCK:  # снимок и запись под одним замком: более старый снимок не перезапишет новый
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
    """При старте: готовые задачи и ошибки — обратно в список (ссылки на результаты работают),
    незаконченные (в очереди / прерванные на ходу) — снова в очередь. Возвращает число возобновлённых."""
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
            if j.get("pending_delete") is not None:  # ✕ на идущей задаче, служба перезапустилась до снятия
                if isinstance(j["pending_delete"], dict) and j["pending_delete"].get("files"):
                    purge.append(j)
                continue
            if j["status"] == "running" and j.get("stop_requested"):  # остановка не успела завершиться
                j.update(status="stopped", stage="", finished=now_iso())
                j.pop("stop_requested", None)
                j.pop("planned_outputs", None)
            if j["status"] in ("queued", "running"):
                if j["status"] == "running":  # прервана на ходу: выключение, сбой, перезапуск
                    # resumed — всего (для списка), interrupts — подряд без продвижения (для MAX_RESUMES);
                    # у ссылки на папку interrupts обнуляется после каждого готового файла
                    j["interrupts"] = (j.get("interrupts", j.get("resumed")) or 0) + 1
                    j["resumed"] = (j.get("resumed") or 0) + 1
                if (j.get("interrupts", j.get("resumed")) or 0) > config.MAX_RESUMES:
                    j.update(status="error", stage="", finished=now_iso(),
                             error=f"задача прерывалась {j.get('interrupts', j['resumed'])} раз подряд — пропущена")
                    j.pop("resume", None)
                    j.pop("planned_outputs", None)
                else:
                    if not j.get("retry_at"):  # отложенная из-за YouTube сохраняет время повтора
                        j["stage"] = "ждёт продолжения после перезапуска" if j.get("resumed") else ""
                    j["status"] = "queued"
                    resume.append(j)
            JOBS[j["id"]] = j
    # первыми — те, что шли (они раньше всех в очереди), дальше по времени постановки;
    # отложенные саммари пачки — после всех распознаваний (Whisper и модель целиком на GPU не помещаются вместе)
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
    """Новая задача: в список, событие «готово» (для запроса с wait), в очередь. Возвращает событие."""
    ev = threading.Event()
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        JOB_EVENTS[job["id"]] = ev
    JOB_QUEUE.put(job["id"])
    return ev


def summary_jobs_queued(exclude=None):
    """В очереди есть задачи с саммари (кроме exclude), не ждущие снятия блокировки YouTube."""
    with JOBS_LOCK:
        return any(j.get("summary") and j["status"] == "queued" and not j.get("retry_at")
                   and j["id"] != exclude for j in JOBS.values())


def prune_jobs():
    with JOBS_LOCK:
        # остановленные не вычищаются: их ещё запустят снова
        finished = [j for j in JOBS.values() if j["status"] in ("done", "error")]
        for j in sorted(finished, key=lambda j: j["created"])[:max(0, len(JOBS) - config.MAX_JOBS_KEPT)]:
            JOBS.pop(j["id"], None)
    save_jobs()


def prune_empty_dirs(d):
    """Удалить папку результатов, только если в ней (и в подпапках) не осталось файлов — rmtree не
    используется: в папке могут лежать чужие файлы (загрузки, результаты других задач).
    Хранилище и папки дня (INBOX/<дата>) не удаляются никогда."""
    inbox = Path(config.INBOX_DIR).resolve()
    try:
        root = Path(d).resolve()
        if root == inbox or root.parent == inbox or inbox not in root.parents or not root.is_dir():
            return False
        for sub in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            try:
                sub.rmdir()  # только пустая
            except OSError:
                pass
        root.rmdir()
        return True
    except OSError:
        return False


def _job_result_paths(job):
    """Файлы и папки результатов задачи (всех прогонов, включая недоделанные и заменяемые).
    Исходник (job["path"]) сюда не входит никогда; папки — только внутри INBOX_DIR."""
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
    with JOBS_LOCK:  # файл, на который ссылается другая задача (тот же файл поставлен снова), не трогаем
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
    """Убрать задачу из списка (под JOBS_LOCK вызывающего) — файлы удаляются после, вне замка."""
    job["status"] = "removed"  # ответ wait=true покажет, что задачу сняли
    JOBS.pop(job_id, None)


def summary_lang_for(job, detected=None):
    """Язык саммари = язык, который распознал Whisper (основной язык записи), любой. Если он неизвестен
    (досчёт после сбоя) — язык готовой задачи или заданный при запуске; иначе en."""
    for l in (detected, job.get("language")):
        l = (l or "").strip().lower()
        if l not in ("auto", "multi") and re.fullmatch(r"[a-z]{2,3}(-[a-z]+)?", l):
            return l
    return "en"


def job_summary(job, md_text, out_dir, stem, where, base=50, span=50, detected=None):
    """Саммари для задачи с summary=true. Ошибка модели не губит расшифровку: текст — в
    job["summary_error"], возвращается []. Остановка (JobStopped) пробрасывается."""
    lang = summary_lang_for(job, detected or _md_lang(md_text))
    job["summary_lang"] = lang  # фактический язык саммари (виден в GET /v1/jobs)
    job["stage"] = f"делаю саммари: {where}"
    # прогресс задачи: распознавание — первая половина, саммари — вторая (base..base+span)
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
