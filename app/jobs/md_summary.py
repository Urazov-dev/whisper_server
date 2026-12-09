"""Задача «саммари из готового .md»: без распознавания, Whisper не нужен.

Главное: read_md(path) — текст .md или MdError (нет файла, больше MAX_MD_BYTES, не UTF-8, пусто);
enqueue_md_summary(md_path, out_dir, deferred) — задача kind="md" в общей очереди; run_md_job(job) — её
выполнение воркером: саммари тем же store.job_summary, прогресс 0–100, ошибка саммари = ошибка задачи.
Несколько .md разом — пачка (deferred=True): перед саммари enter_summary_phase выгружает Whisper и ставит
текстовую модель целиком на GPU, как у пачки аудио (вариант А).
Зависимости: app.jobs.store, app.jobs.runners (enter_summary_phase), app.render, app.summary.summarize.
Легко сломать: результат — summary_<имя>.<формат> рядом с .md (write_summary перезаписывает одноимённый).
"""
import logging
import uuid
from pathlib import Path

from app.jobs import runners, store
from app.render import now_iso
from app.summary.summarize import _md_lang, _summary_lang

log = logging.getLogger("whisper")

MAX_MD_BYTES = 10 * 1024 * 1024  # расшифровка 4 ч — около 250 КБ


class MdError(ValueError):
    pass


def read_md(path):
    p = Path(path)
    try:
        if p.stat().st_size > MAX_MD_BYTES:
            raise MdError(f"{p.name}: больше {MAX_MD_BYTES // (1024 * 1024)} МБ")
        text = p.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        raise MdError(f"{p.name}: файл не найден") from None
    except UnicodeDecodeError:
        raise MdError(f"{p.name}: не текст в UTF-8") from None
    if not text.strip():
        raise MdError(f"{p.name}: пустой файл")
    return text


def enqueue_md_summary(md_path, out_dir, summary_lang="en", deferred=False):
    md = Path(md_path)
    job = {
        "id": uuid.uuid4().hex[:8], "kind": "md", "path": str(md), "status": "queued", "progress": 0,
        "stage": "", "model": None, "language": None, "task": "summary", "prompt": None,
        "prompt_source": None, "hotwords": None, "hotwords_source": None, "vad_filter": False,
        "formats": ["md"], "output_dir": str(out_dir), "overwrite": False, "outputs": [], "duration": None,
        "error": None, "created": now_iso(), "started": None, "finished": None, "source": "web",
        "batched": False, "resumed": 0,
        "summary": True, "summary_lang": _summary_lang(summary_lang), "summary_outputs": [],
    }
    if deferred:
        job["summary_deferred"] = True
    ev = store.add_job(job)
    log.info("Queued summary job %s: %s", job["id"], md)
    return job, ev


def run_md_job(job):
    job.update(status="running", started=now_iso())
    md = Path(job["path"])
    text = read_md(md)
    if job.get("summary_deferred"):  # снимается в конце: после перезапуска пачка снова готовит GPU
        runners.enter_summary_phase(job)
    job.pop("summary_error", None)
    # язык саммари: из шапки .md (language:), иначе выбранный на странице (summary_lang), а не en
    outputs = store.job_summary(job, text, Path(job["output_dir"]), md.stem, md.name, base=0, span=100,
                                detected=_md_lang(text) or job.get("summary_lang"))
    if not outputs:  # у задачи «только саммари» другого результата нет — это ошибка задачи
        raise RuntimeError(job.pop("summary_error", None) or "саммари не сделано")
    job.pop("summary_deferred", None)
    job.update(status="done", progress=100, outputs=list(outputs), summary_outputs=list(outputs), stage="")
