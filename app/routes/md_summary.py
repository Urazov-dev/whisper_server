"""Эндпоинт POST /v1/summary/md: загрузить готовые .md и поставить задачи «только саммари».

Главное: router (APIRouter); summarize_md_files — проверка ключа, только *.md, сохранение в INBOX_DIR/<дата>/,
проверка каждого файла (read_md), затем задачи; несколько файлов — пачка (Whisper выгружается).
Ответ: {"jobs": [...]} как у /v1/upload; 400 — не .md, пустой, не UTF-8 или больше лимита (сохранённые
файлы этого запроса удаляются, задачи не ставятся).
Зависимости: app.auth, app.uploads, app.jobs.md_summary, app.jobs.store. Подключается в app.api.
"""
from typing import List

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from app import uploads
from app.auth import check_auth
from app.jobs import md_summary, store

router = APIRouter()


@router.post("/v1/summary/md")
def summarize_md_files(
    files: List[UploadFile] = File(...),
    summary_lang: str = Form("en"),
    authorization: str = Header(None),
):
    check_auth(authorization)
    bad = [uf.filename or "?" for uf in files if not (uf.filename or "").lower().endswith(".md")]
    if bad:
        raise HTTPException(400, "Только файлы .md: " + ", ".join(bad))
    folder = uploads.day_dir()
    saved = []
    try:
        for uf in files:
            saved.append(uploads.save_upload(uf, folder, max_bytes=md_summary.MAX_MD_BYTES, suffix=".md"))
            md_summary.read_md(saved[-1])
    except Exception as e:  # ничего из этого запроса не оставлять: ни при плохом файле, ни при ошибке диска
        for p in saved:
            p.unlink(missing_ok=True)
        if isinstance(e, (uploads.UploadTooLarge, md_summary.MdError)):
            raise HTTPException(400, str(e))
        raise
    batch = len(saved) > 1
    jobs = [md_summary.enqueue_md_summary(p, folder, summary_lang, deferred=batch)[0] for p in saved]
    store.prune_jobs()
    return {"jobs": [store.public(j) for j in jobs]}
