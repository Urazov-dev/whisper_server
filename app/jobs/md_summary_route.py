"""Endpoint POST /v1/summary/md: upload ready .md files and queue "summary only" jobs.
Layer: transport (APIRouter); saved files are deleted through app.files.uploads.discard when a check fails.

Main: router (APIRouter); summarize_md_files — key check, *.md only, saving to INBOX_DIR/<date>/,
checking every file (read_md), then the jobs; several files form a batch (Whisper is unloaded).
Response: {"jobs": [...]} as in /v1/upload; 400 — not .md, empty, not UTF-8 or over the limit (files saved
by this request are deleted, no jobs are queued).
Depends on: app.auth, app.files.uploads, app.jobs.md_summary, app.jobs.store. Included in app.api.
Lives next to its feature (app.jobs.md_summary): the only transport module in app/jobs.
"""

from typing import List

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from app.auth import check_auth
from app.files import uploads
from app.jobs import md_summary, store

router = APIRouter()


@router.post("/v1/summary/md")
def summarize_md_files(
    files: List[UploadFile] = File(...),
    summary_lang: str = Form("auto"),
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
    except Exception as e:  # keep nothing from this request: neither on a bad file nor on a disk error
        uploads.discard(saved)
        if isinstance(e, (uploads.UploadTooLarge, md_summary.MdError)):
            raise HTTPException(400, str(e)) from e
        raise
    batch = len(saved) > 1
    jobs = [md_summary.enqueue_md_summary(p, folder, summary_lang, deferred=batch)[0] for p in saved]
    store.prune_jobs()
    return {"jobs": [store.public(j) for j in jobs]}
