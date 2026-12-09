"""HTTP API: the FastAPI application (app) and all endpoints, request models, the web page.
Layer: transport (FastAPI endpoints). Known mix: /v1/audio/transcriptions writes and deletes its temp
upload file itself (shutil.copyfileobj, os.remove); it should move into an adapter. Also reads web/* at import
(WEB_PAGE = _build_web_page()).

Main: app, check_auth/resolve_model/parse_formats/check_allowed_path, /v1/local/transcribe, /v1/url/transcribe,
/v1/upload, /v1/jobs* (thin wrappers over app.jobs.worker), /v1/cookies, /v1/audio/transcriptions, /, /health, /unload.
New endpoint groups go to app.routes.* (APIRouter); only include_router here.
Depends on: app.auth, app.uploads, app.routes, app.jobs.{store,runners,worker}, app.models, app.audio, app.transcribe, app.render, app.config.
Easy to break: tests patch check_allowed_path here, but load_audio/transcribe_audio in app.audio/app.transcribe
(called as audio_mod.*/transcribe_mod.*); status codes, error texts and the order of checks (key -> path -> model).
This module must not import whisper_server; the worker is not started here (whisper_server starts it).
"""
import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from app import audio as audio_mod, config, models, transcribe as transcribe_mod
from app import uploads
from app.auth import check_auth
from app.formats import OUTPUT_FORMATS
from app.jobs import runners, store, worker
from app.jobs.store import JOBS
from app.routes import md_summary as md_routes
from app.render import render
from app.sources.youtube import NotSignedIn, has_cookies, write_cookies_file

log = logging.getLogger("whisper")
app = FastAPI(title="Whisper server")
app.include_router(md_routes.router)  # POST /v1/summary/md — summary from ready .md files


def resolve_model(name):
    if not name or name == "whisper-1":
        return config.DEFAULT_MODEL
    if config.ALLOWED_MODELS and name not in config.ALLOWED_MODELS and name != config.DEFAULT_MODEL:
        raise HTTPException(400, f"Model not allowed. Allowed: {config.ALLOWED_MODELS}")
    return name


def parse_formats(value):
    value = (value or config.DEFAULT_FORMATS).lower()
    fmts = list(OUTPUT_FORMATS) if value == "all" else [f.strip() for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in OUTPUT_FORMATS]
    if bad or not fmts:
        raise HTTPException(400, f"Unknown formats {bad}. Use: {list(OUTPUT_FORMATS)} or 'all'")
    return list(dict.fromkeys(fmts))


def check_allowed_path(p: Path):
    if not config.ALLOWED_ROOTS:
        return
    norm = os.path.normcase(str(p.resolve()))
    if not any(norm == r or norm.startswith(r.rstrip("\\/") + os.sep) for r in config.ALLOWED_ROOTS):
        raise HTTPException(403, f"Path is outside ALLOWED_ROOTS: {p}")


class LocalRequest(BaseModel):
    path: str                          # a file OR a folder on the server disk
    language: Optional[str] = None
    model: Optional[str] = None
    formats: Optional[str] = None      # default DEFAULT_FORMATS (md,srt)
    task: str = "transcribe"
    prompt: Optional[str] = None       # otherwise taken from whisper_prompt.txt next to the audio
    hotwords: Optional[str] = None     # otherwise from whisper_hotwords.txt
    vad_filter: bool = True
    output_dir: Optional[str] = None
    overwrite: bool = False
    recursive: bool = False            # for a folder: include subfolders
    skip_existing: Optional[bool] = None  # default: True for a folder, False for a file
    batched: bool = False              # batched mode: several times faster, chunks are recognised independently
    summary: bool = False              # + bullet summary by the local model (summary_<name>.<format>)
    summary_lang: str = "en"           # obsolete: summary language = recording language detected by Whisper
    wait: bool = False


@app.post("/v1/local/transcribe")
def local_transcribe(req: LocalRequest, authorization: str = Header(None)):
    """File -> one job. Folder -> a job per audio/video file. Response: {jobs, skipped}."""
    check_auth(authorization)
    src = Path(req.path)
    if not src.exists():
        raise HTTPException(404, f"Path not found on server: {req.path}")
    check_allowed_path(src)
    if req.output_dir:
        check_allowed_path(Path(req.output_dir))
    model = resolve_model(req.model)
    formats = parse_formats(req.formats)

    if src.is_dir():
        pattern = "**/*" if req.recursive else "*"
        files = sorted(p for p in src.glob(pattern) if p.is_file() and p.suffix.lower() in config.AUDIO_EXTS)
        if not files:
            raise HTTPException(404, f"No audio/video files in folder: {req.path}")
        base = src.resolve()
    else:
        files, base = [src], None
    skip_existing = (base is not None) if req.skip_existing is None else req.skip_existing
    if req.overwrite:
        skip_existing = False

    jobs, skipped, events = [], [], []
    for f in files:
        f = f.resolve()
        if req.output_dir:
            out_dir = Path(req.output_dir) / (f.parent.relative_to(base) if base else "")
        else:
            out_dir = f.parent
        if skip_existing and runners.outputs_exist(out_dir, f.stem, formats):
            skipped.append(str(f))
            continue
        prompt, prompt_src = (req.prompt, "request") if req.prompt else worker.find_hint(f.parent, base, config.PROMPT_FILE)
        hotwords, hot_src = (req.hotwords, "request") if req.hotwords else worker.find_hint(f.parent, base, config.HOTWORDS_FILE)
        job, ev = worker.enqueue_job(f, out_dir, model, formats, req.language, req.task, prompt, prompt_src,
                              hotwords, hot_src, req.vad_filter, req.overwrite, batched=req.batched,
                              summary=req.summary, summary_lang=req.summary_lang)
        jobs.append(job)
        events.append(ev)
    store.prune_jobs()
    if skipped:
        log.info("Skipped %d file(s) with existing results", len(skipped))
    if req.wait:
        for ev in events:
            ev.wait()
    return {"jobs": [store.public(j) for j in jobs], "skipped": skipped}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, authorization: str = Header(None)):
    check_auth(authorization)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return store.public(job)


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, files: bool = False, authorization: str = Header(None)):
    """Removes a job from the list. Queued — taken off (the worker skips it). Running — stopped
    and removed after the stop (response "pending": true). files=true — also delete result files
    (the source is never touched); without it the files stay on disk."""
    check_auth(authorization)
    return worker.delete(job_id, files)


@app.post("/v1/jobs/{job_id}/stop")
def stop_job(job_id: str, authorization: str = Header(None)):
    """Stop a job: queued — at once, running — after the current segment (usually seconds),
    then the model is unloaded from VRAM. The job can be started again: POST /v1/jobs/{id}/rerun
    (a folder link continues with the next unfinished file, the current file starts over)."""
    check_auth(authorization)
    return worker.stop(job_id)


@app.post("/v1/jobs/stop-all")
def stop_all_jobs(authorization: str = Header(None)):
    """"Stop all": queued jobs go to stopped at once (the next job will not load the model again),
    the running one after the current segment, then the model is unloaded. If nothing ran — unload at once."""
    check_auth(authorization)
    return worker.stop_all()


@app.post("/v1/jobs/{job_id}/rerun")
def rerun_job(job_id: str, authorization: str = Header(None)):
    """Queue a stopped or failed job again (at the end of the queue)."""
    check_auth(authorization)
    return {"ok": True, "job": store.public(worker.rerun(job_id))}


@app.get("/v1/jobs")
def list_jobs(authorization: str = Header(None)):
    check_auth(authorization)
    return [store.public(j) for j in sorted(list(JOBS.values()), key=lambda j: j["created"], reverse=True)]


@app.post("/v1/upload")
def upload(
    files: List[UploadFile] = File(...),
    language: str = Form(None),
    formats: str = Form(None),
    model: str = Form(None),
    prompt: str = Form(None),
    hotwords: str = Form(None),
    batched: bool = Form(False),
    summary: bool = Form(False),
    summary_lang: str = Form("en"),
    authorization: str = Header(None),
):
    """Files from any device -> INBOX_DIR/<date>/ -> background jobs; results next to them in inbox."""
    check_auth(authorization)
    name = resolve_model(model)
    fmts = parse_formats(formats)
    day_dir = uploads.day_dir()
    jobs = []
    for uf in files:
        dst = uploads.save_upload(uf, day_dir)
        job, _ = worker.enqueue_job(dst, day_dir, name, fmts, language or None, "transcribe",
                             prompt or None, "request" if prompt else None,
                             hotwords or None, "request" if hotwords else None, source="web",
                             batched=batched, summary=summary, summary_lang=summary_lang)
        jobs.append(job)
    store.prune_jobs()
    return {"jobs": [store.public(j) for j in jobs]}


@app.get("/v1/jobs/{job_id}/result")
def job_result(job_id: str, fmt: str = "md", authorization: str = Header(None), key: str = None,
               summary: bool = False):
    """Download a job result. key= — for browser links when API_KEY is set.
    summary=1 — the summary (summary_<name>.<fmt>)."""
    check_auth(authorization or (f"Bearer {key}" if key else None))
    job = JOBS.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Result not ready")
    ext = ".zip" if fmt == "zip" else OUTPUT_FORMATS.get(fmt)
    sm = job.get("summary_outputs") or []
    files = sm if summary else [o for o in job["outputs"] if o not in sm]
    path = next((o for o in files if ext and o.endswith(ext)), None)
    if not path or not Path(path).is_file():
        raise HTTPException(404, f"No {fmt} output for this job")
    if fmt == "zip":
        return FileResponse(path, media_type="application/zip", filename=Path(path).name)
    media = "text/markdown" if fmt == "md" else "application/json" if fmt == "json" else "text/plain"
    return FileResponse(path, media_type=media + "; charset=utf-8", filename=Path(path).name)


class CookieItem(BaseModel):
    domain: str
    name: str
    value: str
    path: str = "/"
    secure: bool = False
    expires: float = 0


class CookiesRequest(BaseModel):
    cookies: List[CookieItem]


@app.post("/v1/cookies")
def put_cookies(req: CookiesRequest, request: Request, origin: str = Header(None)):
    """YouTube cookies from the Chrome extension (chrome-extension/). Only from this PC and only from our
    extension (a web page cannot fake Origin). Cookies are never sent back."""
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Only from this PC")
    if origin != f"chrome-extension://{config.EXTENSION_ID}":
        raise HTTPException(403, "Only from the Whisper extension")
    if not config.COOKIES_FILE:
        raise HTTPException(409, "COOKIES_FILE is empty")
    try:
        count = write_cookies_file(req.cookies)
    except NotSignedIn:  # logged out: do not overwrite the previous cookies
        raise HTTPException(422, "Not signed in to YouTube")
    except PermissionError:
        raise HTTPException(503, "cookies file is busy")
    # jobs that hit the block without cookies — start them now
    released = worker.release_blocked(lambda j: j.get("need_cookies"))
    log.info("YouTube cookies updated (%d), %d job(s) released", count, len(released))
    return {"ok": True, "cookies": count, "released": released}


class UrlRequest(BaseModel):
    url: str                           # one link or several separated by newlines/spaces
    language: Optional[str] = None
    model: Optional[str] = None
    formats: Optional[str] = None      # default DEFAULT_FORMATS (md,srt)
    task: str = "transcribe"
    prompt: Optional[str] = None
    hotwords: Optional[str] = None
    vad_filter: bool = True
    batched: bool = False              # batched mode: several times faster, chunks are recognised independently
    summary: bool = False              # + bullet summary by the local model (summary_<name>.<format>)
    summary_lang: str = "en"           # obsolete: summary language = recording language detected by Whisper
    wait: bool = False


@app.post("/v1/url/transcribe")
def url_transcribe(req: UrlRequest, authorization: str = Header(None)):
    """Link -> job. One video -> files per format; folder/playlist -> one zip with the folder structure."""
    check_auth(authorization)
    urls = [u for u in req.url.split() if u]
    bad = [u for u in urls if not re.match(r"https?://", u, re.I)]
    if not urls or bad:
        raise HTTPException(400, f"Нужны ссылки http(s)://. Неверные: {bad}")
    model = resolve_model(req.model)
    formats = parse_formats(req.formats)
    jobs, events = [], []
    for u in urls:
        job, ev = worker.enqueue_url_job(u, model, formats, req.language, req.task, req.prompt or None,
                                  req.hotwords or None, req.vad_filter, batched=req.batched,
                                  summary=req.summary, summary_lang=req.summary_lang)
        jobs.append(job)
        events.append(ev)
    store.prune_jobs()
    if req.wait:
        for ev in events:
            ev.wait()
    return {"jobs": [store.public(j) for j in jobs]}


# Web page sources live in web/ (index.html skeleton, style.css, app.js); they are inlined into ONE
# self-contained document at import, so GET / stays a single response and no extra HTTP routes exist.
_WEB_DIR = config.BASE_DIR / "web"


def _read_web(name):
    return (_WEB_DIR / name).read_text(encoding="utf-8")


def _build_web_page():
    page = _read_web("index.html")
    page = page.replace("{{INLINE_STYLE_CSS}}", _read_web("style.css"))
    return page.replace("{{INLINE_APP_JS}}", _read_web("app.js"))


WEB_PAGE = _build_web_page()


@app.get("/", response_class=HTMLResponse)
def web_page():
    return WEB_PAGE


@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(None),
    language: str = Form(None),
    prompt: str = Form(None),
    hotwords: str = Form(None),
    response_format: str = Form("json"),  # json | text | md | srt | vtt | verbose_json
    temperature: float = Form(None),
    task: str = Form("transcribe"),
    vad_filter: bool = Form(True),
    batched: bool = Form(False),
    authorization: str = Header(None),
):
    check_auth(authorization)
    name = resolve_model(model)
    suffix = Path(file.filename or "audio").suffix or ".bin"
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=config.TMP_DIR)
    try:
        shutil.copyfileobj(file.file, tmp)
        tmp.close()
        audio = audio_mod.load_audio(tmp.name)
    except Exception as e:
        raise HTTPException(400, f"Cannot decode audio: {e}")
    finally:
        tmp.close()
        try:
            os.remove(tmp.name)
        except OSError:
            pass

    segs, info = transcribe_mod.transcribe_audio(audio, name, language, task, prompt, vad_filter, temperature,
                                  label=f"upload {file.filename}", hotwords=hotwords, batched=batched)
    meta = {"model": name, "task": task, "source": file.filename or None,
            "language_mode": "multi" if language == "multi" else None}
    if response_format == "md":
        return PlainTextResponse(render("md", segs, info, meta), media_type="text/markdown")
    if response_format == "text":
        return PlainTextResponse(render("txt", segs, info, meta))
    if response_format == "srt":
        return PlainTextResponse(render("srt", segs, info, meta))
    if response_format == "vtt":
        return PlainTextResponse(render("vtt", segs, info, meta), media_type="text/vtt")
    if response_format == "verbose_json":
        return JSONResponse(json.loads(render("json", segs, info, meta)))
    return JSONResponse({"text": " ".join(s.text.strip() for s in segs)})


@app.get("/health")
def health():
    return {
        "status": "ok", "device": config.DEVICE, "compute_type": config.COMPUTE_TYPE, "batch_size": config.BATCH_SIZE,
        "default_model": config.DEFAULT_MODEL, "idle_timeout": config.IDLE_TIMEOUT, "languages": config.LANGUAGES,
        "allowed_roots": config.ALLOWED_ROOTS or "any", "decoder": config.FFMPEG or "PyAV", "models": models.manager.status(),
        "youtube_cookies": has_cookies(),
        "jobs_queued": sum(j["status"] == "queued" for j in list(JOBS.values())), "storage": config.INBOX_DIR,
    }


@app.post("/unload")
def unload(model: str = None, authorization: str = Header(None)):
    check_auth(authorization)
    return {"unloaded": models.manager.unload(name=model)}
