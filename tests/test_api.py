"""app/api.py: HTTP endpoints through ASGI or direct calls — request validation, auth, status codes,
the mapping of job service errors to 404 / 409, result downloads, uploads and cookies.
"""
import asyncio
import importlib
import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute

from app import api as api_batch_summary, api as api_mod, config
from app.jobs import md_summary, store
from app.transcription import audio as audio_mod, transcribe as transcribe_mod
from helpers import (
    AUDIO, CONFLICT_RERUN_RUNNING, _add_job, _idle_worker, _isolate, _listing, _ws_module, asgi_call, call,
    enqueue_jobs_delete, enqueue_md, fake, gate_jobs_delete, hold_audio, llm_srv, local_env, make_done_summary_job,
    md_file, multipart, put_job, put_job_youtube_block, read_state, real_runners, state, status_of, tmp_dir, touch,
    worker, youtube_job)


api = importlib.import_module("app.api")


CONFLICT_STOP_DONE = "Задача не идёт и не в очереди (статус done)"


def asgi_request(ws, method, path, query=""):
    """One request to the ASGI app without a server. path is the raw (percent-encoded) URL path, as on the wire;
    the ASGI "path" key gets the decoded text, as uvicorn sends it. Returns status, body, JSON (or None)."""
    raw = path.encode("ascii")
    headers = [(b"host", b"testserver")]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": unquote(path), "raw_path": raw, "root_path": "",
             "query_string": query.encode("ascii"), "headers": headers, "client": ("127.0.0.1", 5555),
             "server": ("testserver", 80)}
    resp = {"status": None, "body": b""}

    async def run():
        # the request body is sent once; the client "disconnects" only after the full response,
        # otherwise FileResponse stops streaming at once
        finished = asyncio.Event()
        pending = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            if pending:
                return pending.pop(0)
            await finished.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            if msg["type"] == "http.response.start":
                resp["status"] = msg["status"]
            elif msg["type"] == "http.response.body":
                resp["body"] += msg.get("body", b"")
                if not msg.get("more_body", False):
                    finished.set()

        await ws.app(scope, receive, send)

    asyncio.run(run())
    try:
        resp["json"] = json.loads(resp["body"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        resp["json"] = None
    return resp


def call_endpoint(path, **kw):
    return api_mod.local_transcribe(api_mod.LocalRequest(path=path, formats="md", **kw), authorization=None)


def _asgi_status(application, method, path):
    """Status code of one request to the ASGI app (no server, no httpx)."""
    sent = []
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode("utf-8"), "root_path": "",
             "query_string": b"", "headers": [(b"host", b"testserver"), (b"content-length", b"0")],
             "client": ("127.0.0.1", 5555), "server": ("testserver", 80)}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            sent.append(message["status"])

    asyncio.run(application(scope, receive, send))
    return sent[0]


def _flat_api_routes(routes):
    """APIRoute objects of the app, looking into included routers: FastAPI 0.165 keeps an include_router()
    call as one _IncludedRouter wrapper (attribute original_router) instead of copying its routes."""
    out = []
    for r in routes:
        if isinstance(r, APIRoute):
            out.append(r)
        elif hasattr(r, "original_router"):
            out.extend(_flat_api_routes(r.original_router.routes))
    return out


@pytest.fixture
def transcribe_stubs(ws, monkeypatch):
    """Decoding and Whisper are stubs; records what load_audio saw."""
    audio_mod = importlib.import_module("app.transcription.audio")
    transcribe_mod = importlib.import_module("app.transcription.transcribe")
    seen = SimpleNamespace(paths=[], existed=[], suffixes=[], transcribed=[])

    def fake_load(path):
        seen.paths.append(path)
        seen.existed.append(Path(path).exists())
        seen.suffixes.append(Path(path).suffix)
        return "AUDIO"

    def fake_transcribe(audio, model_name, *a, **kw):
        seen.transcribed.append(audio)
        return [SimpleNamespace(start=0.0, end=1.0, text="тест")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", fake_load)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe)
    return seen


def _post_audio(ws, filename, data=b"ID3"):
    body = multipart({}, [("file", filename, data)])
    return asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)


COOKIE_LINE_MARK = "# Netscape HTTP Cookie File"


ORIGIN = "chrome-extension://" + "piofoippdcapfejdhdenldhoocpifhka"


def post_cookies(ws, cookies, origin=ORIGIN, client=("127.0.0.1", 5555)):
    headers = [("origin", origin)] if origin is not None else []
    return call(ws, "POST", "/v1/cookies", {"cookies": cookies}, client=client, headers=headers)


def ck(domain=".youtube.com", name="LOGIN_INFO", value="v1", **kw):
    d = {"domain": domain, "name": name, "value": value}
    d.update(kw)
    return d


# ---------------------------------------------------------------- batch summaries (variant A)

def test_wait_true_folder_returns_only_after_both_summaries(ws, local_env, monkeypatch, wait_for):
    monkeypatch.setattr(api_batch_summary, "check_allowed_path", lambda p: None)
    _idle_worker(ws)
    folder = local_env.tmp / "pack"
    folder.mkdir()
    for n in ("alpha.mp3", "beta.mp3"):
        (folder / n).write_bytes(b"ID3")
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate  # hold the alpha transcription until both jobs are queued
    box = {}
    th = threading.Thread(target=lambda: box.update(r=asgi_call(
        ws, "POST", "/v1/local/transcribe",
        json_body={"path": str(folder), "formats": "md", "summary": True, "wait": True})))
    th.start()
    wait_for(lambda: len(ws.JOBS) >= 2, msg="обе задачи поставлены")
    gate.set()
    th.join(20)
    assert not th.is_alive()
    r = box["r"]
    assert r["status"] == 200, r["body"]
    jobs = r["json"]["jobs"]
    assert len(jobs) == 2
    assert all(j["status"] == "done" for j in jobs), [(j["status"], j.get("error")) for j in jobs]
    assert all(j["summary_outputs"] for j in jobs)


# ---------------------------------------------------------------- batched mode and resume after a restart

def test_request_models_default_and_coerce_batched(_ws_module):
    ws = _ws_module
    assert ws.LocalRequest(path="x").batched is False
    assert ws.LocalRequest(path="x", batched="true").batched is True
    assert ws.LocalRequest(path="x", batched="0").batched is False
    assert ws.UrlRequest(url="https://a.b/c").batched is False
    assert ws.UrlRequest(url="https://a.b/c", batched=True).batched is True


def test_local_transcribe_stores_batched_flag(state, _ws_module, tmp_path):
    ws = _ws_module
    f = tmp_path / "lecture.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f), "batched": True})
    assert r["status"] == 200
    jid = r["json"]["jobs"][0]["id"]
    assert r["json"]["jobs"][0]["batched"] is True
    assert ws.JOBS[jid]["batched"] is True
    assert read_state(state.path)["jobs"][0]["batched"] is True  # and in STATE_FILE

    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f)})
    assert r["json"]["jobs"][0]["batched"] is False


def test_url_transcribe_stores_batched_flag(state, _ws_module):
    ws = _ws_module
    r = asgi_call(ws, "POST", "/v1/url/transcribe",
                  {"url": "https://www.youtube.com/watch?v=abc", "batched": True})
    assert r["status"] == 200 and r["json"]["jobs"][0]["batched"] is True
    r = asgi_call(ws, "POST", "/v1/url/transcribe", {"url": "https://www.youtube.com/watch?v=abc"})
    assert r["json"]["jobs"][0]["batched"] is False


def test_upload_form_batched_flag(state, _ws_module):
    ws = _ws_module
    body = multipart({"batched": "true", "formats": "md"}, [("files", "clip.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["status"] == 200 and r["json"]["jobs"][0]["batched"] is True

    body = multipart({"batched": "false"}, [("files", "clip2.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["json"]["jobs"][0]["batched"] is False

    body = multipart({}, [("files", "clip3.mp3", b"ID3data")])  # field not sent — the default
    r = asgi_call(ws, "POST", "/v1/upload", multipart=body)
    assert r["json"]["jobs"][0]["batched"] is False


def test_audio_transcriptions_form_batched_reaches_transcribe(_ws_module, monkeypatch, state):
    ws = _ws_module
    seen = []

    def fake_transcribe(audio, model_name, *a, **kw):
        seen.append(kw.get("batched"))
        return [SimpleNamespace(start=0.0, end=1.0, text="тест")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe)
    body = multipart({"batched": "true"}, [("file", "a.mp3", b"ID3")])
    r = asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)
    assert r["status"] == 200 and r["json"] == {"text": "тест"}
    body = multipart({}, [("file", "b.mp3", b"ID3")])
    asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=body)
    assert seen == [True, False]


def test_url_endpoint_rejects_empty_and_non_http(state, _ws_module):
    ws = _ws_module
    for bad in ("", "   ", "ftp://example.com/a", "example.com/video"):
        r = asgi_call(ws, "POST", "/v1/url/transcribe", {"url": bad})
        assert r["status"] == 400, bad
    assert ws.JOBS == {}


def test_url_endpoint_accepts_encoded_cyrillic_and_splits_lines(state, _ws_module):
    ws = _ws_module
    enc = "https://disk.yandex.ru/d/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C?x=1#frag"
    r = asgi_call(ws, "POST", "/v1/url/transcribe",
                  {"url": f"{enc}\n  https://www.youtube.com/watch?v=abc&t=10  "})
    assert r["status"] == 200
    assert [j["path"] for j in r["json"]["jobs"]] == [enc, "https://www.youtube.com/watch?v=abc&t=10"]


def test_duplicate_url_requests_create_separate_jobs(state, _ws_module):
    ws = _ws_module
    body = {"url": "https://www.youtube.com/watch?v=same"}
    ids = [asgi_call(ws, "POST", "/v1/url/transcribe", body)["json"]["jobs"][0]["id"] for _ in range(2)]
    assert ids[0] != ids[1] and len(ws.JOBS) == 2


# ---------------------------------------------------------------- job service errors

def test_job_errors_passes_normal_return_value():
    with api._job_errors():
        value = 42
    assert value == 42


def test_job_errors_maps_not_found_to_404():
    with pytest.raises(HTTPException) as e:
        with api._job_errors():
            raise worker.JobNotFound("x")
    assert e.value.status_code == 404
    assert e.value.detail == "Job not found"
    # "from None": the service exception is not chained into the HTTP answer
    assert e.value.__cause__ is None
    assert e.value.__suppress_context__ is True


def test_job_errors_maps_conflict_to_409_with_same_text():
    msg = "Задача не идёт и не в очереди (статус done)"
    with pytest.raises(HTTPException) as e:
        with api._job_errors():
            raise worker.JobStateConflict(msg)
    assert e.value.status_code == 409
    assert e.value.detail == msg
    assert e.value.__cause__ is None


@pytest.mark.parametrize("exc", [KeyError("k"), ValueError("v"), RuntimeError("plain"), LookupError("l")])
def test_job_errors_lets_other_exceptions_through_unchanged(exc):
    """Only the two service errors are mapped; a plain RuntimeError or LookupError is not turned into HTTP."""
    with pytest.raises(type(exc)) as e:
        with api._job_errors():
            raise exc
    assert e.value is exc
    assert not isinstance(e.value, HTTPException)


def test_job_errors_does_not_swallow_http_exception():
    with pytest.raises(HTTPException) as e:
        with api._job_errors():
            raise HTTPException(400, "bad")
    assert e.value.status_code == 400 and e.value.detail == "bad"


def test_endpoint_wrong_key_is_401_before_job_lookup(monkeypatch):
    """check_auth runs first: with a key set, a missing job is not reported as 404."""
    from app import config
    monkeypatch.setattr(config, "API_KEY", "secret")
    with pytest.raises(HTTPException) as e:
        api.stop_job("ghost", authorization="Bearer wrong")
    assert e.value.status_code == 401


@pytest.mark.parametrize("method, path", [
    ("POST", "/v1/jobs/ghost/stop"), ("DELETE", "/v1/jobs/ghost?files=true"), ("POST", "/v1/jobs/ghost/rerun")])
def test_asgi_unknown_job_is_404_with_body(ws, method, path):
    res = asgi_request(ws, method, path)
    assert res["status"] == 404
    assert res["json"] == {"detail": "Job not found"}

def test_asgi_stop_done_job_409_exact_text(ws):
    _add_job("a-done", "done")
    res = asgi_request(ws, "POST", "/v1/jobs/a-done/stop")
    assert res["status"] == 409
    assert res["json"] == {"detail": CONFLICT_STOP_DONE}


def test_asgi_rerun_running_job_409_exact_text_cyrillic_is_utf8(ws):
    _add_job("a-run", "running")
    res = asgi_request(ws, "POST", "/v1/jobs/a-run/rerun")
    assert res["status"] == 409
    assert res["json"]["detail"] == CONFLICT_RERUN_RUNNING


def test_asgi_percent_encoded_unknown_id_is_404(ws):
    """A percent-encoded Cyrillic id is decoded by the server: unknown job -> 404, not a crash."""
    res = asgi_request(ws, "POST", "/v1/jobs/%D0%B7%D0%B0%D0%B4%D0%B0%D1%87%D0%B0/stop")
    assert res["status"] == 404
    assert res["json"] == {"detail": "Job not found"}


def test_asgi_encoded_job_id_matches_plain_id(ws):
    """Job id with a space, percent-encoded as %20, finds the job and gives the 409 (not 404)."""
    _add_job("my job", "done")
    res = asgi_request(ws, "POST", "/v1/jobs/my%20job/stop")
    assert res["status"] == 409
    assert res["json"] == {"detail": CONFLICT_STOP_DONE}


@pytest.mark.parametrize("fmt, ext", [("md", ".md"), ("json", ".json"), ("zip", ".zip")])
def test_job_result_folder_named_like_output_is_404(ws, tmp_path, fmt, ext):
    folder = tmp_path / ("result" + ext)
    folder.mkdir()
    _add_job("res-dir-" + fmt, "done", outputs=[str(folder)])
    res = asgi_request(ws, "GET", f"/v1/jobs/res-dir-{fmt}/result", query=f"fmt={fmt}")
    assert res["status"] == 404
    assert res["json"] == {"detail": f"No {fmt} output for this job"}


def test_job_result_missing_file_is_404(ws, tmp_path):
    _add_job("res-missing", "done", outputs=[str(tmp_path / "gone.md")])
    res = asgi_request(ws, "GET", "/v1/jobs/res-missing/result")
    assert res["status"] == 404
    assert res["json"] == {"detail": "No md output for this job"}


def test_job_result_not_done_is_404_result_not_ready(ws, tmp_path):
    f = tmp_path / "x.md"
    f.write_text("body", encoding="utf-8")
    _add_job("res-run", "running", outputs=[str(f)])
    res = asgi_request(ws, "GET", "/v1/jobs/res-run/result")
    assert res["status"] == 404
    assert res["json"] == {"detail": "Result not ready"}


def test_job_result_existing_file_is_served(ws, tmp_path):
    """Cyrillic file name, regular file: passes the result_files.is_file check and is returned (200)."""
    f = tmp_path / "расшифровка.md"
    f.write_text("текст", encoding="utf-8")
    _add_job("res-ok", "done", outputs=[str(f)])
    res = asgi_request(ws, "GET", "/v1/jobs/res-ok/result")
    assert res["status"] == 200
    assert res["body"].decode("utf-8") == "текст"


@pytest.mark.xfail(strict=True, reason="BUG: api.py job_result takes the first output with the ext "
                   "(next(...)) and does not skip a folder, so a folder named *.md listed first "
                   "hides the real result file and gives 404")
def test_job_result_folder_and_file_both_listed_picks_file(ws, tmp_path):
    """The folder with the ".md" name comes first; the real file behind it is still served."""
    folder = tmp_path / "a.md"
    folder.mkdir()
    real = tmp_path / "b.md"
    real.write_text("real", encoding="utf-8")
    _add_job("res-mix", "done", outputs=[str(folder), str(real)])
    res = asgi_request(ws, "GET", "/v1/jobs/res-mix/result")
    assert res["status"] == 200
    assert res["body"].decode("utf-8") == "real"


# ---------------------------------------------------------------- delete

def test_route_registered_for_delete_and_get(ws):
    routes = [r for r in ws.app.routes if isinstance(r, APIRoute) and r.path == "/v1/jobs/{job_id}"]
    methods = set().union(*(r.methods for r in routes))
    assert {"GET", "DELETE"} <= methods
    delete_route = next(r for r in routes if "DELETE" in r.methods)
    assert delete_route.endpoint is ws.delete_job


def test_api_key_required_when_set(ws, gate_jobs_delete, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    job, _ = enqueue_jobs_delete(ws, "auth.mp3")
    with pytest.raises(Exception) as e:
        ws.delete_job(job["id"], authorization=None)
    assert e.value.status_code == 401
    assert job["id"] in ws.JOBS

    with pytest.raises(Exception) as e:
        ws.delete_job(job["id"], authorization="Bearer wrong")
    assert e.value.status_code == 401

    with pytest.raises(Exception) as e:
        ws.delete_job(job["id"], authorization="secret")  # no Bearer scheme
    assert e.value.status_code == 401
    assert job["id"] in ws.JOBS

    assert ws.delete_job(job["id"], authorization="Bearer secret")["ok"] is True
    assert job["id"] not in ws.JOBS


def test_no_auth_needed_when_api_key_empty(ws, gate_jobs_delete, wait_for):
    job, _ = enqueue_jobs_delete(ws, "open.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    assert ws.delete_job(job["id"], authorization=None)["ok"] is True


# ---------------------------------------------------------------- local submit

def test_endpoint_missing_path_returns_404_with_text(tmp_path, fake):
    missing = str(tmp_path / "нет такой папки" / "file.mp3")
    with pytest.raises(HTTPException) as exc:
        call_endpoint(missing)
    assert exc.value.status_code == 404
    assert exc.value.detail == f"Path not found on server: {missing}"
    assert fake.calls == []


def test_endpoint_empty_folder_returns_404_with_text(tmp_path, fake):
    folder = tmp_path / "empty folder"
    folder.mkdir()
    with pytest.raises(HTTPException) as exc:
        call_endpoint(str(folder))
    assert exc.value.status_code == 404
    assert exc.value.detail == f"No audio/video files in folder: {folder}"
    assert fake.calls == [] and fake.prunes == []


def test_endpoint_file_returns_jobs_and_skipped(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    touch(tmp_path / "b.mp3")
    touch(tmp_path / "b.md", b"result")
    r = call_endpoint(str(tmp_path), recursive=False)
    assert len(r["jobs"]) == 1 and r["jobs"][0]["path"].endswith("a.mp3")
    assert len(r["skipped"]) == 1 and r["skipped"][0].endswith("b.mp3")


@pytest.mark.parametrize("blank", ["", "   "])
def test_endpoint_empty_path_is_not_scanned_as_cwd(tmp_path, fake, monkeypatch, blank):
    # Path("") is "." — an empty path used to scan the server's working folder
    monkeypatch.chdir(tmp_path)                # empty folder as cwd: expected 404 "Path not found"
    with pytest.raises(HTTPException) as exc:
        call_endpoint(blank)
    assert exc.value.status_code == 404
    assert exc.value.detail.startswith("Path not found on server")


@pytest.mark.parametrize("blank", ["", "   "])
def test_endpoint_blank_output_dir_means_next_to_the_audio(tmp_path, fake, monkeypatch, blank):
    # "   " used to pass `if req.output_dir` and write results into a folder named "   " in the server's cwd
    monkeypatch.chdir(tmp_path)
    audio = tmp_path / "rec" / "a.mp3"
    touch(audio)
    r = call_endpoint(str(audio), output_dir=blank)
    assert len(r["jobs"]) == 1
    assert fake.calls[0]["output_dir"] == str(audio.parent.resolve())


# ---------------------------------------------------------------- summary from a ready .md

def test_upload_endpoint_same_names_in_one_request_all_kept(ws, monkeypatch, tmp_path):
    """Shared save_upload: /v1/upload with three same-named files — three different files and three jobs."""
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"formats": "md"}, files=[("files", "a.wav", b"one"), ("files", "a.wav", b"two"),
                                                      ("files", "a.wav", b"three")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200
    paths = [Path(j["path"]) for j in r["json"]["jobs"]]
    assert len(set(paths)) == 3 and sorted(p.read_bytes() for p in paths) == [b"one", b"three", b"two"]
    assert paths[0].name == "a.wav" and all(p.suffix == ".wav" for p in paths)


# ---------------------------------------------------------------- summary from a ready .md

def test_md_job_result_plain_404_summary_200(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "res.md")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?fmt=md")["status"] == 404   # there is no transcript
    summ = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert summ["status"] == 200
    assert summ["body"] == (local_env.tmp / "summary_res.md").read_bytes()
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=json")["status"] == 404


def test_md_job_result_404_while_queued(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_r.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "waiting.md"), local_env.tmp, "ru")
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")["status"] == 404
    gate.set()
    assert ev.wait(10)


# ---------------------------------------------------------------- router registration

def test_no_method_and_path_pair_is_registered_twice(ws):
    seen = {}
    for r in _flat_api_routes(ws.app.routes):
        for method in r.methods:
            seen[(method, r.path)] = seen.get((method, r.path), 0) + 1
    assert ("POST", "/v1/summary/md") in seen  # the walk really reaches the included router
    assert [k for k, n in seen.items() if n > 1] == []


def test_summary_md_post_is_reachable_without_files(ws):
    # no files: the request reaches the endpoint and fails the form check (not 404 / 405)
    assert _asgi_status(ws.app, "POST", "/v1/summary/md") in (400, 422)


# ---------------------------------------------------------------- summaries through the text model

@pytest.mark.parametrize("extra,summary,lang", [
    ({"summary": True, "summary_lang": "ru"}, True, "ru"),
    ({"summary": True, "summary_lang": "fr"}, True, "en"),
    ({"summary": True}, True, "en"),
    ({"summary": True, "summary_lang": " RU "}, True, "ru"),  # case and spaces ignored
    ({"summary_lang": "ru"}, False, "ru"),                    # without the flag no summary is made
    ({}, False, "en"),
])
def test_url_endpoint_summary_fields(ws, extra, summary, lang):
    body = {"url": "https://example.com/a", **extra}
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body=body)
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is summary
    assert job["summary_lang"] == lang


def test_url_endpoint_summary_lang_null_is_422(ws):
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body={"url": "https://example.com/a", "summary": True,
                                                               "summary_lang": None})
    assert r["status"] == 422


def test_local_endpoint_summary_fields(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(api_batch_summary, "check_allowed_path", lambda p: None)
    f = tmp_path / "lec.mp3"
    f.write_bytes(b"ID3")
    r = asgi_call(ws, "POST", "/v1/local/transcribe",
                  json_body={"path": str(f), "formats": "md", "summary": True, "summary_lang": "ru"})
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is True and job["summary_lang"] == "ru"


def test_upload_endpoint_summary_fields_and_cyrillic_name(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"summary": "true", "summary_lang": "ru", "formats": "md"},
                            files=[("files", "Лекция 1.mp3", b"ID3data")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["summary"] is True and job["summary_lang"] == "ru"
    assert job["path"].endswith("Лекция 1.mp3")
    assert any(p.name == "Лекция 1.mp3" for p in (tmp_path / "inbox").rglob("*.mp3"))


def test_upload_endpoint_without_summary_fields(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"formats": "md"}, files=[("files", "a.mp3", b"ID3")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200
    assert r["json"]["jobs"][0]["summary"] is False


def test_result_summary_download_and_transcript_separation(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    jid = job["id"]
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "САММАРИ"
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result?fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "ТРАНСКРИПТ"  # the summary does not replace the transcript
    r = asgi_call(ws, "GET", f"/v1/jobs/{jid}/result")
    assert r["body"].decode("utf-8") == "ТРАНСКРИПТ"                       # fmt default — md


@pytest.mark.parametrize("path", [
    "/v1/jobs/{jid}/result?summary=1&fmt=srt",   # no summary in srt
    "/v1/jobs/{jid}/result?summary=1&fmt=json",  # no json summary
    "/v1/jobs/{jid}/result?summary=1&fmt=zip",
    "/v1/jobs/{jid}/result?fmt=json",            # no json transcript
])
def test_result_404_for_missing_kinds(ws, tmp_path, path):
    job = make_done_summary_job(ws, tmp_path)
    r = asgi_call(ws, "GET", path.format(jid=job["id"]))
    assert r["status"] == 404


def test_result_summary_404_when_job_has_no_summary(ws, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "lec.md").write_text("T", encoding="utf-8")
    job = put_job(ws, id="nosum", summary=False, output_dir=str(out), outputs=[str(out / "lec.md")])
    r = asgi_call(ws, "GET", "/v1/jobs/nosum/result?summary=1&fmt=md")
    assert r["status"] == 404
    assert asgi_call(ws, "GET", "/v1/jobs/nosum/result?fmt=md")["status"] == 200


def test_result_summary_404_while_not_done(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    with ws.JOBS_LOCK:
        ws.JOBS[job["id"]]["status"] = "running"
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 404


def test_result_unknown_job_404(ws):
    assert asgi_call(ws, "GET", "/v1/jobs/nope0000/result?summary=1&fmt=md")["status"] == 404


def test_result_summary_file_deleted_from_disk_404(ws, tmp_path):
    job = make_done_summary_job(ws, tmp_path)
    Path(job["summary_outputs"][0]).unlink()
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")["status"] == 404


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs

@pytest.mark.usefixtures("llm_srv")
@pytest.mark.parametrize("lang, target", [("ru", "ru"), ("en", "en"), ("fr", "auto"), ("auto", "auto"), (None, "auto")])
def test_url_endpoint_stores_asked_summary_language(ws, monkeypatch, lang, target):
    """summary_lang is stored as summary_target; no field (the API default) means "auto"."""
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    body = {"url": "https://example.com/v/1", "summary": True}
    if lang is not None:
        body["summary_lang"] = lang
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body=body)
    assert r["status"] == 200, r["body"]
    assert ws.JOBS[r["json"]["jobs"][0]["id"]]["summary_target"] == target


@pytest.mark.usefixtures("llm_srv")
@pytest.mark.parametrize("lang", ["fr", "auto"])
def test_local_endpoint_summary_lang_field_accepted(ws, monkeypatch, tmp_path, lang):
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe",
                  json_body={"path": str(f), "summary": True, "summary_lang": lang})
    assert r["status"] == 200, r["body"]
    assert ws.JOBS[r["json"]["jobs"][0]["id"]]["summary_target"] == "auto"


# ---------------------------------------------------------------- temp uploads

def test_transcriptions_success_leaves_tmp_dir_empty(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "clip.mp3")
    assert r["status"] == 200 and r["json"] == {"text": "тест"}
    assert transcribe_stubs.transcribed == ["AUDIO"]
    assert transcribe_stubs.existed == [True]              # the file existed while decoding
    assert transcribe_stubs.suffixes == [".mp3"]
    assert not Path(transcribe_stubs.paths[0]).exists()
    assert _listing(tmp_dir) == []


def test_transcriptions_decode_error_is_400_and_tmp_empty(ws, tmp_dir, transcribe_stubs, monkeypatch):
    audio_mod = importlib.import_module("app.transcription.audio")

    def bad_load(path):
        raise ValueError("bad header")

    monkeypatch.setattr(audio_mod, "load_audio", bad_load)
    r = _post_audio(ws, "clip.mp3", b"not audio")
    assert r["status"] == 400
    assert "Cannot decode audio: bad header" in r["body"].decode("utf-8")
    assert transcribe_stubs.transcribed == []              # Whisper never starts
    assert _listing(tmp_dir) == []


def test_transcriptions_unusable_tmp_dir_is_server_error_not_400(ws, tmp_dir, transcribe_stubs):
    # TMP_DIR is a file: creating the temp file fails before the upload is read. As on main this is a
    # server error (500 / the exception), not 400 "Cannot decode audio" blamed on the client's file.
    tmp_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.write_bytes(b"not a folder")
    try:
        r = _post_audio(ws, "clip.mp3", b"ID3")
    except OSError:
        return
    assert r["status"] == 500
    assert transcribe_stubs.transcribed == []


def test_transcriptions_cyrillic_name_keeps_suffix(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "Лекция 1.wav")
    assert r["status"] == 200
    assert transcribe_stubs.suffixes == [".wav"]
    assert _listing(tmp_dir) == []


def test_transcriptions_no_extension_uses_bin(ws, tmp_dir, transcribe_stubs):
    r = _post_audio(ws, "recording")
    assert r["status"] == 200
    assert transcribe_stubs.suffixes == [".bin"]
    assert _listing(tmp_dir) == []


def test_transcriptions_no_file_part_is_422_and_no_tmp_created(ws, tmp_dir, transcribe_stubs):
    r = asgi_call(ws, "POST", "/v1/audio/transcriptions", multipart=multipart({"model": "large-v3"}))
    assert r["status"] == 422
    assert not tmp_dir.exists()                            # validation fails before temp_upload runs


def test_transcriptions_bad_key_is_401_and_no_tmp_created(ws, tmp_dir, transcribe_stubs, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    r = _post_audio(ws, "clip.mp3")
    assert r["status"] == 401
    assert not tmp_dir.exists() and transcribe_stubs.paths == []


# ---------------------------------------------------------------- page

def test_root_route_returns_html_page(ws):
    routes = [r for r in ws.app.routes if isinstance(r, APIRoute) and r.path == "/"]
    assert routes and "GET" in routes[0].methods
    assert routes[0].endpoint is ws.web_page
    assert ws.web_page() == ws.WEB_PAGE  # response_class=HTMLResponse wraps the string
    assert ws.WEB_PAGE.startswith("<!DOCTYPE html>")


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue

@pytest.mark.usefixtures("_isolate")
def test_cookies_rejects_non_local_client(ws):
    r = post_cookies(ws, [ck()], client=("192.168.1.20", 5555))
    assert r["status"] == 403


@pytest.mark.usefixtures("_isolate")
def test_cookies_rejects_missing_client(ws):
    r = call(ws, "POST", "/v1/cookies", {"cookies": [ck()]}, client=None,
             headers=[("origin", ORIGIN)])
    assert r["status"] == 403


@pytest.mark.usefixtures("_isolate")
def test_cookies_accepts_ipv6_loopback(ws):
    assert post_cookies(ws, [ck()], client=("::1", 5555))["status"] == 200


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize("origin", [
    None,
    "",
    "https://www.youtube.com",
    "chrome-extension://" + "a" * 32,
    ORIGIN + "/",
    ORIGIN.upper(),
    "chrome-extension://piofoippdcapfejdhdenldhoocpifhka.evil",
])
def test_cookies_rejects_foreign_origin(ws, origin):
    r = post_cookies(ws, [ck()], origin=origin)
    assert r["status"] == 403
    assert not Path(config.COOKIES_FILE).exists()


@pytest.mark.usefixtures("_isolate")
def test_cookies_409_when_cookies_file_disabled(ws, monkeypatch):
    monkeypatch.setattr(config, "COOKIES_FILE", "")
    assert post_cookies(ws, [ck()])["status"] == 409


@pytest.mark.usefixtures("_isolate")
def test_cookies_422_without_sign_in_keeps_previous_file(ws):
    Path(config.COOKIES_FILE).write_text("OLD SESSION\n", encoding="utf-8")
    r = post_cookies(ws, [ck(name="PREF", value="x")])
    assert r["status"] == 422
    assert Path(config.COOKIES_FILE).read_text(encoding="utf-8") == "OLD SESSION\n"


@pytest.mark.usefixtures("_isolate")
def test_cookies_422_for_empty_list(ws):
    assert post_cookies(ws, [])["status"] == 422


@pytest.mark.usefixtures("_isolate")
def test_cookies_google_sapisid_does_not_count_as_sign_in(ws):
    r = post_cookies(ws, [ck(domain=".google.com", name="SAPISID")])
    assert r["status"] == 422


@pytest.mark.usefixtures("_isolate")
def test_cookies_keeps_only_youtube_domains(ws):
    cookies = [
        ck(domain=".youtube.com", name="LOGIN_INFO", value="a"),
        ck(domain="www.youtube.com", name="PREF", value="b"),
        ck(domain=".google.com", name="SAPISID", value="c"),
        ck(domain=".evil-youtube.com", name="SAPISID", value="d"),
        ck(domain="youtube.com.evil.net", name="SAPISID", value="e"),
        ck(domain="notyoutube.com", name="SAPISID", value="f"),
    ]
    r = post_cookies(ws, cookies)
    assert r["status"] == 200 and r["json"]["cookies"] == 2
    lines = Path(config.COOKIES_FILE).read_text(encoding="utf-8").splitlines()
    assert lines[0] == COOKIE_LINE_MARK
    body = "\n".join(lines[1:])
    assert "evil" not in body and "google" not in body and "notyoutube" not in body
    assert "LOGIN_INFO" in body and "PREF" in body


@pytest.mark.usefixtures("_isolate")
def test_cookies_uppercase_domain_is_kept(ws):
    r = post_cookies(ws, [ck(domain=".YouTube.COM", name="LOGIN_INFO")])
    assert r["status"] == 200 and r["json"]["cookies"] == 1


@pytest.mark.usefixtures("_isolate")
def test_cookies_netscape_format_and_flags(ws):
    cookies = [ck(domain=".youtube.com", name="LOGIN_INFO", value="v", path="/", secure=True,
                  expires=1893456000.7),
               ck(domain="www.youtube.com", name="PREF", value="p", secure=False, expires=0)]
    assert post_cookies(ws, cookies)["status"] == 200
    lines = Path(config.COOKIES_FILE).read_text(encoding="utf-8").split("\n")
    assert lines[0] == COOKIE_LINE_MARK
    assert lines[1] == ".youtube.com\tTRUE\t/\tTRUE\t1893456000\tLOGIN_INFO\tv"
    assert lines[2] == "www.youtube.com\tFALSE\t/\tFALSE\t0\tPREF\tp"
    assert lines[-1] == ""


@pytest.mark.usefixtures("_isolate")
def test_cookies_cyrillic_value_round_trips_utf8(ws):
    assert post_cookies(ws, [ck(value="сессия-ёж")])["status"] == 200
    assert "сессия-ёж" in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


@pytest.mark.usefixtures("_isolate")
def test_cookies_very_long_value_is_accepted(ws):
    big = "x" * 20000
    assert post_cookies(ws, [ck(value=big)])["status"] == 200
    assert big in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "a\tb", "a\x00b", "a\x7fb", "a\x1bb"])
def test_cookies_control_characters_do_not_inject_lines(ws, bad):
    injected = ck(domain=".youtube.com", name="JUNK", value=bad)
    r = post_cookies(ws, [ck(), injected])
    assert r["status"] == 200 and r["json"]["cookies"] == 1
    text = Path(config.COOKIES_FILE).read_text(encoding="utf-8")
    assert "JUNK" not in text and "evil" not in text


@pytest.mark.usefixtures("_isolate")
def test_cookies_control_char_in_name_or_path_is_dropped(ws):
    cookies = [ck(), ck(name="BAD\nNAME", value="v"), ck(path="/x\ny", name="OKN")]
    r = post_cookies(ws, cookies)
    assert r["status"] == 200 and r["json"]["cookies"] == 1
    assert "BAD" not in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


@pytest.mark.usefixtures("_isolate")
def test_cookies_empty_name_is_skipped(ws):
    r = post_cookies(ws, [ck(name="", value="v"), ck()])
    assert r["status"] == 200 and r["json"]["cookies"] == 1


@pytest.mark.usefixtures("_isolate")
def test_cookies_write_leaves_no_temp_files(ws, tmp_path):
    assert post_cookies(ws, [ck()])["status"] == 200
    assert post_cookies(ws, [ck(value="second")])["status"] == 200
    names = sorted(p.name for p in tmp_path.iterdir())
    assert not [n for n in names if n.endswith(".tmp")]
    assert "second" in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


@pytest.mark.usefixtures("_isolate")
def test_cookies_overwrites_previous_file_on_success(ws):
    Path(config.COOKIES_FILE).write_text("OLD\n", encoding="utf-8")
    assert post_cookies(ws, [ck(value="new")])["status"] == 200
    text = Path(config.COOKIES_FILE).read_text(encoding="utf-8")
    assert "OLD" not in text and "new" in text


@pytest.mark.usefixtures("_isolate")
def test_cookies_releases_only_jobs_waiting_for_cookies(ws):
    put_job_youtube_block(ws, youtube_job("ck1", retry_at=time.time() + 3600, need_cookies=True, block_retries=1,
                            stage="x"))
    put_job_youtube_block(ws, youtube_job("ck2", retry_at=time.time() + 3600, need_cookies=False, block_retries=1))
    put_job_youtube_block(ws, youtube_job("ck3", status="stopped", need_cookies=True))
    r = post_cookies(ws, [ck()])
    assert r["status"] == 200
    assert r["json"]["released"] == ["ck1"]
    assert "retry_at" not in ws.JOBS["ck1"] and ws.JOBS["ck1"]["stage"] == ""
    assert ws.JOBS["ck2"].get("retry_at") and ws.JOBS["ck3"]["status"] == "stopped"
    assert store.JOB_QUEUE.get_nowait() == "ck1"


@pytest.mark.usefixtures("_isolate")
def test_cookies_does_not_echo_cookie_values(ws):
    r = post_cookies(ws, [ck(value="SECRET-VALUE-123")])
    assert "SECRET-VALUE-123" not in json.dumps(r["json"])


@pytest.mark.usefixtures("_isolate")
def test_cookies_infinite_expires_is_not_server_error(ws):
    r = post_cookies(ws, [ck(expires=float("inf"))])
    assert r["status"] != 500


@pytest.mark.usefixtures("_isolate")
def test_cookies_not_signed_in_does_not_release_jobs(ws):
    put_job_youtube_block(ws, youtube_job("ck4", retry_at=time.time() + 3600, need_cookies=True))
    assert post_cookies(ws, [ck(name="PREF")])["status"] == 422
    assert ws.JOBS["ck4"].get("retry_at")


@pytest.mark.usefixtures("_isolate")
def test_health_reports_cookies_presence(ws, monkeypatch, tmp_path):
    assert ws.health()["youtube_cookies"] is False
    Path(config.COOKIES_FILE).write_text("x", encoding="utf-8")
    assert ws.health()["youtube_cookies"] is True
