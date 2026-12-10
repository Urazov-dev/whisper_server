"""Job service errors (worker.JobNotFound / worker.JobStateConflict) and their HTTP mapping in app/api.py
(_job_errors: 404 "Job not found", 409 with the user text), plus job_result 404 for a folder or missing file.

Offline: no network, no model. httpx is not installed, so the ASGI app is called directly (asgi_request helper).
Jobs are placed into store.JOBS by hand; only conflict and not-found paths are used, so nothing is queued
on the real JOB_QUEUE (the background worker would pick such a job up)."""
import ast
import asyncio
import importlib
import json
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi import HTTPException

from app.jobs import store

api = importlib.import_module("app.api")
worker = importlib.import_module("app.jobs.worker")
WORKER_PATH = Path(worker.__file__)

CONFLICT_STOP_DONE = "Задача не идёт и не в очереди (статус done)"
CONFLICT_RERUN_RUNNING = ("Запустить снова можно только завершённую, остановленную задачу "
                          "или с ошибкой (статус running)")


def _add_job(job_id, status, **extra):
    """Puts a minimal job dict into the shared list (the same dict object the endpoints read)."""
    job = {"id": job_id, "status": status, "outputs": [], "stage": "", "path": "x.mp3"}
    job.update(extra)
    with store.JOBS_LOCK:
        store.JOBS[job_id] = job
    return job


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


# ---------------------------------------------------------------- worker: exceptions and texts

def test_exception_classes_have_expected_bases():
    assert issubclass(worker.JobNotFound, LookupError)
    assert issubclass(worker.JobStateConflict, RuntimeError)
    # the two must not be HTTP errors and must not be confused with each other
    assert not issubclass(worker.JobNotFound, worker.JobStateConflict)
    assert not issubclass(worker.JobStateConflict, LookupError)


def test_worker_module_does_not_import_fastapi():
    """AST check: app/jobs/worker.py must not import fastapi (or starlette) nor name HTTPException."""
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    bad = [m for m in imported if m.split(".")[0] in ("fastapi", "starlette")]
    assert bad == []
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "HTTPException" not in names


@pytest.mark.parametrize("func", ["delete", "stop", "rerun"])
def test_unknown_job_raises_job_not_found(func):
    with pytest.raises(worker.JobNotFound) as e:
        getattr(worker, func)("no-such-job")
    assert e.value.args == ("no-such-job",)


@pytest.mark.parametrize("job_id", ["", "з" * 50, "job with spaces", "../../etc"])
def test_unknown_job_not_found_for_odd_ids(job_id):
    """Empty, Cyrillic, spaces and traversal-like ids are simply unknown: JobNotFound, nothing created."""
    with pytest.raises(worker.JobNotFound):
        worker.stop(job_id)
    assert job_id not in store.JOBS


@pytest.mark.parametrize("status", ["stopped", "error", "done"])
def test_stop_of_finished_job_raises_conflict_with_text(status):
    _add_job("j-" + status, status)
    with pytest.raises(worker.JobStateConflict) as e:
        worker.stop("j-" + status)
    assert str(e.value) == f"Задача не идёт и не в очереди (статус {status})"
    assert store.JOBS["j-" + status]["status"] == status  # state untouched


def test_stop_done_job_text_is_exact():
    _add_job("d1", "done")
    with pytest.raises(worker.JobStateConflict) as e:
        worker.stop("d1")
    assert str(e.value) == CONFLICT_STOP_DONE


def test_rerun_of_running_job_raises_conflict_with_text():
    _add_job("r1", "running")
    with pytest.raises(worker.JobStateConflict) as e:
        worker.rerun("r1")
    assert str(e.value) == CONFLICT_RERUN_RUNNING
    assert store.JOBS["r1"]["status"] == "running"


def test_rerun_of_queued_job_without_retry_raises_conflict():
    _add_job("q1", "queued")  # no retry_at: not "waiting for YouTube", so it is a conflict
    with pytest.raises(worker.JobStateConflict) as e:
        worker.rerun("q1")
    assert str(e.value).endswith("(статус queued)")


def test_delete_missing_is_not_conflict():
    """delete has no conflict path: an unknown id is JobNotFound, never JobStateConflict."""
    with pytest.raises(worker.JobNotFound):
        worker.delete("ghost", files=True)


# ---------------------------------------------------------------- api: _job_errors mapping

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


# ---------------------------------------------------------------- api: endpoints (direct call)

def test_stop_endpoint_unknown_job_is_404_direct():
    with pytest.raises(HTTPException) as e:
        api.stop_job("ghost", authorization=None)
    assert e.value.status_code == 404
    assert e.value.detail == "Job not found"


def test_delete_endpoint_unknown_job_is_404_direct():
    with pytest.raises(HTTPException) as e:
        api.delete_job("ghost", files=True, authorization=None)
    assert e.value.status_code == 404 and e.value.detail == "Job not found"


def test_rerun_endpoint_unknown_job_is_404_direct():
    with pytest.raises(HTTPException) as e:
        api.rerun_job("ghost", authorization=None)
    assert e.value.status_code == 404 and e.value.detail == "Job not found"


def test_stop_endpoint_done_job_is_409_with_text_direct():
    _add_job("e-done", "done")
    with pytest.raises(HTTPException) as e:
        api.stop_job("e-done", authorization=None)
    assert e.value.status_code == 409
    assert e.value.detail == CONFLICT_STOP_DONE


def test_rerun_endpoint_running_job_is_409_with_text_direct():
    _add_job("e-run", "running")
    with pytest.raises(HTTPException) as e:
        api.rerun_job("e-run", authorization=None)
    assert e.value.status_code == 409
    assert e.value.detail == CONFLICT_RERUN_RUNNING


def test_endpoint_wrong_key_is_401_before_job_lookup(monkeypatch):
    """check_auth runs first: with a key set, a missing job is not reported as 404."""
    from app import config
    monkeypatch.setattr(config, "API_KEY", "secret")
    with pytest.raises(HTTPException) as e:
        api.stop_job("ghost", authorization="Bearer wrong")
    assert e.value.status_code == 401


# ---------------------------------------------------------------- ASGI app: status codes and bodies

def test_asgi_stop_unknown_job_404_body(ws):
    res = asgi_request(ws, "POST", "/v1/jobs/ghost/stop")
    assert res["status"] == 404
    assert res["json"] == {"detail": "Job not found"}


def test_asgi_delete_unknown_job_404_body(ws):
    res = asgi_request(ws, "DELETE", "/v1/jobs/ghost?files=true")
    assert res["status"] == 404
    assert res["json"] == {"detail": "Job not found"}


def test_asgi_rerun_unknown_job_404_body(ws):
    res = asgi_request(ws, "POST", "/v1/jobs/ghost/rerun")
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


# ---------------------------------------------------------------- job_result: folder or missing file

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
