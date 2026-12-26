"""app/jobs/worker.py: the job worker and the stop / rerun / delete services, YouTube block retries."""

import ast
import asyncio
import copy
import json
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app import config
from app.errors.job_errors import JobStopped, YtBlocked
from app.jobs import md_summary, runners, store, url_job, worker, worker as worker_mod
from app.jobs.store import JOB_EVENTS, JOBS, JOBS_LOCK
from app.transcription import audio as audio_mod, models as models_mod, transcribe as transcribe_mod
from helpers import (
    AUDIO,
    CONFLICT_RERUN_RUNNING,
    ORIG_RUN_LOCAL,
    WS,
    CountingEngine,
    FakeManager_summary,
    MgrFake,
    _add_job,
    _block_run,
    _idle_worker,
    _isolate,
    _real_runners,
    _wait_status,
    _ws_module,
    asgi_call,
    call,
    deferred_job,
    drain,
    enqueue,
    enqueue_jobs_delete,
    enqueue_local,
    enqueue_md,
    fake_transcribe_summary,
    gate,
    gate_jobs_delete,
    hold_audio,
    http_delete,
    inbox,
    isolated,
    job_dict_stop_rerun,
    llm_srv,
    local_env,
    make_url_job,
    md_file,
    parked,
    put_job,
    put_job_youtube_block,
    read_state,
    real_runners,
    rerun,
    run_worker,
    scripted_transcribe,
    scripts,
    sleep_download,
    state_stop_rerun,
    status_of,
    stop,
    url_env,
    url_items,
    url_job_dict,
    wait_status,
    wait_status_stop_download,
    wait_until as wait_until_stop_download,
    worker as worker_job_service_errors,
    worker_stop_download,
    worker_stop_rerun,
    youtube_job,
)

WORKER_PATH = Path(worker_job_service_errors.__file__)


def hold_chat(llm):
    """The summary is held at the start of the llama-server stream until the test releases it. Returns (entered, release)."""
    entered, release = threading.Event(), threading.Event()

    def hook():
        entered.set()
        release.wait(10)

    llm.before_stream = hook
    return entered, release


def _hammer(n, fn):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return [f.result() for f in [ex.submit(fn) for _ in range(n)]]


STOP_ALL = "/v1/jobs/stop-all"


class CountMgr(MgrFake):
    """MgrFake that counts loads (acquire) and unload calls; unload returns the list of unloaded models."""

    def __init__(self, model=None, unload_result=("large-v3",)):
        super().__init__(model)
        self.acquired = []
        self._unload_result = list(unload_result)

    def acquire(self, name):
        self.acquired.append(name)
        return super().acquire(name)

    def unload(self, *a, **kw):
        self.unloads += 1
        return list(self._unload_result)


def _use_mgr(monkeypatch, ws, model=None, unload_result=("large-v3",)):
    m = CountMgr(model, unload_result)
    monkeypatch.setattr(models_mod, "manager", m)
    return m


def _call(ws, method, path, json_body=None, authorization=None):
    """A request to the ASGI app without a server; an Authorization header may be passed."""
    body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
    if authorization is not None:
        headers.append((b"authorization", authorization.encode("latin-1")))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 5555),
        "server": ("testserver", 80),
    }
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    try:
        resp["json"] = json.loads(resp["body"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        resp["json"] = None
    return resp


def stop_all(ws, authorization=None):
    return _call(ws, "POST", STOP_ALL, authorization=authorization)


def gate_engine(n=5):
    """CountingEngine: on segment 1 it signals reached and waits for gate — the job "runs" until the test releases it."""
    reached, gate = threading.Event(), threading.Event()

    def on_yield(i):
        if i == 1:
            reached.set()
            gate.wait(5)

    return CountingEngine(n=n, on_yield=on_yield), reached, gate


def _local(tmp, jid, status="queued", **kw):
    return job_dict_stop_rerun(
        jid, path=str(tmp / f"{jid}.mp3"), output_dir=str(tmp / "out" / jid), status=status, **kw
    )


def _sentinel_runner(monkeypatch, ws):
    """End-of-queue marker: the 'sentinel' job is done at once; the others run the real run_local_job."""

    def run(job):
        if job["id"] == "sentinel":
            job.update(status="done", progress=100)
            return
        ORIG_RUN_LOCAL(job)

    monkeypatch.setattr(runners, "run_local_job", run)


def _wait_worker_idle(ws):
    """The shared worker may still be finishing the previous test's job — wait so it has no effect."""
    for _ in range(200):
        if not any(j["status"] in ("running", "queued") for j in ws.JOBS.values()):
            break
        time.sleep(0.05)
    time.sleep(0.3)  # the worker may have marked the job done but not yet reached the unload in finally


def _state(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    return q


def _done_with_leftovers(ws, tmp_path, **kw):
    md = tmp_path / "out" / "lec.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("old", encoding="utf-8")
    base = dict(
        id="dn1",
        status="done",
        started="2026-12-01T10:00:00",
        resumed=1,
        progress=100,
        outputs=[str(md)],
        summary_outputs=[str(md)],
        planned_outputs=[str(md)],
        errors=["x"],
        items_done=3,
        summary_error="old error",
        output_dir=str(md.parent),
        transcript_done={"outputs": [str(md)], "stem": "lec", "info": {}},
        resume={"done": ["k"]},
        reruns=0,
        error=None,
        finished="2026-12-01T10:05:00",
    )
    base.update(kw)
    return put_job(ws, **base)


def _finish_url(ws, url_env, wait_for, job):
    wait_for(lambda: job["status"] in ("done", "error", "stopped"))
    assert job["status"] == "done", job.get("error")


def _settled(job, *gone):
    """The run finished successfully and the previous result was deleted: replaces is cleared at the start of the deletion, so
    also wait for the files/folders that must disappear (gone) to be absent."""
    return job["status"] == "done" and "replaces" not in job and all(not Path(p).exists() for p in gone)


def _spy_old(ws, monkeypatch, paths):
    """Before each transcription records whether the previous files are in place: they are not touched during the run."""
    seen = []
    real = transcribe_mod.transcribe_audio

    def spy(*a, **kw):
        seen.append([Path(p).is_file() for p in paths])
        return real(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", spy)
    return seen


def _done_local(ws, tmp_path, **kw):
    """A finished local job "ld1" with one previous .md (as after a successful run)."""
    md = tmp_path / "out" / "lec.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("old transcript", encoding="utf-8")
    audio = tmp_path / "lec.mp3"
    audio.write_bytes(b"x")
    base = dict(
        id="ld1",
        kind="local",
        path=str(audio),
        status="done",
        summary=False,
        formats=["md"],
        output_dir=str(md.parent),
        outputs=[str(md)],
        started="2026-12-01T10:00:00",
        resumed=0,
        progress=100,
        language="ru",
        task="transcribe",
        model="large-v3",
        prompt=None,
        prompt_source=None,
        hotwords=None,
        hotwords_source=None,
        vad_filter=True,
        overwrite=False,
        batched=False,
        source="local",
        items_done=0,
        interrupts=0,
        reruns=0,
        error=None,
        summary_outputs=[],
        errors=[],
    )
    base.update(kw)
    return md, put_job(ws, **base)


def _stopping_transcribe(ws, job):
    def stop(*a, **kw):
        job["stop_requested"] = True  # like "Stop" during transcription
        raise ws.JobStopped()

    return stop


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Private queue and state file; unload calls are recorded instead of run; drop_replaced is recorded."""
    calls = {"model_unload": 0, "llm_unload": 0, "drop": [], "deleted": []}
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(
        worker.models.manager, "unload", lambda *a, **k: calls.__setitem__("model_unload", calls["model_unload"] + 1)
    )
    monkeypatch.setattr(worker, "unload_llm_async", lambda: calls.__setitem__("llm_unload", calls["llm_unload"] + 1))
    monkeypatch.setattr(store, "delete_job_files", lambda j: calls["deleted"].append(j["id"]))
    monkeypatch.setattr(worker, "drop_replaced", lambda j: calls["drop"].append(j["id"]))
    with JOBS_LOCK:
        JOBS.clear()
    yield calls
    with JOBS_LOCK:
        JOBS.clear()


def job(jid="w1", status="running", **kw):
    base = {"id": jid, "status": status, "kind": "local", "path": f"C:\\media\\{jid}.mp3", "progress": 0}
    base.update(kw)
    return base


def put_live(j):
    with JOBS_LOCK:
        JOBS[j["id"]] = j
        JOB_EVENTS[j["id"]] = threading.Event()
    return JOB_EVENTS[j["id"]]


def recorder(monkeypatch, status=None, extra=None, raise_exc=None):
    """Replaces runners.run_local_job; sets the status it is told to and records the job it got."""
    seen = []

    def run(j):
        seen.append(j["id"])
        if raise_exc is not None:
            raise raise_exc
        if status:
            j["status"] = status
        j.update(extra or {})

    monkeypatch.setattr(runners, "run_local_job", run)
    return seen


def wait_until(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


# ---------------------------------------------------------------- deferred summary jobs (variant A)


def test_delete_deferred_queued_job_with_files_removes_transcript(ws, local_env):
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del1")
    assert md.is_file()
    res = worker_mod.delete("del1", files=True)
    assert res["was"] == "queued" and res["deleted"] >= 1 and "pending" not in res
    assert not md.exists()
    assert "del1" not in ws.JOBS


def test_delete_deferred_job_without_files_keeps_transcript(ws, local_env):
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del2")
    res = worker_mod.delete("del2", files=False)
    assert res["deleted"] == 0 and md.is_file()
    assert "del2" not in ws.JOBS


def test_delete_deferred_job_releases_wait_request(ws, local_env):
    """✕ on a deferred job also releases the waiting request (wait=true), otherwise it hangs forever."""
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del3")
    ev = threading.Event()
    store.JOB_EVENTS["del3"] = ev
    worker_mod.delete("del3", files=False)
    assert ev.is_set()


def test_plain_job_between_summary_jobs_is_transcribed_before_summaries(ws, local_env, monkeypatch):
    """Queue: alpha(summary), beta(summary), plain(no summary). The alpha summary does not start until plain is transcribed."""
    _idle_worker(ws)
    local_env.unloads.clear()
    base = fake_transcribe_summary(local_env.gates, local_env.calls)
    snap = {}

    def spy(*a, **kw):
        if "plain" in kw.get("label", ""):
            snap["llm_before_plain"] = list(local_env.llm.requests)
        return base(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", spy)
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate
    ja, ea = enqueue_local(ws, local_env, "alpha.mp3")
    jb, eb = enqueue_local(ws, local_env, "beta.mp3")
    jp, ep = enqueue_local(ws, local_env, "plain.mp3", summary=False)
    gate.set()
    assert ea.wait(10) and ja["status"] == "done", ja.get("error")
    assert eb.wait(10) and jb["status"] == "done", jb.get("error")
    assert ep.wait(10) and jp["status"] == "done", jp.get("error")
    assert snap.get("llm_before_plain") == []  # summaries have not started yet
    names = [c.split(" ", 2)[2] for c in local_env.calls]
    assert names == ["alpha.mp3", "beta.mp3", "plain.mp3"]  # transcription: all of them, summaries later
    assert "summary_deferred" not in ja and "summary_deferred" not in jb
    assert all(any(Path(x).name.startswith("summary_") for x in j["outputs"]) for j in (ja, jb))


def test_stop_last_deferred_job_unloads_text_model(ws, local_env, wait_for):
    _idle_worker(ws)
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"s1.mp3": ev1, "s2.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "s1.mp3")
    j2, e2 = enqueue_local(ws, local_env, "s2.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    worker_mod.stop(j2["id"])  # the second one is not transcribed yet — removed
    ev2.set()
    wait_for(lambda: j1["status"] == "done", timeout=10)
    local_env.unloads.clear()
    j3, e3 = enqueue_local(ws, local_env, "s3.mp3")
    assert e3.wait(10)
    assert local_env.unloads == [1]


# ---------------------------------------------------------------- delete with result files


def test_delete_done_without_files_keeps_results_and_reports_zero(ws, inbox, gate, wait_for, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    job, _ = enqueue(ws, inbox / "a.mp3", out_dir)
    wait_status(ws, wait_for, job["id"], "done")
    res = http_delete(ws, job["id"])
    assert res["status"] == 200
    assert res["json"] == {"ok": True, "removed": job["id"], "was": "done", "deleted": 0}
    assert (out_dir / "a.md").read_text(encoding="utf-8") == "результат"


def test_delete_done_with_files_removes_results_only(ws, inbox, gate, wait_for, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    src = tmp_path / "source.mp3"
    src.write_bytes(b"audio")
    job, _ = enqueue(ws, src, out_dir)
    wait_status(ws, wait_for, job["id"], "done")
    res = http_delete(ws, job["id"], query="files=true")
    assert res["status"] == 200
    assert res["json"]["deleted"] == 1
    assert not (out_dir / "source.md").exists()
    assert src.read_bytes() == b"audio"
    assert job["id"] not in ws.JOBS


def test_delete_error_job_with_files_removes_planned_outputs(ws, inbox, gate, wait_for, tmp_path):
    planned = tmp_path / "planned.md"
    planned.write_text("частичный", encoding="utf-8")
    job, _ = enqueue(ws, inbox / "boom.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "error")
    ws.JOBS[job["id"]]["planned_outputs"] = [str(planned)]
    res = http_delete(ws, job["id"], query="files=true")
    assert res["json"]["deleted"] == 1
    assert not planned.exists()


def test_delete_queued_with_files_never_runs_and_removes_old_results(ws, inbox, gate, wait_for, tmp_path):
    blocker, _ = enqueue(ws, inbox / "block-q.mp3", tmp_path)
    wait_status(ws, wait_for, blocker["id"], "running")
    old = tmp_path / "old-result.md"
    old.write_text("старый", encoding="utf-8")
    queued, ev = enqueue(ws, inbox / "queued-q.mp3", tmp_path)
    queued["outputs"] = [str(old)]  # the previous result of a job queued again
    res = http_delete(ws, queued["id"], query="files=true")
    assert res["json"]["was"] == "queued" and res["json"]["deleted"] == 1
    assert "pending" not in res["json"]
    assert not old.exists() and ev.is_set()
    gate.release.set()
    wait_status(ws, wait_for, blocker["id"], "done")
    assert queued["id"] not in gate.calls


def test_delete_with_files_requires_api_key_before_touching_disk(ws, inbox, gate, wait_for, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    out = tmp_path / "keep.md"
    out.write_text("x", encoding="utf-8")
    job, _ = enqueue(ws, inbox / "auth.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "done")
    ws.JOBS[job["id"]]["outputs"] = [str(out)]
    assert http_delete(ws, job["id"], query="files=true")["status"] == 401
    assert out.exists() and job["id"] in ws.JOBS
    res = http_delete(ws, job["id"], query="files=true", auth="Bearer secret")
    assert res["status"] == 200 and not out.exists()


def test_concurrent_delete_with_files_on_done_job_one_winner(ws, inbox, gate, wait_for, tmp_path):
    job, _ = enqueue(ws, inbox / "race.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "done")
    n = 6
    barrier = threading.Barrier(n)
    results = []

    def worker():
        barrier.wait()
        try:
            results.append(("ok", ws.delete_job(job["id"], files=True, authorization=None)))
        except Exception as e:
            results.append(("err", getattr(e, "status_code", None)))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sum(1 for r in results if r[0] == "ok") == 1
    assert sorted(r[1] for r in results if r[0] == "err") == [404] * (n - 1)
    assert not (tmp_path / "race.md").exists()


def test_two_jobs_sharing_output_name_delete_one_removes_other_result(ws, inbox, gate, wait_for, tmp_path):
    """Queueing the same file again: both jobs point to one lec.md.
    Deleting one with files must not erase the other's result (it stays in the list as done).

    BUG (expected behaviour): delete_job_files deletes a shared file without checking other jobs."""
    first, _ = enqueue(ws, inbox / "dup.mp3", tmp_path)
    wait_status(ws, wait_for, first["id"], "done")
    second, _ = enqueue(ws, inbox / "dup.mp3", tmp_path)
    wait_status(ws, wait_for, second["id"], "done")
    shared = tmp_path / "dup.md"
    assert ws.JOBS[first["id"]]["outputs"] == ws.JOBS[second["id"]]["outputs"] == [str(shared)]
    http_delete(ws, first["id"], query="files=true")
    assert second["id"] in ws.JOBS and shared.exists()


def test_delete_running_returns_pending_and_keeps_job_until_stop(ws, inbox, gate, wait_for, tmp_path):
    out = tmp_path / "block-r.md"
    out.write_text("x", encoding="utf-8")
    job, ev = enqueue(ws, inbox / "block-r.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    ws.JOBS[job["id"]]["outputs"] = [str(out)]
    res = http_delete(ws, job["id"])
    assert res["status"] == 200
    assert res["json"] == {"ok": True, "removed": job["id"], "was": "running", "pending": True}
    assert job["id"] in ws.JOBS and ws.JOBS[job["id"]]["stop_requested"] is True
    assert ws.JOBS[job["id"]]["pending_delete"] == {"files": False}
    assert not ev.is_set()
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="running job removed after its run ends")
    assert job["status"] == "removed"
    assert out.exists(), "без files=true результат остаётся на диске"
    wait_for(ev.is_set, msg="waiter released")  # the event is set after the job leaves JOBS


def test_running_job_removed_after_stop_event_set_and_files_deleted(ws, inbox, gate, wait_for, tmp_path):
    out = tmp_path / "block-f.md"
    out.write_text("x", encoding="utf-8")
    src = tmp_path / "block-f.mp3"
    job, ev = enqueue(ws, src, tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    ws.JOBS[job["id"]]["outputs"] = [str(out)]
    res = http_delete(ws, job["id"], query="files=true")
    assert res["json"]["pending"] is True
    assert ws.JOBS[job["id"]]["pending_delete"] == {"files": True}
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")
    assert not out.exists()
    # _finish_job removes the job first and pops / sets its event right after: wait, do not race
    wait_for(lambda: ev.is_set() and job["id"] not in ws.JOB_EVENTS, msg="waiter released")


def test_running_job_that_finishes_normally_is_still_removed(ws, inbox, gate, wait_for, tmp_path):
    """While DELETE was in progress the job became done (the segment reached the end) — it is removed anyway."""
    out = tmp_path / "block-d.md"
    job, _ = enqueue(ws, inbox / "block-d.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    http_delete(ws, job["id"], query="files=true")
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")
    assert not out.exists()
    assert "pending_delete" not in job


def test_running_job_that_fails_is_still_removed_with_files(ws, inbox, gate, wait_for, tmp_path, monkeypatch):
    def failing_run(job):
        gate.calls.append(job["id"])
        gate.release.wait(5)
        raise RuntimeError("сбой посреди прогона")

    monkeypatch.setattr(runners, "run_local_job", failing_run)
    job, _ = enqueue(ws, inbox / "fail.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    half = tmp_path / "half.md"
    half.write_text("h", encoding="utf-8")
    ws.JOBS[job["id"]]["planned_outputs"] = [str(half)]
    http_delete(ws, job["id"], query="files=true")
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")
    assert not half.exists()


def test_running_job_source_is_never_deleted(ws, inbox, gate, wait_for, tmp_path):
    src = inbox / "block-src.mp3"
    src.write_bytes(b"audio")
    job, _ = enqueue(ws, src, tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    ws.JOBS[job["id"]]["planned_outputs"] = [str(src)]  # a pathological case: the result equals the source
    http_delete(ws, job["id"], query="files=true")
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")
    assert src.read_bytes() == b"audio"


def test_pending_delete_hidden_from_api_views(ws, inbox, gate, wait_for, tmp_path):
    job, _ = enqueue(ws, inbox / "block-v.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    http_delete(ws, job["id"], query="files=true")
    listed = [j for j in ws.list_jobs(None) if j["id"] == job["id"]]
    assert len(listed) == 1
    assert listed[0]["status"] == "running"
    for k in ("pending_delete", "stop_requested"):
        assert k not in listed[0]
        assert k not in ws.get_job(job["id"], None)
    gate.release.set()


def test_second_delete_while_pending_stays_pending(ws, inbox, gate, wait_for, tmp_path):
    job, _ = enqueue(ws, inbox / "block-2.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    first = http_delete(ws, job["id"], query="files=true")
    second = http_delete(ws, job["id"], query="files=true")
    assert first["json"]["pending"] is second["json"]["pending"] is True
    assert ws.JOBS[job["id"]]["pending_delete"] == {"files": True}
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed once")
    assert http_delete(ws, job["id"])["status"] == 404


def test_stop_then_delete_running_job_removes_it(ws, inbox, gate, wait_for, tmp_path):
    """ "Stop" and then ✕ — the same stop; the deletion is not lost."""
    job, _ = enqueue(ws, inbox / "block-sd.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    assert ws.stop_job(job["id"], None)["was"] == "running"
    http_delete(ws, job["id"], query="files=true")
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")


def test_concurrent_stop_and_delete_running_job_is_consistent(ws, inbox, gate, wait_for, tmp_path):
    job, _ = enqueue(ws, inbox / "block-cc.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    errors = []

    def do_stop():
        try:
            ws.stop_job(job["id"], None)
        except Exception as e:  # 409 is acceptable if the job is already removed
            errors.append(getattr(e, "status_code", None))

    def do_delete():
        try:
            ws.delete_job(job["id"], files=True, authorization=None)
        except Exception as e:
            errors.append(getattr(e, "status_code", None))

    threads = [threading.Thread(target=do_stop), threading.Thread(target=do_delete)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert set(errors) <= {404, 409}
    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="removed")


def test_restart_during_pending_delete_does_not_resurrect_job(ws, inbox, gate, wait_for, tmp_path):
    """A job with a pending delete saved on disk (running + stop_requested + pending_delete).
    After a restart — the user already asked to delete it — it must not come back to the list.

    BUG: restore_jobs() moves it to "stopped" and clears stop_requested, but pending_delete stays;
    the job stays in the list and the files are not deleted."""
    job, _ = enqueue(ws, inbox / "block-rs.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "running")
    http_delete(ws, job["id"], query="files=true")
    store.save_jobs()
    saved_id = job["id"]
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    ws.restore_jobs()
    assert saved_id not in ws.JOBS


def test_restart_keeps_normal_stopped_job_with_its_results(ws, inbox, gate, wait_for, tmp_path):
    """Control: a stopped job without ✕ stays after a restart with its results."""
    out = tmp_path / "rs-keep.md"
    out.write_text("x", encoding="utf-8")
    job, _ = enqueue(ws, inbox / "rs-keep.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "done")
    ws.JOBS[job["id"]].update(outputs=[str(out)], status="stopped")
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    ws.restore_jobs()
    assert job["id"] in ws.JOBS and ws.JOBS[job["id"]]["status"] == "stopped"
    assert out.exists()


# ---------------------------------------------------------------- job service errors


def test_exception_classes_have_expected_bases():
    assert issubclass(worker_job_service_errors.JobNotFound, LookupError)
    assert issubclass(worker_job_service_errors.JobStateConflict, RuntimeError)
    # the two must not be HTTP errors and must not be confused with each other
    assert not issubclass(worker_job_service_errors.JobNotFound, worker_job_service_errors.JobStateConflict)
    assert not issubclass(worker_job_service_errors.JobStateConflict, LookupError)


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
    with pytest.raises(worker_job_service_errors.JobNotFound) as e:
        getattr(worker_job_service_errors, func)("no-such-job")
    assert e.value.args == ("no-such-job",)


@pytest.mark.parametrize("job_id", ["", "з" * 50, "job with spaces", "../../etc"])
def test_unknown_job_not_found_for_odd_ids(job_id):
    """Empty, Cyrillic, spaces and traversal-like ids are simply unknown: JobNotFound, nothing created."""
    with pytest.raises(worker_job_service_errors.JobNotFound):
        worker_job_service_errors.stop(job_id)
    assert job_id not in store.JOBS


@pytest.mark.parametrize("status", ["stopped", "error", "done"])
def test_stop_of_finished_job_raises_conflict_with_text(status):
    _add_job("j-" + status, status)
    with pytest.raises(worker_job_service_errors.JobStateConflict) as e:
        worker_job_service_errors.stop("j-" + status)
    assert str(e.value) == f"Задача не идёт и не в очереди (статус {status})"
    assert store.JOBS["j-" + status]["status"] == status  # state untouched


def test_rerun_of_running_job_raises_conflict_with_text():
    _add_job("r1", "running")
    with pytest.raises(worker_job_service_errors.JobStateConflict) as e:
        worker_job_service_errors.rerun("r1")
    assert str(e.value) == CONFLICT_RERUN_RUNNING
    assert store.JOBS["r1"]["status"] == "running"


def test_rerun_of_queued_job_without_retry_raises_conflict():
    _add_job("q1", "queued")  # no retry_at: not "waiting for YouTube", so it is a conflict
    with pytest.raises(worker_job_service_errors.JobStateConflict) as e:
        worker_job_service_errors.rerun("q1")
    assert str(e.value).endswith("(статус queued)")


def test_delete_missing_is_not_conflict():
    """delete has no conflict path: an unknown id is JobNotFound, never JobStateConflict."""
    with pytest.raises(worker_job_service_errors.JobNotFound):
        worker_job_service_errors.delete("ghost", files=True)


# ---------------------------------------------------------------- delete


def test_delete_done_job_removes_it(ws, gate_jobs_delete, wait_for):
    job, _ = enqueue_jobs_delete(ws, "ok.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    res = ws.delete_job(job["id"], authorization=None)
    assert res == {"ok": True, "removed": job["id"], "was": "done", "deleted": 0}
    assert job["id"] not in ws.JOBS
    with pytest.raises(Exception) as e:
        ws.get_job(job["id"], None)
    assert e.value.status_code == 404
    assert all(j["id"] != job["id"] for j in ws.list_jobs(None))


def test_delete_error_job(ws, gate_jobs_delete, wait_for):
    job, _ = enqueue_jobs_delete(ws, "boom.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "error", msg="job error")
    assert ws.delete_job(job["id"], authorization=None)["was"] == "error"
    assert job["id"] not in ws.JOBS


def test_delete_queued_job_sets_event_and_never_runs(ws, gate_jobs_delete, wait_for):
    blocker, _ = enqueue_jobs_delete(ws, "block-1.mp3")
    wait_for(lambda: status_of(ws, blocker["id"]) == "running", msg="blocker running")
    queued, ev = enqueue_jobs_delete(ws, "queued.mp3")
    assert status_of(ws, queued["id"]) == "queued"
    assert not ev.is_set()

    res = ws.delete_job(queued["id"], authorization=None)
    assert res["was"] == "queued"
    assert ev.is_set(), "threading.Event of a removed job must be set so waiters return"
    assert queued["id"] not in ws.JOB_EVENTS
    assert queued["id"] not in ws.JOBS

    gate_jobs_delete.release.set()
    after, _ = enqueue_jobs_delete(ws, "after.mp3")  # FIFO: the worker reaches the deleted job before this one
    wait_for(lambda: status_of(ws, after["id"]) == "done", msg="later job done")
    assert queued["id"] not in gate_jobs_delete.calls, "removed queued job must not be run by the worker"
    assert blocker["id"] in gate_jobs_delete.calls and after["id"] in gate_jobs_delete.calls


def test_delete_running_job_is_pending_then_removed_after_run(ws, gate_jobs_delete, wait_for):
    """A running job is not refused: it is stopped and removed after the stop."""
    job, _ = enqueue_jobs_delete(ws, "block-run.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "running", msg="job running")
    res = ws.delete_job(job["id"], authorization=None)
    assert res == {"ok": True, "removed": job["id"], "was": "running", "pending": True}
    assert job["id"] in ws.JOBS and ws.JOBS[job["id"]]["stop_requested"] is True

    gate_jobs_delete.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="job removed after run")
    assert job["status"] == "removed"


def test_second_delete_of_same_job_404(ws, gate_jobs_delete, wait_for):
    job, _ = enqueue_jobs_delete(ws, "twice.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    assert ws.delete_job(job["id"], authorization=None)["ok"] is True
    with pytest.raises(Exception) as e:
        ws.delete_job(job["id"], authorization=None)
    assert e.value.status_code == 404


def test_delete_one_job_leaves_others(ws, gate_jobs_delete, wait_for):
    a, _ = enqueue_jobs_delete(ws, "a.mp3")
    b, _ = enqueue_jobs_delete(ws, "b.mp3")
    wait_for(lambda: status_of(ws, a["id"]) == "done" and status_of(ws, b["id"]) == "done", msg="both done")
    ws.delete_job(a["id"], authorization=None)
    assert a["id"] not in ws.JOBS and b["id"] in ws.JOBS


def test_delete_keeps_result_files_on_disk(ws, gate_jobs_delete, wait_for, tmp_path):
    out = tmp_path / "result.md"
    out.write_text("текст", encoding="utf-8")
    job, _ = enqueue_jobs_delete(ws, "keep.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    ws.JOBS[job["id"]]["outputs"] = [str(out)]
    ws.delete_job(job["id"], authorization=None)
    assert out.read_text(encoding="utf-8") == "текст"


def test_concurrent_deletes_of_queued_job_only_one_wins(ws, gate_jobs_delete):
    blocker, _ = enqueue_jobs_delete(ws, "block-c.mp3")
    queued, _ = enqueue_jobs_delete(ws, "queued-c.mp3")
    n = 8
    barrier = threading.Barrier(n)
    results = []

    def worker():
        barrier.wait()
        try:
            results.append(("ok", ws.delete_job(queued["id"], authorization=None)))
        except Exception as e:  # HTTPException
            results.append(("err", getattr(e, "status_code", None)))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    oks = [r for r in results if r[0] == "ok"]
    assert len(oks) == 1
    assert sorted(r[1] for r in results if r[0] == "err") == [404] * (n - 1)
    gate_jobs_delete.release.set()


def test_removed_queued_job_gets_removed_status_and_health_ignores_it(ws, gate_jobs_delete, wait_for):
    """Review: a waiter with wait=true sees status=removed; /health does not count removed jobs."""
    blocker, _ = enqueue_jobs_delete(ws, "block_h.mp3")
    wait_for(lambda: status_of(ws, blocker["id"]) == "running", msg="blocker running")
    queued, ev = enqueue_jobs_delete(ws, "later_h.mp3")
    assert ws.health()["jobs_queued"] == 1
    res = ws.delete_job(queued["id"], authorization=None)
    assert res["was"] == "queued"
    assert queued["status"] == "removed"  # the same dict the waiter holds
    assert ev.is_set()
    assert ws.health()["jobs_queued"] == 0
    gate_jobs_delete.release.set()


# ---------------------------------------------------------------- summary from a ready .md


def test_stop_queued_md_never_runs(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_s.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "skip.md"), local_env.tmp, "ru")
    r = asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    assert r["status"] == 200 and r["json"]["was"] == "queued"
    assert job["status"] == "stopped"
    gate.set()
    time.sleep(0.3)  # the worker will reach the removed job
    assert job["status"] == "stopped"
    assert not (local_env.tmp / "summary_skip.md").exists()
    assert local_env.llm.requests == []


def test_stop_running_md_writes_nothing_and_unloads(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "stop_me.md")
    assert entered.wait(10)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")["status"] == 200
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped", job.get("error")
    assert not (local_env.tmp / "summary_stop_me.md").exists()
    assert local_env.mgr.unloads >= 1 and local_env.unloads == [1]


def test_stop_then_rerun_md_makes_summary(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "again.md")
    assert entered.wait(10)
    asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped"
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert (local_env.tmp / "summary_again.md").is_file()


def test_rerun_keeps_asked_summary_language(ws, local_env, wait_for):
    """A rerun keeps the language asked for (en), even when the .md header says ru."""
    _idle_worker(ws)
    p = md_file(local_env.tmp, "rr.md", "---\nlanguage: ru\n---\n# Лекция\n\nтекст\n".encode("utf-8"))
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "en")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert job["summary_target"] == "en" and job["summary_lang"] == "en"


def test_delete_done_md_with_files_removes_summary_keeps_source(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "del.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_del.md"
    assert summary.is_file()
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["deleted"] == 1
    assert not summary.exists()
    assert Path(job["path"]).is_file()  # the uploaded .md is left alone (like the audio source)
    assert job["id"] not in ws.JOBS


def test_delete_done_md_without_files_keeps_summary(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "keep.md")
    assert ev.wait(10) and job["status"] == "done"
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}")
    assert r["status"] == 200 and r["json"]["deleted"] == 0
    assert (local_env.tmp / "summary_keep.md").is_file()


def test_delete_queued_md_with_files_removes_nothing(ws, local_env, parked):
    _idle_worker(ws)
    p = md_file(local_env.tmp, "qdel.md")
    job, _ = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["was"] == "queued" and r["json"]["deleted"] == 0
    assert p.is_file() and job["id"] not in ws.JOBS


def test_delete_running_md_with_files_removes_old_summary_after_stop(ws, local_env, wait_for):
    """Rerun of a finished job, ✕ with files during the run: the previous summary is removed after the stop."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "rdel.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_rdel.md"
    assert summary.is_file()
    entered, release = hold_chat(local_env.llm)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    assert entered.wait(10)
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["pending"] is True
    release.set()
    local_env.llm.before_stream = None
    wait_for(lambda: job["id"] not in ws.JOBS, timeout=10, msg="removed after stop")
    assert not summary.exists()
    assert Path(job["path"]).is_file()


def test_stop_all_with_running_and_queued_md(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    j1, e1 = enqueue_md(local_env, "sa1.md")
    assert entered.wait(10)
    # the second is queued behind the first (the worker is busy with the first)
    j2, _ = md_summary.enqueue_md_summary(md_file(local_env.tmp, "sa2.md"), local_env.tmp, "ru", deferred=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopping"] == [j1["id"]] and r["json"]["stopped"] == [j2["id"]]
    assert local_env.mgr.unloads == 0 and local_env.unloads == []  # the worker unloads when it stops the running one
    release.set()
    local_env.llm.before_stream = None
    assert e1.wait(10) and j1["status"] == "stopped"
    wait_for(lambda: local_env.unloads == [1], timeout=10, msg="single LLM unload")
    assert local_env.mgr.unloads == 1
    assert not (local_env.tmp / "summary_sa1.md").exists() and not (local_env.tmp / "summary_sa2.md").exists()


def test_stop_all_queued_md_batch_unloads_once(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    fm = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", fm)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    jobs = [
        md_summary.enqueue_md_summary(md_file(tmp_path, n), tmp_path, "ru", deferred=True)[0]
        for n in ("b1.md", "b2.md", "b3.md")
    ]
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert sorted(r["json"]["stopped"]) == sorted(j["id"] for j in jobs)
    assert unloads == [1] and fm.unloads == 1


def test_stop_last_deferred_md_unloads_llm_only_when_last(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    a = md_summary.enqueue_md_summary(md_file(tmp_path, "s1.md"), tmp_path, "ru", deferred=True)[0]
    b = md_summary.enqueue_md_summary(md_file(tmp_path, "s2.md"), tmp_path, "ru", deferred=True)[0]
    assert asgi_call(ws, "POST", f"/v1/jobs/{a['id']}/stop")["status"] == 200
    assert unloads == []  # b still waits for the batch summary
    assert asgi_call(ws, "POST", f"/v1/jobs/{b['id']}/stop")["status"] == 200
    assert unloads == [1]  # the last deferred one is removed — the model is unloaded


# ---------------------------------------------------------------- stop while a link downloads


@pytest.mark.usefixtures("isolated")
def test_delete_running_with_files_removes_job_and_files(worker_stop_download, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "inbox" / "old" / "result.md"
    out.parent.mkdir(parents=True)
    out.write_text("old", encoding="utf-8")
    job = make_url_job("d1", status="queued", outputs=[str(out)])
    WS.JOBS["d1"] = job
    worker_stop_download.put("d1")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    r = WS.delete_job("d1", files=True)
    assert r["pending"] is True
    assert wait_status_stop_download("d1", ("removed",)) is None
    assert "d1" not in WS.JOBS
    wait_until_stop_download(lambda: not out.exists(), msg="result file deleted")  # files — after removal from the list
    assert seen["proc"].poll() is not None


@pytest.mark.usefixtures("isolated")
def test_delete_running_without_files_keeps_files(worker_stop_download, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "keep.md"
    out.write_text("keep", encoding="utf-8")
    WS.JOBS["d2"] = make_url_job("d2", status="queued", outputs=[str(out)])
    worker_stop_download.put("d2")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    assert WS.delete_job("d2", files=False)["pending"] is True
    wait_until_stop_download(lambda: "d2" not in WS.JOBS, msg="job removed")
    assert out.exists()


@pytest.mark.usefixtures("isolated")
def test_double_delete_does_not_cancel_files_flag(worker_stop_download, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    out = isolated / "twice.md"
    out.write_text("x", encoding="utf-8")
    WS.JOBS["d3"] = make_url_job("d3", status="queued", outputs=[str(out)])
    worker_stop_download.put("d3")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    WS.delete_job("d3", files=True)
    WS.delete_job("d3", files=False)  # a second click without the checkbox does not cancel "with files"
    wait_until_stop_download(lambda: not out.exists(), msg="result file deleted")


@pytest.mark.usefixtures("isolated")
def test_stop_running_twice_is_harmless(worker_stop_download, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rr"] = make_url_job("rr", status="queued")
    worker_stop_download.put("rr")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    assert WS.stop_job("rr")["was"] == "running"
    assert WS.stop_job("rr")["was"] == "running"
    assert wait_status_stop_download("rr", ("stopped",)) == "stopped"


@pytest.mark.usefixtures("isolated")
def test_stop_all_stops_queued_and_running(worker_stop_download, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["run1"] = make_url_job("run1", status="queued")
    WS.JOBS["wait1"] = make_url_job("wait1", status="queued", path="https://example.com/other")
    worker_stop_download.put("run1")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    r = WS.stop_all_jobs()
    assert "wait1" in r["stopped"] and "run1" in r["stopping"]
    assert WS.JOBS["wait1"]["status"] == "stopped"
    assert wait_status_stop_download("run1", ("stopped",)) == "stopped"


@pytest.mark.usefixtures("isolated")
def test_rerun_after_stopped_download_completes_in_same_folder(worker_stop_download, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rs"] = make_url_job("rs", status="queued")
    worker_stop_download.put("rs")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    WS.stop_job("rs")
    assert wait_status_stop_download("rs", ("stopped",)) == "stopped"
    # the worker clears stop_requested in its finally block, a moment after the status
    wait_until_stop_download(lambda: "stop_requested" not in WS.JOBS["rs"], msg="stop flag cleared")
    folder = WS.JOBS["rs"].get("output_dir")

    # second run: the audio downloads normally
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    WS.rerun_job("rs")
    assert wait_status_stop_download("rs", ("done",)) == "done"
    assert WS.JOBS["rs"]["reruns"] == 1
    assert WS.JOBS["rs"]["output_dir"] == folder  # the same results folder
    assert (Path(folder) / "Лекция 1.md").exists()


@pytest.mark.usefixtures("isolated")
def test_state_file_has_no_stop_flags_after_stop(worker_stop_download, monkeypatch, scripts):
    """After the job is removed the last snapshot on disk holds no internal stop flags.
    The file is read right after the worker writes it (from the same thread): a parallel read disturbs os.replace on Windows."""
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["sf"] = make_url_job("sf", status="queued")
    written = threading.Event()
    real_save = store.save_jobs

    def spy_save():
        real_save()
        if "sf" not in WS.JOBS and not written.is_set():
            written.set()

    monkeypatch.setattr(store, "save_jobs", spy_save)
    worker_stop_download.put("sf")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    WS.delete_job("sf", files=False)  # pending_delete together with stop_requested
    assert written.wait(10), "state was not saved after the job was removed"
    text = Path(config.STATE_FILE).read_text(encoding="utf-8")
    assert '"sf"' not in text
    assert "stop_requested" not in text and "pending_delete" not in text


# ---------------------------------------------------------------- stop and run again


@pytest.mark.usefixtures("_real_runners")
def test_stop_queued_job_is_stopped_immediately(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["q1"] = job_dict_stop_rerun("q1", status="queued", stage="ждёт")
    r = stop(ws, "q1")
    assert r["status"] == 200 and r["json"] == {"ok": True, "id": "q1", "was": "queued"}
    job = ws.JOBS["q1"]
    assert job["status"] == "stopped" and job["stage"] == "" and job["finished"]
    assert "stop_requested" not in job  # no flag needed for a queued job


@pytest.mark.usefixtures("_real_runners")
def test_stop_queued_job_is_persisted_and_releases_waiter(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["q2"] = job_dict_stop_rerun("q2", status="queued")
    ev = threading.Event()
    ws.JOB_EVENTS["q2"] = ev
    stop(ws, "q2")
    assert ev.is_set() and "q2" not in ws.JOB_EVENTS  # a ?wait=true waiter does not hang
    saved = read_state(state_stop_rerun.path)["jobs"]
    assert [j["status"] for j in saved] == ["stopped"]


@pytest.mark.usefixtures("_real_runners")
def test_stop_queued_twice_second_is_409(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["q3"] = job_dict_stop_rerun("q3", status="queued")
    assert stop(ws, "q3")["status"] == 200
    r = stop(ws, "q3")
    assert r["status"] == 409 and ws.JOBS["q3"]["status"] == "stopped"


@pytest.mark.usefixtures("_real_runners")
def test_stop_running_job_only_sets_flag(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["r1"] = job_dict_stop_rerun("r1", status="running", progress=40)
    r = stop(ws, "r1")
    assert r["status"] == 200 and r["json"]["was"] == "running"
    job = ws.JOBS["r1"]
    assert job["status"] == "running"  # the worker stops, not the endpoint
    assert job["stop_requested"] is True and job["stage"] == "останавливаю…"
    assert job["progress"] == 40


@pytest.mark.usefixtures("_real_runners")
def test_stop_running_twice_is_idempotent(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["r2"] = job_dict_stop_rerun("r2", status="running")
    assert stop(ws, "r2")["status"] == 200
    assert stop(ws, "r2")["status"] == 200
    assert ws.JOBS["r2"]["stop_requested"] is True


@pytest.mark.usefixtures("_real_runners")
@pytest.mark.parametrize("status", ["done", "error", "stopped"])
def test_stop_finished_or_stopped_job_is_409(state_stop_rerun, _ws_module, status):
    ws = _ws_module
    ws.JOBS["f1"] = job_dict_stop_rerun("f1", status=status)
    r = stop(ws, "f1")
    assert r["status"] == 409 and ws.JOBS["f1"]["status"] == status
    assert not state_stop_rerun.path.exists()  # a refusal does not write state to disk


@pytest.mark.usefixtures("_real_runners")
@pytest.mark.parametrize("status", ["queued", "running"])  # done — allowed (see test_summary_progress.py)
def test_rerun_wrong_status_is_409_and_queue_untouched(state_stop_rerun, _ws_module, status):
    ws = _ws_module
    ws.JOBS["w1"] = job_dict_stop_rerun("w1", status=status, error=None)
    r = asgi_call(ws, "POST", "/v1/jobs/w1/rerun")
    assert r["status"] == 409
    assert ws.JOBS["w1"]["status"] == status and drain(state_stop_rerun.queue) == []


@pytest.mark.usefixtures("_real_runners")
def test_rerun_stopped_local_job_requeues_and_resets_state(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["s1"] = job_dict_stop_rerun(
        "s1",
        status="stopped",
        progress=35,
        stage="",
        finished="2026-12-01T11:00:00",
        interrupts=2,
        reruns=None,
        error=None,
        planned_outputs=None,
    )
    r = rerun(ws, "s1")
    assert r["status"] == 200 and r["json"]["ok"] is True
    job = ws.JOBS["s1"]
    assert job["status"] == "queued" and job["progress"] == 0
    assert job["finished"] is None and job["interrupts"] == 0 and job["reruns"] == 1
    assert "stop_requested" not in job
    assert drain(state_stop_rerun.queue) == ["s1"]
    assert read_state(state_stop_rerun.path)["jobs"][0]["status"] == "queued"


@pytest.mark.usefixtures("_real_runners")
def test_rerun_error_job_clears_error(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["e1"] = job_dict_stop_rerun("e1", status="error", error="ffmpeg: boom", finished="x")
    r = rerun(ws, "e1")
    assert r["status"] == 200
    assert ws.JOBS["e1"]["error"] is None and ws.JOBS["e1"]["status"] == "queued"
    assert drain(state_stop_rerun.queue) == ["e1"]


@pytest.mark.usefixtures("_real_runners")
def test_rerun_counter_grows_across_cycles(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["c1"] = job_dict_stop_rerun("c1", status="stopped", reruns=2)
    assert rerun(ws, "c1")["status"] == 200
    assert ws.JOBS["c1"]["reruns"] == 3
    ws.JOBS["c1"]["status"] = "stopped"  # stopped again
    assert rerun(ws, "c1")["status"] == 200
    assert ws.JOBS["c1"]["reruns"] == 4
    assert drain(state_stop_rerun.queue) == ["c1", "c1"]


@pytest.mark.usefixtures("_real_runners")
def test_rerun_keeps_url_progress_and_resume(state_stop_rerun, _ws_module):
    """For a link the progress is per file; "run again" does not reset it or the resume state."""
    ws = _ws_module
    resume = {"done": ["x|1"], "files": {}, "stems": {}, "written": [], "used": [], "dur": 1.0, "shares": {}}
    ws.JOBS["u1"] = url_job_dict("u1", status="stopped", progress=50, resume=resume, items_done=1)
    r = rerun(ws, "u1")
    assert r["status"] == 200
    job = ws.JOBS["u1"]
    assert job["progress"] == 50 and job["resume"] == resume
    assert "resume" not in r["json"]["job"]  # no internal state in the response


@pytest.mark.usefixtures("_real_runners")
def test_rerun_response_is_public_copy(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["p1"] = job_dict_stop_rerun("p1", status="stopped", planned_outputs=["x"], stop_requested=True)
    r = rerun(ws, "p1")
    assert "planned_outputs" not in r["json"]["job"] and "stop_requested" not in r["json"]["job"]


@pytest.mark.usefixtures("_real_runners")
def test_stop_then_rerun_via_endpoints_queues_once_per_rerun(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["sr"] = job_dict_stop_rerun("sr", status="queued")
    stop(ws, "sr")
    assert rerun(ws, "sr")["status"] == 200
    assert rerun(ws, "sr")["status"] == 409  # already queued
    assert drain(state_stop_rerun.queue) == ["sr"]


@pytest.mark.usefixtures("_real_runners")
def test_concurrent_rerun_of_same_stopped_job_requeues_once(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["cc1"] = job_dict_stop_rerun("cc1", status="stopped")
    codes = _hammer(8, lambda: rerun(ws, "cc1")["status"])
    assert sorted(codes) == [200] + [409] * 7
    assert drain(state_stop_rerun.queue) == ["cc1"]
    assert ws.JOBS["cc1"]["reruns"] == 1


@pytest.mark.usefixtures("_real_runners")
def test_concurrent_stop_of_same_queued_job_stops_once(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["cc2"] = job_dict_stop_rerun("cc2", status="queued")
    codes = _hammer(8, lambda: stop(ws, "cc2")["status"])
    assert sorted(codes) == [200] + [409] * 7
    assert ws.JOBS["cc2"]["status"] == "stopped"


@pytest.mark.usefixtures("_real_runners")
def test_concurrent_stop_of_running_job_all_accepted(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["cc3"] = job_dict_stop_rerun("cc3", status="running")
    codes = _hammer(6, lambda: stop(ws, "cc3")["status"])
    assert codes == [200] * 6 and ws.JOBS["cc3"]["stop_requested"] is True


@pytest.mark.usefixtures("_real_runners")
def test_worker_skips_job_stopped_while_queued(worker_stop_rerun, _ws_module, monkeypatch, wait_for):
    """A job stopped while queued does not start, and the next one in the queue does."""
    ws = _ws_module
    gate = threading.Event()
    ran = []

    def fake_run(job):
        if job["id"] == "blocker":
            gate.wait(5)
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["blocker"] = job_dict_stop_rerun("blocker", status="queued")
    ws.JOBS["target"] = job_dict_stop_rerun("target", status="queued")
    ws.JOBS["after"] = job_dict_stop_rerun("after", status="queued")
    for jid in ("blocker", "target", "after"):
        worker_stop_rerun.queue.put(jid)
    _wait_status(wait_for, ws, "blocker", "running")
    assert stop(ws, "target")["status"] == 200
    gate.set()
    _wait_status(wait_for, ws, "after", "done")
    assert ran == ["blocker", "after"]
    assert ws.JOBS["target"]["status"] == "stopped"


@pytest.mark.usefixtures("_real_runners")
def test_duplicate_queue_entry_runs_job_only_once(worker_stop_rerun, _ws_module, monkeypatch, wait_for):
    ws = _ws_module
    ran = []

    def fake_run(job):
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["dup"] = job_dict_stop_rerun("dup", status="queued")
    ws.JOBS["sentinel"] = job_dict_stop_rerun("sentinel", status="queued")
    worker_stop_rerun.queue.put("dup")
    worker_stop_rerun.queue.put("dup")
    worker_stop_rerun.queue.put("sentinel")
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ran == ["dup", "sentinel"]


@pytest.mark.usefixtures("_real_runners")
def test_stop_then_rerun_leaves_stale_entry_but_runs_once(worker_stop_rerun, _ws_module, monkeypatch, wait_for):
    """Stopped while queued (the queue entry stayed), run again (a second entry): one start."""
    ws = _ws_module
    gate = threading.Event()
    ran = []

    def fake_run(job):
        if job["id"] == "blocker":
            gate.wait(5)
        ran.append(job["id"])
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    ws.JOBS["blocker"] = job_dict_stop_rerun("blocker", status="queued")
    ws.JOBS["x"] = job_dict_stop_rerun("x", status="queued")
    ws.JOBS["sentinel"] = job_dict_stop_rerun("sentinel", status="queued")
    worker_stop_rerun.queue.put("blocker")
    worker_stop_rerun.queue.put("x")
    _wait_status(wait_for, ws, "blocker", "running")
    assert stop(ws, "x")["status"] == 200
    assert rerun(ws, "x")["status"] == 200
    worker_stop_rerun.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ran == ["blocker", "x", "sentinel"]


@pytest.mark.usefixtures("_real_runners")
def test_running_local_job_stopped_mid_transcription_by_endpoint(
    worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for
):
    ws = _ws_module
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    out = tmp_path / "out"
    eng = CountingEngine(n=5, on_yield=lambda i: stop(ws, "loc") if i == 1 else None)
    mgr = MgrFake(eng)
    monkeypatch.setattr(models_mod, "manager", mgr)
    ws.JOBS["loc"] = job_dict_stop_rerun("loc", path=str(tmp_path / "lec.mp3"), output_dir=str(out), status="queued")
    worker_stop_rerun.queue.put("loc")
    _wait_status(wait_for, ws, "loc", "stopped")
    job = ws.JOBS["loc"]
    assert eng.produced <= 3  # stop before the fifth segment
    wait_for(lambda: mgr.unloads == 1, msg="model unloaded from VRAM")  # a moment after the status changes
    assert mgr.released == 1
    assert not out.exists() or not any(out.iterdir())  # no results
    assert job["stage"] == "" and job["progress"] < 100
    assert "stop_requested" not in job and "planned_outputs" not in job


@pytest.mark.usefixtures("_real_runners")
def test_stopped_local_job_can_be_rerun_and_completes(worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    out = tmp_path / "out"
    first = {"done": False}

    def on_yield(i):
        if not first["done"] and i == 1:
            first["done"] = True
            stop(ws, "re1")

    eng = CountingEngine(n=3, on_yield=on_yield)
    mgr = MgrFake(eng)
    monkeypatch.setattr(models_mod, "manager", mgr)
    ws.JOBS["re1"] = job_dict_stop_rerun("re1", path=str(tmp_path / "lec.mp3"), output_dir=str(out), status="queued")
    worker_stop_rerun.queue.put("re1")
    _wait_status(wait_for, ws, "re1", "stopped")
    assert rerun(ws, "re1")["status"] == 200
    _wait_status(wait_for, ws, "re1", "done")
    job = ws.JOBS["re1"]
    assert job["reruns"] == 1 and job["progress"] == 100
    assert sorted(Path(p).name for p in job["outputs"]) == ["lec.md", "lec.srt"]
    assert mgr.unloads == 1  # after the stop; after a successful run there is no unload


@pytest.mark.usefixtures("_real_runners")
def test_stop_persisted_then_restart_keeps_stopped(state_stop_rerun, _ws_module):
    """A job was stopped, the service restarted: the stopped job stays stopped and does not start by itself."""
    ws = _ws_module
    ws.JOBS["ps1"] = job_dict_stop_rerun("ps1", status="queued")
    stop(ws, "ps1")
    ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    assert ws.JOBS["ps1"]["status"] == "stopped"
    assert state_stop_rerun.queue.empty()


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_empty_returns_ok_with_empty_lists(state_stop_rerun, _ws_module, monkeypatch):
    m = _use_mgr(monkeypatch, _ws_module, unload_result=[])
    r = stop_all(_ws_module)
    assert r["status"] == 200
    assert r["json"] == {"ok": True, "stopped": [], "stopping": [], "unloaded": []}
    assert m.unloads == 1 and m.acquired == []  # nothing was running: unload at once


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_only_queued_stops_each_and_unloads_immediately(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    m = _use_mgr(monkeypatch, ws)
    for jid in ("q1", "q2", "q3"):
        ws.JOBS[jid] = job_dict_stop_rerun(jid, status="queued")
    r = stop_all(ws)
    assert r["status"] == 200
    assert sorted(r["json"]["stopped"]) == ["q1", "q2", "q3"]
    assert r["json"]["stopping"] == [] and r["json"]["unloaded"] == ["large-v3"]
    assert m.unloads == 1 and m.acquired == []
    for jid in ("q1", "q2", "q3"):
        j = ws.JOBS[jid]
        assert j["status"] == "stopped" and j["stage"] == "" and j["finished"]
        assert "stop_requested" not in j


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_running_and_queued_queued_never_start(worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    _sentinel_runner(monkeypatch, ws)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    for jid in ("q1", "q2", "q3"):
        ws.JOBS[jid] = _local(tmp_path, jid)
    for jid in ("run1", "q1", "q2", "q3"):
        worker_stop_rerun.queue.put(jid)
    assert reached.wait(5)

    r = stop_all(ws)
    assert r["status"] == 200
    assert r["json"]["stopping"] == ["run1"] and sorted(r["json"]["stopped"]) == ["q1", "q2", "q3"]
    assert r["json"]["unloaded"] == []  # the running job unloads the model itself when it stops
    assert m.unloads == 0  # the model is not touched until the running job stops
    # the marker goes in AFTER stop-all: it must start, the dead entries q1..q3 must not
    ws.JOBS["sentinel"] = job_dict_stop_rerun("sentinel", status="queued")
    worker_stop_rerun.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    _wait_status(wait_for, ws, "sentinel", "done")  # the queue reached its end: all "dead" entries were read

    for jid in ("q1", "q2", "q3"):
        assert ws.JOBS[jid]["status"] == "stopped" and ws.JOBS[jid]["started"] is None
    assert m.acquired == ["large-v3"] and len(eng.calls) == 1  # the model was loaded once — for run1
    assert m.unloads == 1  # exactly one unload — from the worker after the stop
    assert "stop_requested" not in ws.JOBS["run1"]


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_running_twice_is_idempotent_and_unloads_once(
    worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for
):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    worker_stop_rerun.queue.put("run1")
    assert reached.wait(5)
    for _ in range(2):
        r = stop_all(ws)
        assert r["status"] == 200
        assert r["json"]["stopping"] == ["run1"] and r["json"]["stopped"] == []
        assert r["json"]["unloaded"] == []
    assert m.unloads == 0
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    wait_for(lambda: m.unloads == 1, msg="воркер выгрузил модель")
    assert m.unloads == 1


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_done_error_stopped_jobs_untouched(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["d"] = job_dict_stop_rerun(
        "d", status="done", progress=100, finished="2026-12-01T11:00:00", outputs=["C:\\out\\d.md"]
    )
    ws.JOBS["e"] = job_dict_stop_rerun("e", status="error", error="boom", finished="2026-12-01T11:05:00")
    ws.JOBS["s"] = job_dict_stop_rerun("s", status="stopped", progress=30, finished="2026-12-01T11:10:00")
    ws.JOBS["q"] = job_dict_stop_rerun("q", status="queued")
    before = {k: copy.deepcopy(ws.JOBS[k]) for k in ("d", "e", "s")}
    r = stop_all(ws)
    assert r["json"]["stopped"] == ["q"] and r["json"]["stopping"] == []
    for k, snap in before.items():
        assert ws.JOBS[k] == snap


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_is_saved_to_state_file(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["q1"] = job_dict_stop_rerun("q1", status="queued")
    ws.JOBS["d1"] = job_dict_stop_rerun("d1", status="done", finished="2026-12-01T11:00:00")
    assert stop_all(ws)["status"] == 200
    saved = {j["id"]: j for j in read_state(state_stop_rerun.path)["jobs"]}
    assert saved["q1"]["status"] == "stopped" and saved["q1"]["finished"]
    assert saved["d1"]["status"] == "done"


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_running_then_restart_restores_stopped_and_queues_nothing(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ws.JOBS["r1"] = job_dict_stop_rerun("r1", status="running", progress=40, started="2026-12-01T10:30:00")
    ws.JOBS["q1"] = job_dict_stop_rerun("q1", status="queued")
    r = stop_all(ws)
    assert r["json"]["stopping"] == ["r1"] and r["json"]["stopped"] == ["q1"]
    saved = {j["id"]: j for j in read_state(state_stop_rerun.path)["jobs"]}
    assert saved["r1"]["status"] == "running" and saved["r1"]["stop_requested"] is True
    assert saved["q1"]["status"] == "stopped"
    # restart before the running job managed to stop: do not resume it, the queue is empty
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    assert ws.JOBS["r1"]["status"] == "stopped" and ws.JOBS["q1"]["status"] == "stopped"
    assert state_stop_rerun.queue.empty()


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_requires_api_key_when_set(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    m = _use_mgr(monkeypatch, ws)
    monkeypatch.setattr(config, "API_KEY", "secret")
    ws.JOBS["q1"] = job_dict_stop_rerun("q1", status="queued")
    assert stop_all(ws)["status"] == 401
    assert stop_all(ws, authorization="Bearer wrong")["status"] == 401
    assert stop_all(ws, authorization="secret")["status"] == 401  # no Bearer word
    assert ws.JOBS["q1"]["status"] == "queued" and m.unloads == 0  # a refusal changes neither the queue nor the model
    r = stop_all(ws, authorization="Bearer secret")
    assert r["status"] == 200 and r["json"]["stopped"] == ["q1"] and m.unloads == 1


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_job_added_after_is_not_stopped(state_stop_rerun, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    assert stop_all(ws)["json"]["stopped"] == []
    f = tmp_path / "late.mp3"
    f.write_bytes(b"x")
    r = _call(ws, "POST", "/v1/local/transcribe", json_body={"path": str(f)})
    assert r["status"] == 200
    assert r["json"]["jobs"][0]["status"] == "queued"


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_running_then_rerun_completes(worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for):
    """After "Stop all" both the queued and the running job can be run again ("Run again")."""
    ws = _ws_module
    eng, reached, gate = gate_engine(n=5)
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    ws.JOBS["run1"] = _local(tmp_path, "run1")
    ws.JOBS["q1"] = _local(tmp_path, "q1")
    worker_stop_rerun.queue.put("run1")
    worker_stop_rerun.queue.put("q1")
    assert reached.wait(5)
    assert stop_all(ws)["json"]["stopped"] == ["q1"]
    gate.set()
    _wait_status(wait_for, ws, "run1", "stopped")
    assert rerun(ws, "q1")["status"] == 200
    _wait_status(wait_for, ws, "q1", "done")
    assert rerun(ws, "run1")["status"] == 200
    _wait_status(wait_for, ws, "run1", "done")
    assert ws.JOBS["run1"]["outputs"] and ws.JOBS["q1"]["outputs"]
    assert len(m.acquired) == 3  # run1, q1, run1 again
    assert m.unloads == 1  # an unload only after the first stop


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_releases_wait_true_clients_queued_and_running(
    worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for
):
    ws = _ws_module
    eng, reached, gate = gate_engine()
    _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    (tmp_path / "run1.mp3").write_bytes(b"x")
    (tmp_path / "q1.mp3").write_bytes(b"x")
    results = {}

    def call(name, f):
        results[name] = _call(ws, "POST", "/v1/local/transcribe", json_body={"path": str(f), "wait": True})

    t_run = threading.Thread(target=call, args=("run", tmp_path / "run1.mp3"), daemon=True)
    t_run.start()
    wait_for(lambda: any(j["path"].endswith("run1.mp3") for j in ws.JOBS.values()), msg="run1 в очереди")
    assert reached.wait(5)  # run1 is already running
    t_q = threading.Thread(target=call, args=("queued", tmp_path / "q1.mp3"), daemon=True)
    t_q.start()
    wait_for(lambda: any(j["path"].endswith("q1.mp3") for j in ws.JOBS.values()), msg="q1 в очереди")
    run_id = next(j["id"] for j in ws.JOBS.values() if j["path"].endswith("run1.mp3"))
    q_id = next(j["id"] for j in ws.JOBS.values() if j["path"].endswith("q1.mp3"))

    r = stop_all(ws)
    assert r["json"]["stopped"] == [q_id] and r["json"]["stopping"] == [run_id]
    t_q.join(5)
    assert not t_q.is_alive(), "клиент с wait=true для задачи в очереди не отпущен"
    assert results["queued"]["json"]["jobs"][0]["status"] == "stopped"
    assert t_run.is_alive()  # the running job is still stopping — its client waits
    gate.set()
    t_run.join(5)
    assert not t_run.is_alive(), "клиент с wait=true для идущей задачи не отпущен"
    assert results["run"]["json"]["jobs"][0]["status"] == "stopped"


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_concurrent_calls_stop_each_queued_job_once(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    _use_mgr(monkeypatch, ws)
    ids = [f"c{i}" for i in range(8)]
    for jid in ids:
        ws.JOBS[jid] = job_dict_stop_rerun(jid, status="queued")
    results = _hammer(6, lambda: stop_all(ws))
    assert all(r["status"] == 200 for r in results)
    stopped = [jid for r in results for jid in r["json"]["stopped"]]
    assert sorted(stopped) == sorted(ids)  # no job is lost or counted twice
    assert all(ws.JOBS[j]["status"] == "stopped" for j in ids)


@pytest.mark.usefixtures("_real_runners")
def test_stop_all_on_last_segment_still_unloads_model(worker_stop_rerun, _ws_module, monkeypatch, tmp_path, wait_for):
    ws = _ws_module
    reached, gate = threading.Event(), threading.Event()

    def on_yield(i):
        if i == 4:  # the last of five segments
            reached.set()
            gate.wait(5)

    eng = CountingEngine(n=5, on_yield=on_yield)
    m = _use_mgr(monkeypatch, ws, model=eng)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    _sentinel_runner(monkeypatch, ws)
    ws.JOBS["last"] = _local(tmp_path, "last")
    worker_stop_rerun.queue.put("last")
    assert reached.wait(5)
    assert stop_all(ws)["json"]["stopping"] == ["last"]
    ws.JOBS["sentinel"] = job_dict_stop_rerun("sentinel", status="queued")
    worker_stop_rerun.queue.put("sentinel")
    gate.set()
    _wait_status(wait_for, ws, "sentinel", "done")
    assert ws.JOBS["last"]["status"] == "done"  # the job reached the end
    assert m.unloads == 1  # expected: a stop was requested, the model must go


# ---------------------------------------------------------------- rerun and stop-all with summaries


def test_rerun_clears_summary_error(ws):
    put_job(ws, id="rr1", status="stopped", summary=True, summary_error="старая ошибка")
    r = asgi_call(ws, "POST", "/v1/jobs/rr1/rerun")
    assert r["status"] == 200
    assert "summary_error" not in ws.JOBS["rr1"]


def test_stop_all_without_running_job_unloads_llm(ws, monkeypatch):
    _wait_worker_idle(ws)
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sq1", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopped"] == ["sq1"] and r["json"]["stopping"] == []
    assert calls == [1]
    assert mgr.unloads == 1


def test_stop_all_with_running_job_defers_unload_to_worker(ws, monkeypatch):
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sr1", status="running", summary=True, stage="делаю саммари: x")
    put_job(ws, id="sq2", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["json"]["stopping"] == ["sr1"] and r["json"]["stopped"] == ["sq2"]
    assert ws.JOBS["sr1"]["stop_requested"] is True
    assert calls == [] and mgr.unloads == 0  # the worker unloads when it stops the summary


# ---------------------------------------------------------------- rerun of finished jobs and the replaces record


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_is_200_and_clears_all_leftover_state(ws, monkeypatch, tmp_path):
    q = _state(ws, monkeypatch, tmp_path)
    job = _done_with_leftovers(ws, tmp_path)
    r = asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")
    assert r["status"] == 200, r["body"]
    for k in ("transcript_done", "resume", "summary_outputs", "planned_outputs", "resumed", "summary_error"):
        assert k not in job, k
    assert job["status"] == "queued" and job["outputs"] == [] and job["errors"] == []
    assert job["items_done"] == 0 and job["reruns"] == 1 and job["error"] is None
    assert q.get_nowait() == "dn1"


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_persists_queued_state_to_disk(ws, monkeypatch, tmp_path):
    _state(ws, monkeypatch, tmp_path)
    _done_with_leftovers(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 200
    saved = json.loads((tmp_path / "st.json").read_text(encoding="utf-8"))
    rows = saved["jobs"] if isinstance(saved, dict) else saved
    row = next(j for j in rows if j["id"] == "dn1")
    assert row["status"] == "queued" and "transcript_done" not in row and "resume" not in row


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_twice_counts_reruns_and_queues_once_each(ws, monkeypatch, tmp_path):
    q = _state(ws, monkeypatch, tmp_path)
    job = _done_with_leftovers(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 200
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 409  # already queued
    assert job["reruns"] == 1 and q.qsize() == 1


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_local_retranscribes_no_crash_resume_shortcut(
    ws, real_runners, llm_srv, monkeypatch, tmp_path, wait_for
):
    """A finished local job: transcribes the file again (does not take the "failure between write and mark" path,
    even though the files are newer than started). During the run the previous .md is in place; after success it is replaced."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: None)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    calls = []
    scripted_transcribe(ws, monkeypatch, calls)
    md, job = _done_local(ws, tmp_path, resumed=1)
    seen = _spy_old(ws, monkeypatch, [md])
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job, md) and job["reruns"] == 1)
    assert len(calls) == 1 and seen == [[True]]  # transcribed again, the old file was in place
    assert not md.exists()  # after success the previous result is deleted
    assert len(job["outputs"]) == 1 and Path(job["outputs"][0]).is_file()
    assert "lec_" in Path(job["outputs"][0]).name  # the new one has a suffix while the old one existed


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_url_single_retranscribes_and_keeps_old_files(ws, url_env, wait_for, monkeypatch):
    """A finished single link: the second run starts over; the old .md stays until success, then is replaced."""
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=False
    )
    _finish_url(ws, url_env, wait_for, job)
    old = [Path(p) for p in job["outputs"]]
    assert len(old) == 1 and old[0].is_file()
    seen = _spy_old(ws, monkeypatch, old)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: _settled(job, *old) and job["reruns"] == 1)
    assert seen == [[True]]
    assert not old[0].exists()
    assert len(job["outputs"]) == 1 and job["outputs"][0] != str(old[0])
    assert Path(job["outputs"][0]).is_file()


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_multi_url_does_not_overwrite_previous_files(ws, url_env, wait_for, monkeypatch):
    """A playlist: the second run writes into a new folder and a new zip; the previous folder and zip live until success."""
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/pl", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=False
    )
    _finish_url(ws, url_env, wait_for, job)
    old_dir, old_zip = Path(job["output_dir"]), Path(job["outputs"][0])
    old = sorted(old_dir.glob("*.md"))  # transcripts of the folder items
    assert [p.name for p in old] == ["a.md", "b.md"] and old_zip.is_file()
    for p in old:
        p.write_text("PREVIOUS RUN", encoding="utf-8")  # distinguishable from the new result
    seen = _spy_old(ws, monkeypatch, old + [old_zip])
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: _settled(job, old_dir, old_zip) and job["reruns"] == 1)
    assert seen == [[True, True, True]] * 2  # both items transcribed while the old result is alive
    assert not old_dir.exists() and not old_zip.exists()  # after success: the old folder and zip are deleted
    new_dir, new_zip = Path(job["output_dir"]), Path(job["outputs"][0])
    assert new_dir != old_dir and new_dir.is_dir() and new_zip.is_file() and new_zip != old_zip
    assert sorted(p.name for p in new_dir.glob("*.md")) == ["a.md", "b.md"]


@pytest.mark.usefixtures("llm_srv")
@pytest.mark.parametrize("how, status", [("stop", "stopped"), ("error", "error")])
def test_rerun_done_stopped_or_failed_keeps_old_file_and_record(
    ws, local_env, monkeypatch, tmp_path, wait_for, how, status
):
    """A stop or error when rerunning a finished job: the previous file is in place, the replaces record is kept,
    no new files appeared."""
    md, job = _done_local(ws, tmp_path)
    if how == "stop":
        monkeypatch.setattr(transcribe_mod, "transcribe_audio", _stopping_transcribe(ws, job))
    else:

        def boom(*a, **kw):
            raise RuntimeError("сбой распознавания")

        monkeypatch.setattr(transcribe_mod, "transcribe_audio", boom)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: job["status"] == status and job["reruns"] == 1)
    assert md.read_text(encoding="utf-8") == "old transcript"
    assert sorted(p.name for p in md.parent.iterdir()) == ["lec.md"]
    assert job["replaces"]["files"] == [str(md)]


@pytest.mark.usefixtures("llm_srv")
def test_rerun_after_stop_then_success_removes_original(ws, local_env, monkeypatch, tmp_path, wait_for):
    """A rerun was stopped, then "Run again" finished it: the ORIGINAL result is deleted,
    not the intermediate one (the replaces record is not overwritten on a stop)."""
    md, job = _done_local(ws, tmp_path)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", _stopping_transcribe(ws, job))
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: job["status"] == "stopped" and job["reruns"] == 1)
    assert md.is_file()
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_summary())
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200  # from "stopped" — allowed
    wait_for(lambda: _settled(job, md) and job["reruns"] == 2)
    assert not md.exists()
    assert [Path(p).is_file() for p in job["outputs"]] == [True]


@pytest.mark.usefixtures("llm_srv")
def test_second_successful_rerun_removes_previous_result(ws, local_env, monkeypatch, tmp_path, wait_for):
    """Two successful reruns in a row: after each the previous result is deleted, one remains."""
    md, job = _done_local(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job, md) and job["reruns"] == 1)
    first = Path(job["outputs"][0])
    assert first != md and first.is_file() and not md.exists()
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job, first) and job["reruns"] == 2)
    assert not first.exists()
    assert len(list(md.parent.glob("*.md"))) == 1 and Path(job["outputs"][0]).is_file()


@pytest.mark.usefixtures("llm_srv")
def test_rerun_overwrite_local_rewrites_same_file_and_keeps_it(ws, local_env, monkeypatch, tmp_path, wait_for):
    """overwrite=True: the new result is written over the same name; the file is not deleted as "previous"."""
    md, job = _done_local(ws, tmp_path, overwrite=True)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job) and job["reruns"] == 1)
    assert md.is_file() and "Привет" in md.read_text(encoding="utf-8")
    assert sorted(p.name for p in md.parent.iterdir()) == ["lec.md"]
    assert job["outputs"] == [str(md)]


@pytest.mark.usefixtures("llm_srv")
def test_replaces_record_hidden_from_api_but_kept_internally(ws, monkeypatch, tmp_path):
    _state(ws, monkeypatch, tmp_path)
    md, job = _done_local(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    body = asgi_call(ws, "GET", "/v1/jobs/ld1")["json"]
    assert "replaces" not in body and body["status"] == "queued"
    rows = asgi_call(ws, "GET", "/v1/jobs")["json"]
    assert rows and all("replaces" not in r for r in rows)
    assert job["replaces"]["files"] == [str(md)]  # kept inside for the worker
    assert "replaces" not in ws.public(job)


@pytest.mark.usefixtures("llm_srv")
def test_replaces_survives_restart_and_is_removed_after_success(ws, local_env, monkeypatch, tmp_path, wait_for):
    """The service restarted after a rerun was stopped: the replaces record is read from disk and after success
    deletes the original result."""
    md, job = _done_local(ws, tmp_path)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", _stopping_transcribe(ws, job))
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: job["status"] == "stopped" and job["reruns"] == 1)
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["ld1"]
    assert restored["status"] == "stopped" and restored["replaces"]["files"] == [str(md)]
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_summary())
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(restored, md) and restored["reruns"] == 2)
    assert not md.exists()


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_local_restart_mid_rerun_is_not_faked_done(ws, real_runners, llm_srv, monkeypatch, tmp_path):
    """The service crashed during "Run again" of a finished local job. After a restart the job
    is restored as interrupted, but the previous file (written after the old started) must not
    pass for a finished run: transcription starts over."""
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: None)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    calls = []
    scripted_transcribe(ws, monkeypatch, calls)
    md, job = _done_local(ws, tmp_path, resumed=0)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    # the state the worker wrote when the run started
    saved = dict(job, status="running")
    Path(config.STATE_FILE).write_text(
        json.dumps({"version": 1, "jobs": [saved]}, ensure_ascii=False), encoding="utf-8"
    )
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["ld1"]
    assert restored.get("resumed") == 1
    ORIG_RUN_LOCAL(restored)
    assert len(calls) == 1
    assert restored["status"] == "done"


@pytest.mark.usefixtures("llm_srv")
def test_drop_replaced_tolerates_missing_files_and_keeps_current_dir(ws, tmp_path):
    cur = tmp_path / "cur"
    cur.mkdir()
    keep = cur / "lec.md"
    keep.write_text("new", encoding="utf-8")
    job = {
        "id": "u1",
        "outputs": [str(keep)],
        "output_dir": str(cur),
        "replaces": {"files": [str(tmp_path / "gone.md"), str(keep)], "dir": str(cur)},
    }
    ws.drop_replaced(job)  # neither an error nor deletion of the new one
    assert keep.read_text(encoding="utf-8") == "new" and cur.is_dir() and "replaces" not in job


@pytest.mark.usefixtures("llm_srv")
def test_drop_replaced_without_record_is_noop(ws, tmp_path):
    f = tmp_path / "x.md"
    f.write_text("x", encoding="utf-8")
    job = {"id": "u2", "outputs": [str(f)], "output_dir": str(tmp_path)}
    ws.drop_replaced(job)
    assert f.is_file()


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_url_resets_progress_to_zero(ws, url_env, monkeypatch):
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    put_job(
        ws,
        id="ur1",
        kind="url",
        path="https://example.com/v/1",
        status="done",
        progress=100,
        output_dir=None,
        items_total=1,
        items_done=1,
        summary=False,
        reruns=0,
        resume=None,
        transcript_done=None,
        planned_outputs=None,
        resumed=0,
    )
    assert asgi_call(ws, "POST", "/v1/jobs/ur1/rerun")["status"] == 200
    assert ws.JOBS["ur1"]["status"] == "queued"
    assert ws.JOBS["ur1"]["progress"] == 0


@pytest.mark.usefixtures("llm_srv")
def test_rerun_done_multi_url_stopped_midway_keeps_old_folder_until_success(ws, url_env, wait_for, monkeypatch):
    """A playlist: a rerun stopped at the second file — the previous folder and zip are intact; the next successful
    rerun (the same new directory) deletes exactly the previous folder and zip."""
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/pl", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=False
    )
    _finish_url(ws, url_env, wait_for, job)
    old_dir, old_zip = Path(job["output_dir"]), Path(job["outputs"][0])
    real = transcribe_mod.transcribe_audio
    n = {"calls": 0}

    def stop_on_second(*a, **kw):
        n["calls"] += 1
        if n["calls"] == 2:
            job["stop_requested"] = True
            raise ws.JobStopped()
        return real(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", stop_on_second)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] == "stopped" and job["reruns"] == 1)
    assert old_dir.is_dir() and old_zip.is_file()  # the stop did not touch the previous result
    assert job["replaces"]["files"] == [str(old_zip)] and job["replaces"]["dir"] == str(old_dir)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", real)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: _settled(job, old_dir, old_zip) and job["reruns"] == 2)
    new_zip = Path(job["outputs"][0])
    assert new_zip.is_file() and new_zip != old_zip and Path(job["output_dir"]) != old_dir


# ---------------------------------------------------------------- worker steps


def test_take_job_missing_id_returns_none():
    assert worker._take_job("nope") is None


@pytest.mark.parametrize("status", ["running", "done", "error", "stopped", "removed"])
def test_take_job_only_takes_queued_jobs(env, status):
    put_live(job("t1", status=status))
    assert worker._take_job("t1") is None
    assert JOBS["t1"]["status"] == status


def test_take_job_future_retry_at_is_left_queued(env):
    j = job("t2", status="queued", retry_at=time.time() + 600)
    put_live(j)
    assert worker._take_job("t2") is None
    assert j["status"] == "queued" and j["retry_at"] > time.time()


def test_take_job_past_retry_at_is_taken_and_retry_at_removed(env):
    j = job("t3", status="queued", retry_at=time.time() - 1, stop_requested=True)
    put_live(j)
    taken = worker._take_job("t3")
    assert taken is j
    assert j["status"] == "running"
    assert "retry_at" not in j and "stop_requested" not in j


def test_take_job_retry_at_zero_is_taken(env):
    j = job("t4", status="queued", retry_at=0)
    put_live(j)
    assert worker._take_job("t4") is j


@pytest.mark.parametrize(
    "kind, target",
    [
        ("url", "url_job"),
        ("md", "md_summary"),
        ("local", "runners"),
        (None, "runners"),
        ("unknown", "runners"),
    ],
)
def test_run_job_dispatches_by_kind(monkeypatch, env, kind, target):
    seen = []
    runners_by_name = {
        "url_job": (url_job, "run_url_job"),
        "md_summary": (md_summary, "run_md_job"),
        "runners": (runners, "run_local_job"),
    }
    for name, (mod, attr) in runners_by_name.items():

        def fake(j, name=name):  # the default argument freezes the name of this runner
            seen.append(name)
            j["status"] = "done"

        monkeypatch.setattr(mod, attr, fake)
    j = job("d1", kind=kind)
    if kind is None:
        del j["kind"]
    assert worker._run_job("d1", j) == (False, False)
    assert seen == [target]


def test_run_job_done_returns_not_stopped_not_deferred_and_drops_replaced(monkeypatch, env):
    recorder(monkeypatch, status="done")
    j = job("r1")
    assert worker._run_job("r1", j) == (False, False)
    assert env["drop"] == ["r1"]


def test_run_job_deferred_summary_skips_drop_replaced(monkeypatch, env):
    recorder(monkeypatch, status="queued", extra={"summary_deferred": True})
    j = job("r2")
    assert worker._run_job("r2", j) == (False, True)
    assert env["drop"] == []


def test_run_job_queued_without_deferred_flag_still_drops_replaced(monkeypatch, env):
    recorder(monkeypatch, status="queued")  # queued, but not a deferred summary
    j = job("r3")
    assert worker._run_job("r3", j) == (False, False)
    assert env["drop"] == ["r3"]


def test_run_job_stopped_returns_stopped_and_status_stopped(monkeypatch, env):
    recorder(monkeypatch, raise_exc=JobStopped())
    j = job("r4", progress=37, stage="идёт")
    assert worker._run_job("r4", j) == (True, False)
    assert j["status"] == "stopped" and j["stage"] == ""
    assert env["drop"] == []


def test_run_job_generic_error_strips_ansi_and_returns_not_stopped(monkeypatch, env):
    recorder(monkeypatch, raise_exc=RuntimeError("\x1b[31mERROR\x1b[0m: boom"))
    j = job("r5")
    assert worker._run_job("r5", j) == (False, False)
    assert j["status"] == "error" and j["error"] == "ERROR: boom"


def test_run_job_error_from_empty_message(monkeypatch, env):
    recorder(monkeypatch, raise_exc=ValueError())
    j = job("r6")
    assert worker._run_job("r6", j) == (False, False)
    assert j["status"] == "error" and j["error"] == ""


def test_run_job_drop_replaced_failure_marks_job_error(monkeypatch, env):
    # the run itself finished, but the cleanup of the previous result raised: the job ends as an error
    recorder(monkeypatch, status="done")

    def broken(j):
        raise RuntimeError("cleanup broke")

    monkeypatch.setattr(worker, "drop_replaced", broken)
    j = job("r7")
    assert worker._run_job("r7", j) == (False, False)
    assert j["status"] == "error" and "cleanup broke" in j["error"]


def test_run_job_does_not_swallow_base_exceptions(monkeypatch, env):
    recorder(monkeypatch, raise_exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        worker._run_job("r8", job("r8"))


def test_yt_block_with_retries_left_requeues_with_delay(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0, 60.0])
    j = job("y1", block_retries=1)
    before = time.time()
    assert worker._on_yt_block("y1", j, YtBlocked(need_cookies=True)) is False
    assert j["status"] == "queued" and j["block_retries"] == 2
    assert before + 60 - 1 <= j["retry_at"] <= time.time() + 60 + 1
    assert j["need_cookies"] is True
    assert "повтор в" in j["stage"]


def test_yt_block_missing_counter_uses_first_delay(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    j = job("y2")
    worker._on_yt_block("y2", j, YtBlocked(need_cookies=False))
    assert j["block_retries"] == 1
    assert j["retry_at"] <= time.time() + 30 + 1


def test_yt_block_after_last_delay_is_error_with_text(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0, 60.0])
    j = job("y3", block_retries=2, stage="старое")
    assert worker._on_yt_block("y3", j, YtBlocked(need_cookies=False)) is False
    assert j["status"] == "error" and j["stage"] == ""
    assert j["error"].startswith("YouTube блокирует")
    assert "retry_at" not in j


def test_yt_block_with_no_delays_configured_fails_at_once(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [])
    j = job("y4")
    worker._on_yt_block("y4", j, YtBlocked(need_cookies=True))
    assert j["status"] == "error"


def test_yt_block_when_user_stopped_meanwhile_is_stopped_and_reported(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    j = job("y5", stop_requested=True)
    assert worker._on_yt_block("y5", j, YtBlocked(need_cookies=True)) is True
    assert j["status"] == "stopped" and "retry_at" not in j


def test_run_job_yt_block_returns_stopped_flag_from_on_yt_block(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    recorder(monkeypatch, raise_exc=YtBlocked(need_cookies=False))
    j = job("y6", stop_requested=True)
    assert worker._run_job("y6", j) == (True, False)
    assert j["status"] == "stopped"


def test_run_job_yt_block_requeue_is_not_deferred(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    recorder(monkeypatch, raise_exc=YtBlocked(need_cookies=False))
    j = job("y7")
    assert worker._run_job("y7", j) == (False, False)
    assert j["status"] == "queued" and "summary_deferred" not in j


def test_finish_deferred_job_is_requeued_and_event_kept(env):
    ev = put_live(job("f1", status="queued", summary_deferred=True))
    worker._finish_job("f1", JOBS["f1"], False, True)
    assert store.JOB_QUEUE.get_nowait() == "f1"
    assert not ev.is_set() and "f1" in JOB_EVENTS


def test_finish_deferred_job_with_pending_delete_is_not_requeued_and_event_set(env):
    j = job("f2", status="queued", summary_deferred=True, pending_delete={"files": []})
    ev = put_live(j)
    worker._finish_job("f2", j, False, True)
    assert store.JOB_QUEUE.empty()
    assert ev.is_set() and "f2" not in JOB_EVENTS
    assert "f2" not in JOBS and j["status"] == "removed"


def test_finish_plain_job_sets_event_and_pops_it(env):
    j = job("f3", status="done")
    ev = put_live(j)
    worker._finish_job("f3", j, False, False)
    assert ev.is_set() and "f3" not in JOB_EVENTS
    assert store.JOB_QUEUE.empty()
    assert j["finished"]


def test_finish_requeued_by_rerun_keeps_fields_and_no_finished_stamp(env):
    j = job("f4", status="queued", stage="перезапуск")
    put_live(j)
    worker._finish_job("f4", j, False, False)
    assert "finished" not in j and j["stage"] == "перезапуск"


def test_finish_done_job_drops_resume_state(env):
    j = job("f5", status="done", resume={"done": ["a"]}, transcript_done={"outputs": []}, planned_outputs=["x"])
    put_live(j)
    worker._finish_job("f5", j, False, False)
    assert "resume" not in j and "transcript_done" not in j and "planned_outputs" not in j


def test_finish_error_job_keeps_resume_state(env):
    j = job("f6", status="error", resume={"done": ["a"]}, transcript_done={"outputs": []})
    put_live(j)
    worker._finish_job("f6", j, False, False)
    assert j["resume"] == {"done": ["a"]} and j["transcript_done"] == {"outputs": []}


def test_finish_pending_delete_with_files_deletes_files_and_removes(env):
    j = job("f7", status="stopped", pending_delete={"files": ["x"]})
    put_live(j)
    worker._finish_job("f7", j, True, False)
    assert env["deleted"] == ["f7"]
    assert "f7" not in JOBS and j["status"] == "removed"


def test_finish_pending_delete_without_files_only_removes(env):
    j = job("f8", status="stopped", pending_delete={"files": []})
    put_live(j)
    worker._finish_job("f8", j, True, False)
    assert env["deleted"] == [] and "f8" not in JOBS


def test_finish_without_pending_delete_keeps_planned_outputs_cleared(env):
    j = job("f9", status="error", planned_outputs=["a.md"])
    put_live(j)
    worker._finish_job("f9", j, False, False)
    assert "planned_outputs" not in j and "pending_delete" not in j


def test_finish_stopped_unloads_both_models(env):
    j = job("u1", status="stopped")
    put_live(j)
    worker._finish_job("u1", j, True, False)
    assert env["model_unload"] == 1 and env["llm_unload"] == 1


def test_finish_stop_requested_on_finished_job_still_frees_vram(env):
    j = job("u2", status="done", stop_requested=True)
    put_live(j)
    worker._finish_job("u2", j, False, False)
    assert env["model_unload"] == 1 and env["llm_unload"] == 1
    assert "stop_requested" not in j


def test_finish_summary_job_unloads_llm_only_when_no_more_summaries(monkeypatch, env):
    j = job("u3", status="done", summary=True)
    put_live(j)
    monkeypatch.setattr(worker, "_more_summary_jobs", lambda: True)
    worker._finish_job("u3", j, False, False)
    assert env["llm_unload"] == 0 and env["model_unload"] == 0
    monkeypatch.setattr(worker, "_more_summary_jobs", lambda: False)
    worker._finish_job("u3", j, False, False)
    assert env["llm_unload"] == 1


def test_finish_job_without_summary_does_not_unload_llm(env):
    j = job("u4", status="done")
    put_live(j)
    worker._finish_job("u4", j, False, False)
    assert env["llm_unload"] == 0 and env["model_unload"] == 0


def test_finish_saves_state_before_unloading(monkeypatch, env):
    order = []
    monkeypatch.setattr(store, "save_jobs", lambda: order.append("save"))
    monkeypatch.setattr(worker.models.manager, "unload", lambda *a, **k: order.append("unload"))
    j = job("u5", status="stopped")
    put_live(j)
    worker._finish_job("u5", j, True, False)
    assert order == ["save", "unload"]


def test_job_worker_skips_stale_id_and_keeps_going(monkeypatch, env):
    q = queue.Queue()
    q.put("stale")
    q.put("boom")
    seen = recorder(monkeypatch, raise_exc=SystemExit("stop the test loop"))
    put_live(job("boom", status="queued"))
    with pytest.raises(SystemExit):
        worker.job_worker(q)
    assert seen == ["boom"]  # "stale" was skipped, not run


def test_job_worker_finishes_job_even_when_run_raises_base_exception(monkeypatch, env):
    q = queue.Queue()
    q.put("base")
    recorder(monkeypatch, raise_exc=KeyboardInterrupt())
    j = job("base", status="queued")
    ev = put_live(j)
    with pytest.raises(KeyboardInterrupt):
        worker.job_worker(q)
    assert ev.is_set() and "base" not in JOB_EVENTS  # the finally still ran
    assert j["finished"]


def test_job_worker_keeps_its_queue_when_the_shared_one_is_replaced(ws, monkeypatch):
    # Risk: replaced between two jobs, the worker waits on the replacement for good and every later job hangs.
    # The worker here is a thread of its own: the one all tests share must not be slowed down or left on a wrong queue.
    running, go = threading.Event(), threading.Event()

    def run(j):
        running.set()
        go.wait(5)
        j.update(status="done")

    def queued(job_id):
        return {"id": job_id, "status": "queued", "created": "2026-01-01T00:00:00", "formats": ["md"]}

    monkeypatch.setattr(runners, "run_local_job", run)
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    store.add_job(queued("first"))
    second = store.add_job(queued("second"))
    threading.Thread(target=worker.job_worker, daemon=True).start()
    assert running.wait(5)
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    go.set()
    assert second.wait(5)


def test_job_worker_requeues_deferred_summary_through_shared_queue(monkeypatch, env):
    q = queue.Queue()
    q.put("def")
    q.put("end")
    put_live(job("def", status="queued"))
    put_live(job("end", status="queued"))

    def run(j):
        if j["id"] == "end":
            raise SystemExit("end of the test loop")  # ends job_worker after the deferred job
        j.update(status="queued", summary_deferred=True)

    monkeypatch.setattr(runners, "run_local_job", run)
    with pytest.raises(SystemExit):
        worker.job_worker(q)
    assert store.JOB_QUEUE.get_nowait() == "def"  # the deferred summary went to the shared queue
    assert store.JOB_QUEUE.empty()


# ---------------------------------------------------------------- YouTube block: waiting queue, release, stop, rerun, delete


@pytest.mark.usefixtures("_isolate")
def test_worker_block_without_cookies_requeues_with_delay(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job_youtube_block(ws, youtube_job("b1"))
    before = time.time()
    run_worker(ws, "b1")
    j = ws.JOBS["b1"]
    assert j["status"] == "queued"
    assert before + 60 - 1 <= j["retry_at"] <= time.time() + 60 + 1
    assert j["block_retries"] == 1 and j["need_cookies"] is True
    assert re.search(r"повтор в \d\d:\d\d$", j["stage"])
    assert "не подключены" in j["stage"]
    assert "finished" not in j or j.get("finished") is None


@pytest.mark.usefixtures("_isolate")
def test_worker_second_block_uses_next_delay(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(False)))
    put_job_youtube_block(ws, youtube_job("b2", block_retries=1))
    before = time.time()
    run_worker(ws, "b2")
    j = ws.JOBS["b2"]
    assert j["block_retries"] == 2 and j["status"] == "queued"
    assert before + 120 - 1 <= j["retry_at"] <= time.time() + 120 + 1
    assert j["need_cookies"] is False and "не помогли" in j["stage"]


@pytest.mark.usefixtures("_isolate")
def test_worker_exhausted_delays_become_error_with_text(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(False)))
    put_job_youtube_block(ws, youtube_job("b3", block_retries=2))  # two pauses have already passed
    run_worker(ws, "b3")
    j = ws.JOBS["b3"]
    assert j["status"] == "error"
    assert j["error"] == str(YtBlocked(False))
    assert j.get("retry_at") is None and j["stage"] == ""
    assert j["finished"]


@pytest.mark.usefixtures("_isolate")
def test_worker_empty_delays_error_immediately(ws, monkeypatch):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [])
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job_youtube_block(ws, youtube_job("b4"))
    run_worker(ws, "b4")
    assert ws.JOBS["b4"]["status"] == "error"
    assert ws.JOBS["b4"]["error"] == str(YtBlocked(True))


@pytest.mark.usefixtures("_isolate")
def test_worker_block_with_stop_requested_becomes_stopped(ws, monkeypatch):
    def run(job):
        job["stop_requested"] = True  # "Stop" was pressed during the block
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("b5"))
    run_worker(ws, "b5")
    j = ws.JOBS["b5"]
    assert j["status"] == "stopped" and j.get("retry_at") is None and j["stage"] == ""


@pytest.mark.usefixtures("_isolate")
def test_worker_block_with_stop_on_exhausted_is_stopped_not_error(ws, monkeypatch):
    def run(job):
        job["stop_requested"] = True
        raise YtBlocked(False)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("b6", block_retries=2))
    run_worker(ws, "b6")
    assert ws.JOBS["b6"]["status"] == "stopped"


@pytest.mark.usefixtures("_isolate")
def test_worker_generic_error_text_is_ansi_stripped(ws, monkeypatch):
    def run(job):
        raise RuntimeError("\x1b[0;31mERROR\x1b[0m: Video unavailable")

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("e1"))
    run_worker(ws, "e1")
    j = ws.JOBS["e1"]
    assert j["status"] == "error" and j["error"] == "ERROR: Video unavailable"


@pytest.mark.usefixtures("_isolate")
def test_worker_skips_queued_job_with_future_retry(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    put_job_youtube_block(ws, youtube_job("w1", retry_at=time.time() + 600, block_retries=1, stage="x"))
    run_worker(ws, "w1")
    assert calls == []
    j = ws.JOBS["w1"]
    assert j["status"] == "queued" and j["retry_at"] > time.time() and j["stage"] == "x"


@pytest.mark.usefixtures("_isolate")
def test_worker_runs_job_whose_retry_is_due_and_clears_retry_at(ws, monkeypatch):
    calls = []

    def run(job):
        calls.append(job.get("retry_at"))
        job.update(status="done", progress=100)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("w2", retry_at=time.time() - 5, block_retries=1))
    run_worker(ws, "w2")
    assert calls == [None]
    assert ws.JOBS["w2"]["status"] == "done" and "retry_at" not in ws.JOBS["w2"]


@pytest.mark.usefixtures("_isolate")
def test_worker_ignores_deleted_waiting_job(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    run_worker(ws, "ghost")  # an id without a record: skipped without an exception
    assert calls == []


@pytest.mark.usefixtures("_isolate")
def test_release_blocked_only_due_predicate_and_queued_waiting(ws):
    put_job_youtube_block(ws, youtube_job("r1", retry_at=time.time() - 1, need_cookies=True))
    put_job_youtube_block(ws, youtube_job("r2", retry_at=time.time() + 900, need_cookies=True))
    put_job_youtube_block(ws, youtube_job("r3", status="stopped", retry_at=time.time() - 1))
    put_job_youtube_block(ws, youtube_job("r4"))  # a plain queue — left alone
    released = ws.release_blocked(lambda j: j["retry_at"] <= time.time())
    assert released == ["r1"]
    assert "retry_at" not in ws.JOBS["r1"] and ws.JOBS["r1"]["stage"] == ""
    assert ws.JOBS["r2"].get("retry_at")
    assert ws.JOBS["r3"].get("retry_at") and ws.JOBS["r3"]["status"] == "stopped"
    assert store.JOB_QUEUE.get_nowait() == "r1" and store.JOB_QUEUE.empty()


@pytest.mark.usefixtures("_isolate")
def test_release_blocked_twice_does_not_duplicate_queue_entries(ws):
    put_job_youtube_block(ws, youtube_job("r5", retry_at=time.time() - 1))
    assert ws.release_blocked(lambda j: True) == ["r5"]
    assert ws.release_blocked(lambda j: True) == []
    assert store.JOB_QUEUE.qsize() == 1


@pytest.mark.usefixtures("_isolate")
def test_release_blocked_by_cookies_only_need_cookies_jobs(ws):
    put_job_youtube_block(ws, youtube_job("c1", retry_at=time.time() + 900, need_cookies=True))
    put_job_youtube_block(ws, youtube_job("c2", retry_at=time.time() + 900, need_cookies=False))
    assert ws.release_blocked(lambda j: j.get("need_cookies")) == ["c1"]
    assert ws.JOBS["c2"].get("retry_at")


@pytest.mark.usefixtures("_isolate")
def test_release_blocked_saves_state_to_disk(ws, tmp_path):
    put_job_youtube_block(ws, youtube_job("s1", retry_at=time.time() + 900))
    ws.release_blocked(lambda j: True)
    data = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
    saved = {j["id"]: j for j in data["jobs"]}
    assert "retry_at" not in saved["s1"]


@pytest.mark.usefixtures("_isolate")
def test_more_summary_jobs_ignores_waiting_summary(ws):
    put_job_youtube_block(ws, youtube_job("m1", summary=True, retry_at=time.time() + 900))
    assert ws._more_summary_jobs() is False
    put_job_youtube_block(ws, youtube_job("m2", summary=True))
    assert ws._more_summary_jobs() is True


@pytest.mark.usefixtures("_isolate")
def test_more_summary_jobs_ignores_due_but_not_yet_released_job(ws):
    # the retry time has passed, retry_loop has not cleared the mark yet: by spec such jobs are not counted
    put_job_youtube_block(ws, youtube_job("m3", summary=True, retry_at=time.time() - 1))
    assert ws._more_summary_jobs() is False


@pytest.mark.usefixtures("_isolate")
def test_rerun_waiting_job_runs_now(ws, monkeypatch):
    put_job_youtube_block(
        ws, youtube_job("rr1", retry_at=time.time() + 3600, block_retries=2, need_cookies=True, stage="ждёт", reruns=0)
    )
    r = call(ws, "POST", "/v1/jobs/rr1/rerun")
    assert r["status"] == 200, r
    j = ws.JOBS["rr1"]
    assert j["status"] == "queued" and j["reruns"] == 1
    for k in ("retry_at", "block_retries", "need_cookies", "stop_requested"):
        assert k not in j
    assert store.JOB_QUEUE.get_nowait() == "rr1"


@pytest.mark.usefixtures("_isolate")
def test_rerun_error_after_exhausted_clears_block_fields(ws):
    put_job_youtube_block(
        ws, youtube_job("rr4", status="error", error="YouTube ...", block_retries=2, need_cookies=False)
    )
    r = call(ws, "POST", "/v1/jobs/rr4/rerun")
    assert r["status"] == 200
    assert ws.JOBS["rr4"]["status"] == "queued" and "block_retries" not in ws.JOBS["rr4"]


@pytest.mark.usefixtures("_isolate")
def test_stop_waiting_job_is_stopped_and_not_run(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    put_job_youtube_block(ws, youtube_job("st1", retry_at=time.time() + 600, block_retries=1, stage="x"))
    r = call(ws, "POST", "/v1/jobs/st1/stop")
    assert r["status"] == 200
    assert ws.JOBS["st1"]["status"] == "stopped" and ws.JOBS["st1"]["stage"] == ""
    run_worker(ws, "st1")
    assert calls == []
    assert ws.release_blocked(lambda j: True) == []  # retry_loop does not revive a stopped job


@pytest.mark.usefixtures("_isolate")
def test_stop_all_includes_waiting_jobs(ws):
    put_job_youtube_block(ws, youtube_job("sa1", retry_at=time.time() + 600))
    put_job_youtube_block(ws, youtube_job("sa2"))
    r = call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert sorted(r["json"]["stopped"]) == ["sa1", "sa2"]
    assert ws.JOBS["sa1"]["status"] == "stopped"


@pytest.mark.usefixtures("_isolate")
def test_delete_waiting_job_removes_it_and_files(ws, tmp_path):
    out = tmp_path / "res" / "lesson.md"
    out.parent.mkdir()
    out.write_text("x", encoding="utf-8")
    put_job_youtube_block(ws, youtube_job("d1", retry_at=time.time() + 600, outputs=[str(out)]))
    r = call(ws, "DELETE", "/v1/jobs/d1?files=true")
    assert r["status"] == 200
    assert r["json"]["was"] == "queued" and r["json"].get("pending") is None
    assert "d1" not in ws.JOBS
    assert not out.exists()


@pytest.mark.usefixtures("_isolate")
def test_delete_waiting_job_without_files_keeps_them(ws, tmp_path):
    out = tmp_path / "keep.md"
    out.write_text("x", encoding="utf-8")
    put_job_youtube_block(ws, youtube_job("d2", retry_at=time.time() + 600, outputs=[str(out)]))
    assert call(ws, "DELETE", "/v1/jobs/d2")["status"] == 200
    assert out.exists()


@pytest.mark.usefixtures("_isolate")
def test_delete_pending_on_running_block_removes_job_and_files(ws, monkeypatch, tmp_path):
    """✕ on a running job YouTube blocked: after the stop the job and its files go."""
    out = tmp_path / "partial.md"
    out.write_text("x", encoding="utf-8")
    gate = threading.Event()

    def run(job):
        job["outputs"] = [str(out)]
        gate.wait(5)
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("d3"))
    t = threading.Thread(target=run_worker, args=(ws, "d3"), daemon=True)
    t.start()
    assert wait_until(lambda: ws.JOBS["d3"]["status"] == "running")
    r = call(ws, "DELETE", "/v1/jobs/d3?files=true")
    assert r["json"]["pending"] is True
    gate.set()
    t.join(10)
    assert "d3" not in ws.JOBS
    assert not out.exists()


@pytest.mark.usefixtures("_isolate")
def test_stop_during_block_wait_race_is_stopped(ws, monkeypatch):
    """ "Stop" arrived while yt_call waits for YouTube's answer — the job is not deferred."""
    gate = threading.Event()

    def run(job):
        gate.wait(5)
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("race1"))
    t = threading.Thread(target=run_worker, args=(ws, "race1"), daemon=True)
    t.start()
    assert wait_until(lambda: ws.JOBS["race1"]["status"] == "running")
    assert call(ws, "POST", "/v1/jobs/race1/stop")["status"] == 200
    gate.set()
    t.join(10)
    j = ws.JOBS["race1"]
    assert j["status"] == "stopped" and not j.get("retry_at")


@pytest.mark.usefixtures("_isolate")
def test_rerun_while_worker_still_running_does_not_double_queue(ws, monkeypatch):
    """The block ended (queued + retry_at), the user pressed ▶ — one job."""
    calls = []

    def run(job):
        calls.append(job["id"])
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job_youtube_block(ws, youtube_job("dup1"))
    run_worker(ws, "dup1")
    assert ws.JOBS["dup1"]["status"] == "queued"
    assert call(ws, "POST", "/v1/jobs/dup1/rerun")["status"] == 200
    assert store.JOB_QUEUE.qsize() == 1


@pytest.mark.parametrize(
    "other, on, unloads",
    [
        ({}, True, 1),
        ({"status": "queued"}, True, 0),
        ({"status": "queued", "retry_at": 9e12}, True, 1),
        ({"status": "queued", "summary_deferred": True}, True, 0),
        ({}, False, 0),
    ],
    ids=["queue-empty", "next-job-waits", "only-a-blocked-link", "summary-still-to-come", "switched-off"],
)
def test_whisper_leaves_the_gpu_when_the_queue_is_empty(ws, monkeypatch, env, other, on, unloads):
    # Risk: Whisper holds 4 GB for half an hour next to the text model, or is loaded again for every file.
    manager = _use_mgr(monkeypatch, ws)
    monkeypatch.setattr(config, "UNLOAD_AFTER_QUEUE", on)
    if other:
        put_live(job("g2", **other))
    j = job("g1", status="done")
    put_live(j)
    worker._finish_job("g1", j, False, False)
    assert manager.unloads == unloads


def test_a_failed_unload_after_the_queue_does_not_leave_a_caller_waiting(ws, monkeypatch, env):
    # Risk: the error ends the worker thread, and no job runs until a restart of the server.
    manager = _use_mgr(monkeypatch, ws)
    monkeypatch.setattr(config, "UNLOAD_AFTER_QUEUE", True)
    monkeypatch.setattr(manager, "unload", lambda *a, **k: 1 / 0)
    j = job("g1", status="done")
    put_live(j)
    done = ws.JOB_EVENTS["g1"] = threading.Event()
    worker._finish_job("g1", j, False, False)
    assert done.is_set()
