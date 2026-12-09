"""DELETE /v1/jobs/{id}, protection against deleting a running job and the worker skipping a removed queued job.

The endpoint is called as a function (delete_job) because httpx is not installed and TestClient is unavailable.
Route registration in the app is checked separately."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.routing import APIRoute
from app import config
from app.jobs import runners


@pytest.fixture
def gate(ws, monkeypatch):
    """Replaces run_local_job: block*.mp3 files hold the worker (status running) until release,
    boom*.mp3 fail with an error, the rest finish at once. calls — the real start order."""
    g = SimpleNamespace(release=threading.Event(), calls=[])

    def fake_run(job):
        g.calls.append(job["id"])
        name = Path(job["path"]).name
        if name.startswith("block"):
            g.release.wait(5)
        if name.startswith("boom"):
            raise RuntimeError("boom")
        job.update(status="done", progress=100)

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    yield g
    g.release.set()


def enqueue(ws, name, out_dir=None):
    job, ev = ws.enqueue_job(Path(name), Path(out_dir or "."), "large-v3", ["md"], "ru", "transcribe",
                             None, None, None, None, source="test")
    return job, ev


def status_of(ws, job_id):
    return ws.JOBS[job_id]["status"] if job_id in ws.JOBS else None


def test_route_registered_for_delete_and_get(ws):
    routes = [r for r in ws.app.routes if isinstance(r, APIRoute) and r.path == "/v1/jobs/{job_id}"]
    methods = set().union(*(r.methods for r in routes))
    assert {"GET", "DELETE"} <= methods
    delete_route = next(r for r in routes if "DELETE" in r.methods)
    assert delete_route.endpoint is ws.delete_job


def test_delete_done_job_removes_it(ws, gate, wait_for):
    job, _ = enqueue(ws, "ok.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    res = ws.delete_job(job["id"], authorization=None)
    assert res == {"ok": True, "removed": job["id"], "was": "done", "deleted": 0}
    assert job["id"] not in ws.JOBS
    with pytest.raises(Exception) as e:
        ws.get_job(job["id"], None)
    assert e.value.status_code == 404
    assert all(j["id"] != job["id"] for j in ws.list_jobs(None))


def test_delete_error_job(ws, gate, wait_for):
    job, _ = enqueue(ws, "boom.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "error", msg="job error")
    assert ws.delete_job(job["id"], authorization=None)["was"] == "error"
    assert job["id"] not in ws.JOBS


def test_delete_queued_job_sets_event_and_never_runs(ws, gate, wait_for):
    blocker, _ = enqueue(ws, "block-1.mp3")
    wait_for(lambda: status_of(ws, blocker["id"]) == "running", msg="blocker running")
    queued, ev = enqueue(ws, "queued.mp3")
    assert status_of(ws, queued["id"]) == "queued"
    assert not ev.is_set()

    res = ws.delete_job(queued["id"], authorization=None)
    assert res["was"] == "queued"
    assert ev.is_set(), "threading.Event of a removed job must be set so waiters return"
    assert queued["id"] not in ws.JOB_EVENTS
    assert queued["id"] not in ws.JOBS

    gate.release.set()
    after, _ = enqueue(ws, "after.mp3")  # FIFO: the worker reaches the deleted job before this one
    wait_for(lambda: status_of(ws, after["id"]) == "done", msg="later job done")
    assert queued["id"] not in gate.calls, "removed queued job must not be run by the worker"
    assert blocker["id"] in gate.calls and after["id"] in gate.calls


def test_delete_running_job_is_pending_then_removed_after_run(ws, gate, wait_for):
    """A running job is not refused: it is stopped and removed after the stop."""
    job, _ = enqueue(ws, "block-run.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "running", msg="job running")
    res = ws.delete_job(job["id"], authorization=None)
    assert res == {"ok": True, "removed": job["id"], "was": "running", "pending": True}
    assert job["id"] in ws.JOBS and ws.JOBS[job["id"]]["stop_requested"] is True

    gate.release.set()
    wait_for(lambda: job["id"] not in ws.JOBS, msg="job removed after run")
    assert job["status"] == "removed"


def test_delete_unknown_job_404(ws):
    with pytest.raises(Exception) as e:
        ws.delete_job("nosuchid", authorization=None)
    assert e.value.status_code == 404


def test_second_delete_of_same_job_404(ws, gate, wait_for):
    job, _ = enqueue(ws, "twice.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    assert ws.delete_job(job["id"], authorization=None)["ok"] is True
    with pytest.raises(Exception) as e:
        ws.delete_job(job["id"], authorization=None)
    assert e.value.status_code == 404


def test_delete_one_job_leaves_others(ws, gate, wait_for):
    a, _ = enqueue(ws, "a.mp3")
    b, _ = enqueue(ws, "b.mp3")
    wait_for(lambda: status_of(ws, a["id"]) == "done" and status_of(ws, b["id"]) == "done", msg="both done")
    ws.delete_job(a["id"], authorization=None)
    assert a["id"] not in ws.JOBS and b["id"] in ws.JOBS


def test_delete_keeps_result_files_on_disk(ws, gate, wait_for, tmp_path):
    out = tmp_path / "result.md"
    out.write_text("текст", encoding="utf-8")
    job, _ = enqueue(ws, "keep.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    ws.JOBS[job["id"]]["outputs"] = [str(out)]
    ws.delete_job(job["id"], authorization=None)
    assert out.read_text(encoding="utf-8") == "текст"


def test_concurrent_deletes_of_queued_job_only_one_wins(ws, gate):
    blocker, _ = enqueue(ws, "block-c.mp3")
    queued, _ = enqueue(ws, "queued-c.mp3")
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
    gate.release.set()


def test_api_key_required_when_set(ws, gate, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    job, _ = enqueue(ws, "auth.mp3")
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


def test_auth_checked_before_lookup(ws, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    with pytest.raises(Exception) as e:
        ws.delete_job("nosuchid", authorization=None)
    assert e.value.status_code == 401, "без ключа не должно быть видно, существует ли задача"


def test_no_auth_needed_when_api_key_empty(ws, gate, wait_for):
    job, _ = enqueue(ws, "open.mp3")
    wait_for(lambda: status_of(ws, job["id"]) == "done", msg="job done")
    assert ws.delete_job(job["id"], authorization=None)["ok"] is True


def test_removed_queued_job_gets_removed_status_and_health_ignores_it(ws, gate, wait_for):
    """Review: a waiter with wait=true sees status=removed; /health does not count removed jobs."""
    blocker, _ = enqueue(ws, "block_h.mp3")
    wait_for(lambda: status_of(ws, blocker["id"]) == "running", msg="blocker running")
    queued, ev = enqueue(ws, "later_h.mp3")
    assert ws.health()["jobs_queued"] == 1
    res = ws.delete_job(queued["id"], authorization=None)
    assert res["was"] == "queued"
    assert queued["status"] == "removed"  # the same dict the waiter holds
    assert ev.is_set()
    assert ws.health()["jobs_queued"] == 0
    gate.release.set()
