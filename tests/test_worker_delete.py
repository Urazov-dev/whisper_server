"""app/jobs/worker.py and the job services: deleting jobs, with and without their result files."""

import threading

import pytest

from app import config
from app.jobs import runners, store, worker
from helpers import (
    WS,
    enqueue,
    enqueue_jobs_delete,
    gate,
    gate_jobs_delete,
    http_delete,
    inbox,
    isolated,
    make_url_job,
    scripts,
    sleep_download,
    status_of,
    wait_status,
    wait_status_stop_download,
    wait_until as wait_until_stop_download,
    worker_stop_download,
)
from worker_helpers import job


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
