"""app/jobs/worker.py and the job services: while YouTube blocks the downloads: retries, release, stop, rerun, delete, unloading the model."""

import json
import re
import threading
import time
from pathlib import Path

import pytest

from app import config
from app.errors.job_errors import YtBlocked
from app.jobs import store, url_job, worker
from helpers import _block_run, _isolate, _ws_module, call, gate, put_job_youtube_block, run_worker, youtube_job
from worker_helpers import _use_mgr, env, job, put_live


def wait_until(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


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
