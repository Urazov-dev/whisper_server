"""app/jobs/worker.py and the job services: stopping a job and running it again."""

import threading
from pathlib import Path

import pytest

from app.jobs import runners
from app.transcription import audio as audio_mod, models as models_mod
from helpers import (
    AUDIO,
    CountingEngine,
    MgrFake,
    _real_runners,
    _wait_status,
    _ws_module,
    asgi_call,
    drain,
    gate,
    job_dict_stop_rerun,
    read_state,
    rerun,
    state_stop_rerun,
    stop,
    url_job_dict,
    worker_stop_rerun,
)
from worker_helpers import _hammer, job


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
