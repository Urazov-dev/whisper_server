"""app/jobs/worker.py and the job services: the steps of the worker and the errors of the job service."""

import ast
import queue
import threading
import time
from pathlib import Path

import pytest

from app import config
from app.errors.job_errors import JobStopped, YtBlocked
from app.jobs import md_summary, runners, store, transitions, url_job, worker
from app.jobs.store import JOB_EVENTS, JOBS
from helpers import CONFLICT_RERUN_RUNNING, _add_job, rerun, stop, worker as worker_job_service_errors
from worker_helpers import env, job, put_live

WORKER_PATH = Path(worker_job_service_errors.__file__)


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


def test_take_job_missing_id_returns_none():
    assert transitions.take("nope") is None


@pytest.mark.parametrize("status", ["running", "done", "error", "stopped", "removed"])
def test_take_job_only_takes_queued_jobs(env, status):
    put_live(job("t1", status=status))
    assert transitions.take("t1") is None
    assert JOBS["t1"]["status"] == status


def test_take_job_future_retry_at_is_left_queued(env):
    j = job("t2", status="queued", retry_at=time.time() + 600)
    put_live(j)
    assert transitions.take("t2") is None
    assert j["status"] == "queued" and j["retry_at"] > time.time()


def test_take_job_past_retry_at_is_taken_and_retry_at_removed(env):
    j = job("t3", status="queued", retry_at=time.time() - 1, stop_requested=True)
    put_live(j)
    taken = transitions.take("t3")
    assert taken is j
    assert j["status"] == "running"
    assert "retry_at" not in j and "stop_requested" not in j


def test_take_job_retry_at_zero_is_taken(env):
    j = job("t4", status="queued", retry_at=0)
    put_live(j)
    assert transitions.take("t4") is j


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
    assert transitions.block(j, YtBlocked(need_cookies=True)) is False
    assert j["status"] == "queued" and j["block_retries"] == 2
    assert before + 60 - 1 <= j["retry_at"] <= time.time() + 60 + 1
    assert j["need_cookies"] is True
    assert "повтор в" in j["stage"]


def test_yt_block_missing_counter_uses_first_delay(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    j = job("y2")
    transitions.block(j, YtBlocked(need_cookies=False))
    assert j["block_retries"] == 1
    assert j["retry_at"] <= time.time() + 30 + 1


def test_yt_block_after_last_delay_is_error_with_text(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0, 60.0])
    j = job("y3", block_retries=2, stage="старое")
    assert transitions.block(j, YtBlocked(need_cookies=False)) is False
    assert j["status"] == "error" and j["stage"] == ""
    assert j["error"].startswith("YouTube блокирует")
    assert "retry_at" not in j


def test_yt_block_with_no_delays_configured_fails_at_once(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [])
    j = job("y4")
    transitions.block(j, YtBlocked(need_cookies=True))
    assert j["status"] == "error"


def test_yt_block_when_user_stopped_meanwhile_is_stopped_and_reported(monkeypatch, env):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [30.0])
    j = job("y5", stop_requested=True)
    assert transitions.block(j, YtBlocked(need_cookies=True)) is True
    assert j["status"] == "stopped" and "retry_at" not in j


def test_run_job_yt_block_returns_stopped_flag(monkeypatch, env):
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
