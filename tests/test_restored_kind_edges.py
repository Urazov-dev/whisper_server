"""Edge cases of the split of app/jobs/store.py restore_jobs into _read_saved_state, _restored_kind and
_requeue_unfinished. Offline: the state file is in tmp_path, the job queue is a private queue.Queue, and the
file deletion of purged jobs is faked (delete_job_files is looked up in store, so it is patched there).
Every branch of _restored_kind is checked on its own, then restore_jobs is checked on a mixed list."""
import json
import queue

import pytest

from app import config
from app.jobs import store

PENDING_FILES = {"files": ["C:\\media\\out\\x.md"]}


@pytest.fixture
def restore_env(monkeypatch, tmp_path):
    """store.py with its own state file, an empty private queue, and no live jobs before/after the test."""
    path = tmp_path / "jobs_state.json"
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(store, "_state_unread", False)
    purged = []
    monkeypatch.setattr(store, "delete_job_files", lambda j: purged.append(j["id"]))
    with store.JOBS_LOCK:
        store.JOBS.clear()
    yield path, purged
    with store.JOBS_LOCK:
        store.JOBS.clear()


def job(jid="j1", status="queued", **kw):
    base = {"id": jid, "status": status, "path": f"C:\\media\\{jid}.mp3", "created": "2026-12-01T10:00:00",
            "kind": "local", "formats": ["md"]}
    base.update(kw)
    return base


def kind(j):
    """_restored_kind under the lock, as restore_jobs calls it."""
    with store.JOBS_LOCK:
        return store._restored_kind(j)


def write_saved(path, jobs):
    path.write_text(json.dumps({"version": 1, "jobs": jobs}, ensure_ascii=False), encoding="utf-8")


# --- _restored_kind: entries that are skipped ------------------------------------------------------

@pytest.mark.parametrize("entry", [None, "j1", 7, [], ["j1"], True])
def test_non_dict_entry_is_skipped(entry):
    assert kind(entry) == "skip"


@pytest.mark.parametrize("extra", [{}, {"id": None}, {"id": 7}, {"id": ["j1"]}])
def test_missing_or_non_string_id_is_skipped(extra):
    j = {"status": "queued", "path": "x"}
    j.update(extra)
    assert kind(j) == "skip"


def test_id_already_in_list_is_skipped_and_live_job_untouched():
    live = job("dup", status="running")
    with store.JOBS_LOCK:
        store.JOBS["dup"] = live
    saved = job("dup", status="queued")
    assert kind(saved) == "skip"
    assert store.JOBS["dup"] is live and live["status"] == "running"


@pytest.mark.parametrize("status", ["paused", "", None, "removed", "QUEUED", "Done"])
def test_unknown_or_transient_status_is_skipped(status):
    j = job(status=status)
    if status is None:
        del j["status"]
    assert kind(j) == "skip"


# --- _restored_kind: pending delete (the x was pressed on a running job) -------------------------

def test_pending_delete_with_files_is_purged_and_not_listed(restore_env):
    j = job("p1", status="running", pending_delete=PENDING_FILES)
    assert kind(j) == "purge"
    assert "p1" not in store.JOBS


@pytest.mark.parametrize("pending", [{}, {"files": []}, {"files": None}, {"other": 1}, "yes", True, 0, []])
def test_pending_delete_without_files_is_skipped(pending):
    j = job("p2", status="running", pending_delete=pending)
    assert kind(j) == "skip"


def test_pending_delete_none_is_not_a_pending_delete():
    # the key present with None is a normal job (queued -> resume), not a pending delete
    j = job("p3", status="queued", pending_delete=None)
    assert kind(j) == "resume"


def test_pending_delete_wins_over_stop_requested_on_running_job():
    j = job("p4", status="running", stop_requested=True, pending_delete={"files": []})
    assert kind(j) == "skip"
    assert j["status"] == "running" and j["stop_requested"] is True  # not changed


def test_restore_purges_pending_delete_files_and_does_not_list_it(restore_env):
    path, purged = restore_env
    write_saved(path, [job("p5", status="running", pending_delete=PENDING_FILES), job("ok", status="done")])
    assert store.restore_jobs() == 0
    assert purged == ["p5"]
    assert list(store.JOBS) == ["ok"]


# --- _restored_kind: stop that did not finish ---------------------------------------------------

def test_running_with_stop_requested_becomes_stopped_and_is_kept():
    j = job("s1", status="running", stop_requested=True, planned_outputs=["a.md"], stage="идёт")
    assert kind(j) == "keep"
    assert j["status"] == "stopped" and j["stage"] == ""
    assert "stop_requested" not in j and "planned_outputs" not in j
    assert j["finished"]


def test_queued_with_stop_requested_is_not_turned_into_stopped():
    # only a running job can be a stop that did not finish; a queued one goes back to the queue as it was
    j = job("s2", status="queued", stop_requested=True)
    assert kind(j) == "resume"
    assert j["status"] == "queued" and j["stop_requested"] is True


# --- _restored_kind: finished and failed jobs ----------------------------------------------------

@pytest.mark.parametrize("status", ["done", "error", "stopped"])
def test_finished_jobs_are_kept_unchanged(status):
    j = job("f1", status=status, resume={"done": []}, interrupts=2)
    before = dict(j)
    assert kind(j) == "keep"
    assert j == before


# --- _requeue_unfinished: counters, stage text and the MAX_RESUMES boundary -----------------------

def test_queued_job_without_resumes_gets_empty_stage_and_no_counters():
    j = job("q1", status="queued", stage="старое")
    assert kind(j) == "resume"
    assert j["status"] == "queued" and j["stage"] == ""
    assert "interrupts" not in j and "resumed" not in j


def test_running_job_is_counted_as_interrupted_and_resumed():
    j = job("r1", status="running", started="2026-12-01T10:05:00")
    assert kind(j) == "resume"
    assert j["interrupts"] == 1 and j["resumed"] == 1
    assert j["stage"] == "ждёт продолжения после перезапуска"


def test_resumed_queued_job_gets_waiting_stage_text():
    j = job("r2", status="queued", resumed=2)
    assert kind(j) == "resume"
    assert j["stage"] == "ждёт продолжения после перезапуска"


def test_folder_link_interrupts_key_wins_over_resumed_counter():
    # interrupts is reset after each finished file of a folder; resumed is the total for the list
    j = job("r3", status="running", interrupts=0, resumed=5)
    assert kind(j) == "resume"
    assert j["interrupts"] == 1 and j["resumed"] == 6


def test_interrupts_none_counts_as_zero():
    j = job("r4", status="running", interrupts=None, resumed=None)
    assert kind(j) == "resume"
    assert j["interrupts"] == 1 and j["resumed"] == 1


@pytest.mark.parametrize("resumed, expected_kind, expected_status",
                         [(0, "resume", "queued"), (2, "resume", "queued"),
                          (3, "keep", "error"), (4, "keep", "error")])
def test_max_resumes_boundary_for_running_job(monkeypatch, resumed, expected_kind, expected_status):
    # MAX_RESUMES=3: the 3rd interruption in a row is still resumed (interrupts 3 is not > 3);
    # the 4th one is an error, which restore lists ("keep") without queueing it
    monkeypatch.setattr(config, "MAX_RESUMES", 3)
    j = job("b1", status="running", resumed=resumed, planned_outputs=["x.md"], resume={"done": []})
    assert kind(j) == expected_kind
    assert j["status"] == expected_status
    if expected_status == "error":
        assert j["stage"] == "" and j["finished"]
        assert "resume" not in j and "planned_outputs" not in j
        assert j["error"].startswith(f"задача прерывалась {resumed + 1} раз подряд")


def test_error_text_counts_interrupts_key_not_resumed(monkeypatch):
    monkeypatch.setattr(config, "MAX_RESUMES", 1)
    j = job("b2", status="running", interrupts=1, resumed=9)  # interrupts 2 > 1: error, count from interrupts
    assert kind(j) == "keep"  # an error job is listed, not queued
    assert j["status"] == "error" and "2 раз" in j["error"]


def test_queued_job_over_limit_becomes_error_without_new_interrupt(monkeypatch):
    monkeypatch.setattr(config, "MAX_RESUMES", 2)
    j = job("b3", status="queued", interrupts=3, resumed=3)
    assert kind(j) == "keep"
    assert j["status"] == "error" and j["interrupts"] == 3  # no extra count for a queued job
    assert j["error"].startswith("задача прерывалась 3 раз подряд")


def test_queued_job_over_limit_without_resumed_key_is_error_not_crash(monkeypatch):
    monkeypatch.setattr(config, "MAX_RESUMES", 2)
    j = job("b4", status="queued", interrupts=3)
    assert kind(j) == "keep"
    assert j["status"] == "error"


def test_retry_at_keeps_stage_text_of_youtube_wait():
    j = job("y1", status="running", retry_at=4102444800.0, stage="YouTube блокирует запросы")
    assert kind(j) == "resume"
    assert j["status"] == "queued"
    assert j["stage"] == "YouTube блокирует запросы"  # not overwritten
    assert j["retry_at"] == 4102444800.0


def test_retry_at_zero_is_treated_as_no_wait():
    j = job("y2", status="queued", retry_at=0, resumed=1, stage="")
    assert kind(j) == "resume"
    assert j["stage"] == "ждёт продолжения после перезапуска"


# --- restore_jobs on a mixed list ----------------------------------------------------------------

def test_restore_mixed_list_counts_and_order(restore_env):
    path, purged = restore_env
    write_saved(path, [
        job("a_queued", status="queued", created="2026-12-01T09:00:00"),
        job("b_running", status="running", started="2026-12-01T09:30:00", created="2026-12-01T09:10:00"),
        job("c_deferred", status="queued", summary_deferred=True, created="2026-12-01T08:00:00"),
        job("d_done", status="done"),
        job("e_bad_status", status="weird"),
        "not a dict",
        job("f_stop", status="running", stop_requested=True),
        job("g_over", status="running", resumed=config.MAX_RESUMES),
        job("p_purge", status="error", pending_delete=PENDING_FILES),
    ])
    assert store.restore_jobs() == 3  # a_queued, b_running, c_deferred (f_stop and g_over are not resumed)
    queued = [store.JOB_QUEUE.get_nowait() for _ in range(store.JOB_QUEUE.qsize())]
    # running first, then by queueing time; the deferred batch summary goes last
    assert queued == ["b_running", "a_queued", "c_deferred"]
    assert store.JOBS["f_stop"]["status"] == "stopped"
    assert store.JOBS["g_over"]["status"] == "error"
    assert "e_bad_status" not in store.JOBS and "p_purge" not in store.JOBS
    assert purged == ["p_purge"]


def test_restore_without_state_file_returns_zero_and_queues_nothing(restore_env):
    path, purged = restore_env
    assert not path.exists()
    assert store.restore_jobs() == 0
    assert store.JOB_QUEUE.empty() and purged == []


def test_restore_saves_back_the_normalised_state(restore_env):
    path, _ = restore_env
    write_saved(path, [job("n1", status="running", stop_requested=True)])
    store.restore_jobs()
    saved = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    assert [(j["id"], j["status"]) for j in saved] == [("n1", "stopped")]
