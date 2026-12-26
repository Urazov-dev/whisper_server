"""app/jobs/store.py: job state on disk — save, restore after restart, public views, result file deletion."""

import ast
import json
import logging
import os
import queue
import threading
import time
from pathlib import Path

import pytest

import app.summary.llm as llm_mod
from app import config
from app.errors.job_errors import YtBlocked
from app.jobs import md_summary, state_file, store, url_job
from helpers import (
    FlakyRead,
    _block_run,
    _idle_worker,
    _isolate,
    _real_runners,
    _ws_module,
    asgi_call,
    deferred_job,
    drain,
    enqueue,
    enqueue_local,
    fake_time,
    gate,
    http_delete,
    inbox,
    job_dict,
    job_dict_stop_rerun,
    llm_srv,
    local_env,
    locked_error,
    make_done_summary_job,
    make_job,
    md_file,
    parked,
    permission_error,
    put_job,
    put_job_youtube_block,
    read_state,
    real_runners,
    rerun,
    run_worker,
    saved_text,
    state,
    state_stop_rerun,
    stop,
    url_job_dict,
    url_job_dict as url_job_dict_stop_rerun,
    wait_status,
    write_state,
    youtube_job,
)


def _flaky_replace(real, failures, exc_factory):
    """An os.replace that fails the first `failures` times, then works for real."""
    calls = {"n": 0}

    def replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise exc_factory()
        return real(src, dst)

    return replace, calls


REAL_QUEUE = store.JOB_QUEUE  # the queue the shared worker reads (tests replace store.JOB_QUEUE for a while)


def use_real_queue(monkeypatch):
    monkeypatch.setattr(store, "JOB_QUEUE", REAL_QUEUE)


def _write_state(jobs):
    Path(config.STATE_FILE).write_text(
        json.dumps({"version": 1, "saved": "2026-12-09T10:00:00", "jobs": jobs}, ensure_ascii=False), encoding="utf-8"
    )


def _md_job(env, name, deferred=False, **changes):
    """A kind=md job as save_jobs would have saved it (the queue is replaced — the worker does not take it)."""
    job, _ = md_summary.enqueue_md_summary(md_file(env.tmp, name), env.tmp, "ru", deferred=deferred)
    job = dict(job)
    job.update(changes)
    return job


def _reset_with_state(ws, jobs):
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()
    _write_state(jobs)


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
    base = {
        "id": jid,
        "status": status,
        "path": f"C:\\media\\{jid}.mp3",
        "created": "2026-12-01T10:00:00",
        "kind": "local",
        "formats": ["md"],
    }
    base.update(kw)
    return base


def kind(j):
    """_restored_kind under the lock, as restore_jobs calls it."""
    with store.JOBS_LOCK:
        return store._restored_kind(j)


def write_saved(path, jobs):
    path.write_text(json.dumps({"version": 1, "jobs": jobs}, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def store_state(monkeypatch, tmp_path):
    """store.py pointed at its own state file and an empty queue; JOBS is restored afterwards."""
    path = tmp_path / "jobs_state.json"
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(store, "_state_unread", False)
    monkeypatch.setattr(store, "_state_held_logged", False)
    with store.JOBS_LOCK:
        before = dict(store.JOBS)
        store.JOBS.clear()
    yield path
    with store.JOBS_LOCK:
        store.JOBS.clear()
        store.JOBS.update(before)


def _write_state_youtube_block(path, jobs):
    path.write_text(json.dumps({"version": 1, "jobs": jobs}, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- batch summaries (variant A)


def test_restart_orders_deferred_summary_after_plain_jobs(ws, monkeypatch, tmp_path):
    """After a restart a deferred summary is queued AFTER all other jobs, even if it was created earlier."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)  # the real worker waits on its own queue — it does not interfere
    _idle_worker(ws)
    put_job(
        ws,
        id="deferred1",
        status="queued",
        summary=True,
        summary_deferred=True,
        started="2026-12-01T10:05:00",
        created="2026-12-01T10:00:00",
        transcript_done={"outputs": [], "stem": "x", "info": {}},
    )
    put_job(ws, id="plain1", status="queued", summary=False, created="2026-12-02T10:00:00")
    put_job(ws, id="summ1", status="queued", summary=True, created="2026-12-03T10:00:00")
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert store.restore_jobs() == 3
    order = [q.get_nowait() for _ in range(3)]
    assert order == ["plain1", "summ1", "deferred1"]


def test_restart_deferred_job_does_summary_only_no_retranscription(ws, local_env, wait_for, tmp_path):
    """Job deferred, service restarted: on resume the transcription is not repeated, only the summary runs."""
    _idle_worker(ws)
    local_env.unloads.clear()
    job, md = deferred_job(ws, local_env, "lec.mp3", id="rst1")
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    calls = len(local_env.calls)
    assert store.restore_jobs() == 1
    restored = ws.JOBS["rst1"]
    wait_for(lambda: restored["status"] in ("done", "error"), msg="восстановленная задача")
    assert restored["status"] == "done", restored.get("error")
    assert len(local_env.calls) == calls  # no second transcription
    assert any(Path(x).name.startswith("summary_") for x in restored["outputs"])
    assert "summary_deferred" not in restored
    assert local_env.mgr.unloads >= 1  # Whisper unloaded before the summary
    assert local_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]


def test_youtube_retry_summary_job_does_not_defer_others(ws, local_env, monkeypatch):
    """A job with a summary waiting for a YouTube block to lift (retry_at) does not count as "summary in the queue"."""
    _idle_worker(ws)
    put_job(
        ws,
        id="ytwait",
        status="queued",
        kind="url",
        summary=True,
        retry_at=time.time() + 3600,
        path="https://example.com/v/1",
    )
    assert store.summary_jobs_queued() is False
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "summary_deferred" not in job
    assert any(Path(x).name.startswith("summary_") for x in job["outputs"])


@pytest.mark.parametrize(
    "status, expected", [("queued", True), ("running", False), ("done", False), ("stopped", False), ("error", False)]
)
def test_summary_jobs_queued_counts_only_queued_summary_jobs(ws, status, expected):
    put_job(ws, id="sq1", status=status, summary=True)
    assert store.summary_jobs_queued() is expected


def test_summary_jobs_queued_excludes_self_and_plain_jobs(ws):
    put_job(ws, id="self1", status="queued", summary=True)
    put_job(ws, id="plain2", status="queued", summary=False)
    assert store.summary_jobs_queued(exclude="self1") is False
    assert store.summary_jobs_queued(exclude="other") is True


# ---------------------------------------------------------------- batched mode and resume after a restart


def test_save_writes_only_persisted_statuses(state, _ws_module):
    ws = _ws_module
    for jid, st in [("q1", "queued"), ("r1", "running"), ("d1", "done"), ("e1", "error"), ("x1", "removed")]:
        ws.JOBS[jid] = job_dict(jid, status=st)
    store.save_jobs()
    saved = read_state(state.path)
    assert saved["version"] == 1 and "saved" in saved
    assert sorted(j["id"] for j in saved["jobs"]) == ["d1", "e1", "q1", "r1"]


def test_save_keeps_resume_state_and_unicode_paths(state, _ws_module):
    ws = _ws_module
    resume = {
        "done": ["a|x"],
        "written": [str(state.tmp / "Лекция.md")],
        "used": [["", "лекция"]],
        "dur": 12.5,
        "shares": {"ru": 0.9},
    }
    ws.JOBS["u1"] = url_job_dict(
        "u1",
        status="running",
        resume=resume,
        resumed=1,
        path="https://disk.yandex.ru/d/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C",
    )
    store.save_jobs()
    j = read_state(state.path)["jobs"][0]
    assert j["resume"] == resume
    assert j["path"].endswith("%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D1%8C")
    assert not Path(str(state.path) + ".tmp").exists()  # tmp replaced atomically, not left behind


def test_save_disabled_when_state_file_empty(state, _ws_module, monkeypatch):
    ws = _ws_module
    monkeypatch.setattr(config, "STATE_FILE", "")
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    assert not state.path.exists()
    assert ws.restore_jobs() == 0


def test_save_gives_up_after_all_replace_attempts_and_logs(state, _ws_module, monkeypatch, caplog):
    """replace always fails: five attempts, an error in the log, no exception outward, the previous file intact."""
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    store.save_jobs()
    before = state.path.read_text(encoding="utf-8")
    ws.JOBS["q2"] = job_dict("q2")
    replace, calls = _flaky_replace(os.replace, 10**6, lambda: PermissionError(13, "Access is denied", None, 5))
    monkeypatch.setattr(state_file, "_replace", replace)
    start = time.time()
    with caplog.at_level("ERROR", logger="whisper"):
        store.save_jobs()  # does not raise
    assert calls["n"] == 5
    assert time.time() - start < 1.0  # the pauses are short
    assert [r for r in caplog.records if "Cannot save job state" in r.getMessage()]
    assert state.path.read_text(encoding="utf-8") == before


def test_concurrent_saves_leave_valid_json(state, _ws_module):
    ws = _ws_module
    for i in range(20):
        ws.JOBS[f"j{i:02d}"] = job_dict(f"j{i:02d}", status="running" if i % 2 else "queued")

    def hammer(n):
        for k in range(15):
            ws.JOBS[f"j{n:02d}"]["progress"] = k
            store.save_jobs()

    threads = [threading.Thread(target=hammer, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(read_state(state.path)["jobs"]) == 20


def test_slow_writer_cannot_overwrite_newer_state(state, _ws_module, monkeypatch):
    """Regression: the snapshot and the write happen under STATE_LOCK, so a slow thread with an old snapshot
    cannot write the file after a newer one and bring a job back to "running"."""
    ws = _ws_module
    job = job_dict("s1", status="running")
    ws.JOBS["s1"] = job
    started, release = threading.Event(), threading.Event()
    real_dumps = json.dumps
    calls = {"n": 0}

    class SlowJson:
        def __getattr__(self, name):
            return getattr(json, name)

        def dumps(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:  # the first (old) snapshot "gets stuck" after copying
                started.set()
                release.wait(5)
            return real_dumps(*a, **k)

    monkeypatch.setattr(state_file, "json", SlowJson())
    t = threading.Thread(target=store.save_jobs)
    t.start()
    assert started.wait(5)
    job["status"] = "done"
    store.save_jobs()  # the new snapshot is written first
    release.set()
    t.join(5)
    assert read_state(state.path)["jobs"][0]["status"] == "done"


def test_restore_done_and_error_as_is(state, _ws_module):
    ws = _ws_module
    d = job_dict("d1", status="done", outputs=["C:\\x\\a.md"], duration=12.0, resumed=2)
    e = job_dict("e1", status="error", error="boom")
    write_state(state.path, [d, e])
    assert ws.restore_jobs() == 0
    assert ws.JOBS["d1"]["status"] == "done" and ws.JOBS["d1"]["resumed"] == 2
    assert ws.JOBS["e1"]["error"] == "boom"
    assert drain(state.queue) == []  # none got into the queue


def test_restore_queued_is_requeued_without_resume_mark(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("q1", status="queued")])
    assert ws.restore_jobs() == 1
    assert ws.JOBS["q1"]["status"] == "queued" and ws.JOBS["q1"]["resumed"] == 0
    assert ws.JOBS["q1"]["stage"] == ""
    assert drain(state.queue) == ["q1"]


def test_restore_running_is_resumed_and_marked(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("r1", status="running", started="2026-11-30T10:05:00", progress=40)])
    assert ws.restore_jobs() == 1
    j = ws.JOBS["r1"]
    assert j["status"] == "queued" and j["resumed"] == 1
    assert j["stage"] == "ждёт продолжения после перезапуска"
    assert j["started"] == "2026-11-30T10:05:00"  # the first start time is kept until a new run
    assert drain(state.queue) == ["r1"]
    # the mark is on disk at once: the counter is not lost on the next failure
    assert read_state(state.path)["jobs"][0]["resumed"] == 1


def test_restore_skips_duplicate_and_malformed_entries(state, _ws_module):
    ws = _ws_module
    entries = [
        job_dict("dup", status="queued"),
        job_dict("dup", status="queued"),  # the same id a second time
        "не словарь",
        {"status": "queued"},  # no id
        {"id": 42, "status": "queued"},  # id is not a string
        job_dict("rm", status="removed"),  # not a persistent status
        job_dict("weird", status="paused"),
    ]
    write_state(state.path, entries)
    assert ws.restore_jobs() == 1
    assert sorted(ws.JOBS) == ["dup"]
    assert drain(state.queue) == ["dup"]


def test_restore_does_not_override_live_job(state, _ws_module):
    ws = _ws_module
    live = job_dict("L1", status="running", progress=77)
    ws.JOBS["L1"] = live
    write_state(state.path, [job_dict("L1", status="queued")])
    assert ws.restore_jobs() == 0
    assert ws.JOBS["L1"] is live and live["progress"] == 77


def test_restore_twice_does_not_double_enqueue(state, _ws_module):
    ws = _ws_module
    write_state(state.path, [job_dict("q1", status="queued")])
    assert ws.restore_jobs() == 1
    assert ws.restore_jobs() == 0
    assert drain(state.queue) == ["q1"]


def test_restore_order_running_first_then_by_creation(state, _ws_module):
    ws = _ws_module
    write_state(
        state.path,
        [
            job_dict("q_late", status="queued", created="2026-11-30T10:05:00"),
            job_dict("r_second", status="running", started="2026-11-30T10:02:00", created="2026-11-30T10:02:00"),
            job_dict("q_early", status="queued", created="2026-11-30T10:01:00"),
            job_dict("r_first", status="running", started="2026-11-30T10:00:00", created="2026-11-30T10:00:00"),
        ],
    )
    ws.restore_jobs()
    assert drain(state.queue) == ["r_first", "r_second", "q_early", "q_late"]


def test_restore_keeps_batched_flag_and_resume_state(state, _ws_module):
    ws = _ws_module
    resume = {"done": ["1|u"], "written": [], "used": [], "dur": 3.0, "shares": {}}
    write_state(
        state.path, [url_job_dict("u7", status="running", batched=True, resume=resume, started="2026-11-30T10:00:00")]
    )
    ws.restore_jobs()
    j = ws.JOBS["u7"]
    assert j["batched"] is True and j["resume"] == resume and j["resumed"] == 1


def test_roundtrip_enqueue_save_restart_restore(state, _ws_module, tmp_path):
    """Full cycle: queueing through the API, a "restart" (JOBS empty), restoring from the file."""
    ws = _ws_module
    f = tmp_path / "lecture.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe", {"path": str(f), "batched": True})
    jid = r["json"]["jobs"][0]["id"]
    assert drain(state.queue) == [jid]
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1
    assert ws.JOBS[jid]["batched"] is True and ws.JOBS[jid]["path"] == str(f.resolve())


def test_delete_queued_job_removes_it_from_file(state, _ws_module):
    ws = _ws_module
    ws.JOBS["q1"] = job_dict("q1")
    ws.JOBS["q2"] = job_dict("q2")
    store.save_jobs()
    assert ws.delete_job("q1") == {"ok": True, "removed": "q1", "was": "queued", "deleted": 0}
    assert [j["id"] for j in read_state(state.path)["jobs"]] == ["q2"]


def test_delete_running_job_is_pending_and_saved_to_file(state, _ws_module):
    ws = _ws_module
    ws.JOBS["r1"] = job_dict("r1", status="running")
    store.save_jobs()
    assert ws.delete_job("r1") == {"ok": True, "removed": "r1", "was": "running", "pending": True}
    saved = {j["id"]: j for j in read_state(state.path)["jobs"]}
    assert saved["r1"]["pending_delete"] == {"files": False}
    assert saved["r1"]["status"] == "running"


def test_prune_keeps_newest_finished_and_all_active(state, _ws_module, monkeypatch):
    ws = _ws_module
    monkeypatch.setattr(config, "MAX_JOBS_KEPT", 2)
    for i in range(4):
        ws.JOBS[f"d{i}"] = job_dict(f"d{i}", status="done", created=f"2026-11-30T10:0{i}:00")
    ws.JOBS["r"] = job_dict("r", status="running", created="2026-11-30T09:00:00")
    ws.prune_jobs()
    assert sorted(ws.JOBS) == ["d3", "r"]  # of 5 jobs (limit 2) the 3 oldest finished ones are removed
    assert sorted(j["id"] for j in read_state(state.path)["jobs"]) == ["d3", "r"]


def test_public_hides_resume_in_get_and_list(state, _ws_module):
    ws = _ws_module
    ws.JOBS["u1"] = url_job_dict("u1", status="running", resume={"done": ["x"]}, resumed=2)
    r = asgi_call(ws, "GET", "/v1/jobs/u1")
    assert r["status"] == 200 and "resume" not in r["json"] and r["json"]["resumed"] == 2
    r = asgi_call(ws, "GET", "/v1/jobs")
    assert r["status"] == 200 and all("resume" not in j for j in r["json"])
    assert ws.JOBS["u1"]["resume"] == {"done": ["x"]}  # stays in memory and on disk


def test_public_helper_is_copy_without_resume(_ws_module):
    src = {"id": "z", "resume": {"a": 1}, "status": "queued"}
    out = _ws_module.public(src)
    assert out == {"id": "z", "status": "queued"} and "resume" in src


def test_public_copies_job_before_filtering(_ws_module):
    job = {"id": "x", "resume": {}, "planned_outputs": [], "status": "done"}
    pub = _ws_module.public(job)
    assert pub == {"id": "x", "status": "done"} and "resume" in job


# ---------------------------------------------------------------- delete with result files


def test_result_paths_collects_every_kind_of_result(ws, inbox):
    job = {
        "id": "j",
        "kind": "local",
        "path": str(inbox / "src.mp3"),
        "outputs": ["o1.md"],
        "summary_outputs": ["s1.md"],
        "planned_outputs": ["p1.md"],
        "transcript_done": {"outputs": ["t1.md"]},
        "resume": {"written": ["w1.md"], "files": {"k1": ["f1.md", "f2.srt"], "k2": None}},
        "replaces": {"files": ["r1.md"], "dir": None},
    }
    files, dirs = ws._job_result_paths(job)
    assert files == {"o1.md", "s1.md", "p1.md", "t1.md", "w1.md", "f1.md", "f2.srt", "r1.md"}
    assert dirs == set()


def test_result_paths_of_empty_job_is_empty(ws, inbox):
    assert ws._job_result_paths({"id": "e"}) == (set(), set())
    assert ws._job_result_paths(
        {"id": "e", "path": None, "outputs": None, "resume": None, "replaces": None, "transcript_done": None}
    ) == (set(), set())


def test_result_paths_never_contain_local_source_even_if_listed(ws, inbox):
    src = inbox / "lec.mp3"
    job = {"id": "j", "kind": "local", "path": str(src), "outputs": [str(src), str(inbox / "lec.md")]}
    files, _ = ws._job_result_paths(job)
    assert str(src) not in files
    assert str(inbox / "lec.md") in files


def test_result_source_match_is_case_insensitive_on_windows_names(ws, inbox):
    src = inbox / "Lec.MP3"
    job = {"id": "j", "kind": "local", "path": str(src).upper(), "outputs": [str(src).lower()]}
    files, _ = ws._job_result_paths(job)
    assert files == set(), "тот же файл в другом регистре — это исходник и его не трогаем"


def test_result_url_job_has_no_source_exclusion(ws, inbox):
    """For a link job["path"] is a URL, there is no source on disk: nothing is excluded."""
    job = {"id": "u", "kind": "url", "path": "https://example.com/watch?v=1", "outputs": [str(inbox / "a.md")]}
    files, _ = ws._job_result_paths(job)
    assert files == {str(inbox / "a.md")}


def test_result_dirs_multi_url_folder_inside_inbox(ws, inbox):
    folder = inbox / "2026-12-06" / "Курс"
    job = {"id": "u", "kind": "url", "path": "https://x/pl", "items_total": 3, "output_dir": str(folder)}
    _, dirs = ws._job_result_paths(job)
    assert dirs == {str(folder)}


def test_result_single_url_output_dir_is_not_a_folder_to_remove(ws, inbox):
    """A single link writes straight into the day folder: it must not be removed as a whole."""
    day = inbox / "2026-12-06"
    job = {"id": "u", "kind": "url", "path": "https://x/v", "items_total": 1, "output_dir": str(day)}
    assert ws._job_result_paths(job)[1] == set()
    job["items_total"] = None
    assert ws._job_result_paths(job)[1] == set()


def test_result_dirs_outside_inbox_and_inbox_root_are_ignored(ws, inbox, tmp_path):
    outside = tmp_path / "elsewhere"
    job = {
        "id": "u",
        "kind": "url",
        "path": "https://x/pl",
        "items_total": 2,
        "output_dir": str(outside),
        "replaces": {"dir": str(inbox)},
    }
    assert ws._job_result_paths(job)[1] == set()


def test_result_dirs_sibling_with_inbox_prefix_is_not_inside_inbox(ws, inbox):
    """inbox2 is not inside inbox, even though the string starts with "inbox"."""
    sibling = Path(str(inbox) + "2") / "x"
    job = {"id": "u", "kind": "url", "path": "https://x/pl", "items_total": 2, "output_dir": str(sibling)}
    assert ws._job_result_paths(job)[1] == set()


def test_result_dirs_dotdot_escape_is_resolved(ws, inbox):
    """inbox/../outside after resolving the path — outside INBOX_DIR."""
    escape = str(inbox / ".." / "outside")
    job = {"id": "u", "kind": "url", "path": "https://x/pl", "items_total": 2, "output_dir": escape}
    assert ws._job_result_paths(job)[1] == set()


def test_result_replaces_dir_inside_inbox_is_collected(ws, inbox):
    old = inbox / "old-run"
    job = {
        "id": "r",
        "kind": "url",
        "path": "https://x/pl",
        "items_total": 2,
        "output_dir": str(inbox / "new-run"),
        "replaces": {"files": [], "dir": str(old)},
    }
    assert ws._job_result_paths(job)[1] == {str(old), str(inbox / "new-run")}


def test_delete_files_removes_results_and_counts_them(ws, inbox, tmp_path):
    a, b = tmp_path / "Лекция 1 (черновик).md", tmp_path / "with space.srt"
    a.write_text("x", encoding="utf-8")
    b.write_text("y", encoding="utf-8")
    job = {"id": "d", "kind": "local", "path": str(inbox / "s.mp3"), "outputs": [str(a), str(b)]}
    assert ws.delete_job_files(job) == 2
    assert not a.exists() and not b.exists()


def test_delete_files_skips_missing_files_without_error(ws, inbox, tmp_path):
    gone = tmp_path / "никогда-не-было.md"
    job = {"id": "d", "kind": "local", "path": str(inbox / "s.mp3"), "outputs": [str(gone)]}
    assert ws.delete_job_files(job) == 0


def test_delete_files_survives_locked_file(ws, inbox, tmp_path, monkeypatch):
    """A busy file (PermissionError on unlink): the other results are still deleted, no exception."""
    locked, free = tmp_path / "locked.md", tmp_path / "free.md"
    locked.write_text("1", encoding="utf-8")
    free.write_text("2", encoding="utf-8")
    real_unlink = Path.unlink

    def fake_unlink(self, *a, **kw):
        if self.name == "locked.md":
            raise PermissionError("занят")
        return real_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", fake_unlink)
    job = {"id": "d", "kind": "local", "path": str(inbox / "s.mp3"), "outputs": [str(locked), str(free)]}
    assert ws.delete_job_files(job) == 1
    assert locked.exists() and not free.exists()


def test_delete_files_never_removes_local_source(ws, inbox, tmp_path):
    src = tmp_path / "media" / "lecture.mp4"
    src.parent.mkdir()
    src.write_bytes(b"video")
    out = tmp_path / "media" / "lecture.md"
    out.write_text("текст", encoding="utf-8")
    job = {"id": "l", "kind": "local", "path": str(src), "outputs": [str(out), str(src)]}
    assert ws.delete_job_files(job) == 1
    assert src.read_bytes() == b"video"
    assert not out.exists()


def test_delete_files_upload_job_source_inside_inbox_is_kept(ws, inbox):
    """The uploaded file lies in INBOX_DIR/<date>/ next to the results — the file itself is left alone."""
    day = inbox / "2026-12-06"
    day.mkdir()
    src = day / "запись.m4a"
    src.write_bytes(b"audio")
    out = day / "запись.md"
    out.write_text("текст", encoding="utf-8")
    job = {
        "id": "up",
        "kind": "local",
        "path": str(src),
        "outputs": [str(out), str(src)],
        "planned_outputs": [str(src)],
    }
    assert ws.delete_job_files(job) == 1
    assert src.exists() and not out.exists()


def test_delete_files_leaves_folder_outside_inbox(ws, inbox, tmp_path):
    outside = tmp_path / "user-folder"
    outside.mkdir()
    keep = outside / "mine.txt"
    keep.write_text("мой", encoding="utf-8")
    job = {"id": "u", "kind": "url", "path": "https://x/pl", "items_total": 4, "output_dir": str(outside)}
    ws.delete_job_files(job)
    assert outside.is_dir() and keep.exists()


def test_delete_files_multi_url_removes_folder_and_zip(ws, inbox):
    folder = inbox / "2026-12-06" / "Плейлист"
    folder.mkdir(parents=True)
    items = [folder / f"{i:02d} видео.md" for i in range(3)]
    for p in items:
        p.write_text("x", encoding="utf-8")
    zipped = inbox / "2026-12-06" / "Плейлист.zip"
    zipped.write_bytes(b"PK")
    job = {
        "id": "pl",
        "kind": "url",
        "path": "https://x/pl",
        "items_total": 3,
        "output_dir": str(folder),
        "outputs": [str(zipped)],
        "written_files": [str(p) for p in items],
    }
    ws.delete_job_files(job)
    assert not folder.exists()
    assert not zipped.exists()
    assert (inbox / "2026-12-06").is_dir(), "папка дня остаётся: её могут использовать другие задачи"


def test_delete_files_stopped_url_job_with_resume_files(ws, inbox):
    folder = inbox / "2026-12-06" / "Курс"
    folder.mkdir(parents=True)
    done_md = folder / "1.md"
    done_md.write_text("1", encoding="utf-8")
    half_srt = folder / "2.srt"
    half_srt.write_text("2", encoding="utf-8")
    job = {
        "id": "st",
        "kind": "url",
        "path": "https://x/pl",
        "status": "stopped",
        "items_total": 3,
        "output_dir": str(folder),
        "outputs": [],
        "resume": {"done": ["k1"], "written": [str(done_md)], "files": {"k1": [str(done_md)], "k2": [str(half_srt)]}},
    }
    ws.delete_job_files(job)
    assert not done_md.exists() and not half_srt.exists() and not folder.exists()


def test_delete_files_replaced_previous_run_is_removed(ws, inbox):
    old_dir = inbox / "2026-12-05" / "old"
    old_dir.mkdir(parents=True)
    (old_dir / "a.md").write_text("old", encoding="utf-8")
    new_dir = inbox / "2026-12-06" / "new"
    new_dir.mkdir(parents=True)
    new_md = new_dir / "a.md"
    new_md.write_text("new", encoding="utf-8")
    job = {
        "id": "rr",
        "kind": "url",
        "path": "https://x/pl",
        "items_total": 2,
        "output_dir": str(new_dir),
        "outputs": [str(new_md)],
        "replaces": {"files": [str(old_dir / "a.md")], "dir": str(old_dir)},
    }
    ws.delete_job_files(job)
    assert not old_dir.exists() and not new_dir.exists()


def test_delete_files_flag_accepts_only_true_values(ws, inbox, gate, wait_for, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    job, _ = enqueue(ws, inbox / "f.mp3", out_dir)
    wait_status(ws, wait_for, job["id"], "done")
    res = http_delete(ws, job["id"], query="files=0")
    assert res["status"] == 200 and res["json"]["deleted"] == 0
    assert (out_dir / "f.md").exists()


def test_delete_files_multi_url_keeps_foreign_files_and_day_folder(ws, inbox):
    """rmtree is not used: someone else's file in the results folder and the day folder stay."""
    day = inbox / "2026-12-06"
    day.mkdir(parents=True)
    mine = day / "a.md"
    mine.write_text("x", encoding="utf-8")
    other = day / "upload.mp4"
    other.write_bytes(b"v")
    job = {
        "id": "pl2",
        "kind": "url",
        "path": "https://x/pl",
        "items_total": 2,
        "output_dir": str(day),
        "written_files": [str(mine)],
    }
    ws.delete_job_files(job)
    assert not mine.exists() and other.exists() and day.is_dir()


# ---------------------------------------------------------------- summary from a ready .md


def test_restart_queued_md_summarized_without_whisper(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "restart.md")
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    assert store.restore_jobs() == 1
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "done", restored.get("error")
    assert (local_env.tmp / "summary_restart.md").is_file()
    assert local_env.calls == [] and local_env.mgr.unloads == 0  # Whisper was not called


def test_restart_running_md_resumes_and_counts(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "resume.md", status="running", started="2026-12-09T10:00:00")
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    assert store.restore_jobs() == 1
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "done", restored.get("error")
    assert restored["resumed"] == 1 and restored["interrupts"] == 1


def test_restart_running_md_with_stop_requested_is_stopped(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    job = _md_job(local_env, "stopped_restart.md", status="running", stop_requested=True)
    parked.queue.clear()  # queueing the job in the test is not what we check
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0
    assert ws.JOBS[job["id"]]["status"] == "stopped"
    assert parked.empty()  # restore does not queue a stopped job


def test_restart_md_over_max_resumes_is_error(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    job = _md_job(local_env, "loop.md", status="running", interrupts=config.MAX_RESUMES, resumed=5)
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0
    assert ws.JOBS[job["id"]]["status"] == "error"
    assert "прерывалась" in ws.JOBS[job["id"]]["error"]


def test_restart_md_source_deleted_is_error_not_stuck(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "vanished.md")
    Path(job["path"]).unlink()
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    store.restore_jobs()
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "error" and "не найден" in restored["error"]


def test_restart_done_md_summary_still_downloadable(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    summary = local_env.tmp / "summary_kept.md"
    summary.write_text("# саммари\n", encoding="utf-8")
    job = _md_job(
        local_env, "kept.md", status="done", progress=100, outputs=[str(summary)], summary_outputs=[str(summary)]
    )
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0  # a finished one is not queued
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"] == summary.read_bytes()


def test_restart_orders_audio_and_plain_md_before_deferred_batch(ws, local_env, parked, monkeypatch):
    """Restore: a deferred batch summary goes after all transcriptions and plain jobs."""
    _idle_worker(ws)
    audio = {
        "id": "aud00001",
        "kind": None,
        "path": str(local_env.tmp / "x.mp3"),
        "status": "queued",
        "created": "2026-12-09T09:00:00",
        "started": None,
        "summary": True,
        "formats": ["md"],
        "output_dir": str(local_env.tmp),
        "summary_lang": "en",
        "summary_outputs": [],
        "outputs": [],
    }
    batch = _md_job(local_env, "batch_a.md", deferred=True, status="queued", created="2026-12-09T08:00:00")
    plain_md = _md_job(local_env, "plain.md", status="queued", created="2026-12-09T10:00:00")
    _reset_with_state(ws, [batch, plain_md, audio])
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    store.restore_jobs()
    order = []
    while not q.empty():
        order.append(q.get())
    assert order == [audio["id"], plain_md["id"], batch["id"]]


# ---------------------------------------------------------------- renamed helpers on plain data


def test_remove_job_marks_removed_and_is_safe_to_repeat():
    job_id = "public-names-test-job"
    job = {"status": "queued"}
    with store.JOBS_LOCK:
        store.JOBS[job_id] = job
    with store.JOBS_LOCK:
        store.remove_job(job_id, job)
        store.remove_job(job_id, job)  # second call must not raise
    assert job["status"] == "removed"
    assert job_id not in store.JOBS


# ---------------------------------------------------------------- restore of each saved job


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


@pytest.mark.parametrize("status", ["done", "error", "stopped"])
def test_finished_jobs_are_kept_unchanged(status):
    j = job("f1", status=status, resume={"done": []}, interrupts=2)
    before = dict(j)
    assert kind(j) == "keep"
    assert j == before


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


@pytest.mark.parametrize(
    "resumed, expected_kind, expected_status",
    [(0, "resume", "queued"), (2, "resume", "queued"), (3, "keep", "error"), (4, "keep", "error")],
)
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


def test_restore_mixed_list_counts_and_order(restore_env):
    path, purged = restore_env
    write_saved(
        path,
        [
            job("a_queued", status="queued", created="2026-12-01T09:00:00"),
            job("b_running", status="running", started="2026-12-01T09:30:00", created="2026-12-01T09:10:00"),
            job("c_deferred", status="queued", summary_deferred=True, created="2026-12-01T08:00:00"),
            job("d_done", status="done"),
            job("e_bad_status", status="weird"),
            "not a dict",
            job("f_stop", status="running", stop_requested=True),
            job("g_over", status="running", resumed=config.MAX_RESUMES),
            job("p_purge", status="error", pending_delete=PENDING_FILES),
        ],
    )
    assert store.restore_jobs() == 3  # a_queued, b_running, c_deferred (f_stop and g_over are not resumed)
    queued = [store.JOB_QUEUE.get_nowait() for _ in range(store.JOB_QUEUE.qsize())]
    # running first, then by queueing time; the deferred batch summary goes last
    assert queued == ["b_running", "a_queued", "c_deferred"]
    assert store.JOBS["f_stop"]["status"] == "stopped"
    assert store.JOBS["g_over"]["status"] == "error"
    assert "e_bad_status" not in store.JOBS and "p_purge" not in store.JOBS
    assert purged == ["p_purge"]


def test_restore_saves_back_the_normalised_state(restore_env):
    path, _ = restore_env
    write_saved(path, [job("n1", status="running", stop_requested=True)])
    store.restore_jobs()
    saved = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    assert [(j["id"], j["status"]) for j in saved] == [("n1", "stopped")]


# ---------------------------------------------------------------- state file adapter


def test_store_has_no_file_writing_code_left():
    # the retry helper and the json import moved to state_file; store must not keep its own copies
    assert not hasattr(store, "_replace_with_retry")
    assert not hasattr(store, "json")
    tree = ast.parse(Path(store.__file__).read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "dumps" not in names
    assert "replace" not in names
    assert "fsync" not in names


def test_save_jobs_goes_through_state_file(monkeypatch, store_state):
    calls = []
    monkeypatch.setattr(state_file, "write_jobs", lambda path, jobs, saved: calls.append((path, jobs, saved)))
    with store.JOBS_LOCK:
        store.JOBS["q1"] = make_job("q1", status="done")
        store.JOBS["r1"] = make_job("r1", status="removed")  # not persisted
    store.save_jobs()
    assert len(calls) == 1
    path, jobs, saved = calls[0]
    assert path == str(store_state)
    assert [j["id"] for j in jobs] == ["q1"]
    assert isinstance(saved, str) and saved


def test_save_then_restore_round_trip(store_state):
    with store.JOBS_LOCK:
        store.JOBS["d1"] = make_job("d1", status="done", outputs=["C:\\out\\ж.md"])
    store.save_jobs()
    with store.JOBS_LOCK:
        store.JOBS.clear()
    assert store.restore_jobs() == 0  # done job comes back, nothing to resume
    with store.JOBS_LOCK:
        assert store.JOBS["d1"]["outputs"] == ["C:\\out\\ж.md"]


def test_save_jobs_logs_and_does_not_raise_when_folder_missing(store_state, caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "missing_dir" / "jobs_state.json"))
    with store.JOBS_LOCK:
        store.JOBS["q1"] = make_job("q1")
    with caplog.at_level(logging.ERROR, logger="whisper"):
        store.save_jobs()  # must not raise outward
    assert "Cannot save job state" in caplog.text


def test_restore_missing_file_returns_zero_without_bad(store_state):
    assert not store_state.exists()
    assert store.restore_jobs() == 0
    assert not Path(str(store_state) + ".bad").exists()


def test_restore_empty_jobs_list_returns_zero_and_keeps_file(store_state):
    store_state.write_text('{"version": 1, "jobs": []}', encoding="utf-8")
    assert store.restore_jobs() == 0
    assert store_state.exists()
    assert not Path(str(store_state) + ".bad").exists()


@pytest.mark.parametrize(
    "content",
    [
        "{broken json",
        '{"version": 1, "jobs": "not a list"}',
        "[1, 2]",
    ],
)
def test_restore_broken_file_is_quarantined(store_state, caplog, content):
    store_state.write_text(content, encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert not store_state.exists()
    bad = Path(str(store_state) + ".bad")
    assert bad.read_text(encoding="utf-8") == content
    assert "renaming it to .bad" in caplog.text


def test_restore_keeps_file_on_persistent_permission_error(monkeypatch, fake_time, store_state, caplog):
    store_state.write_text(saved_text(make_job("keep1", status="queued")), encoding="utf-8")
    before = store_state.read_bytes()
    flaky = FlakyRead(10**6, locked_error, "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert flaky.calls == 10
    assert store_state.read_bytes() == before  # untouched
    assert not Path(str(store_state) + ".bad").exists()
    assert store.JOB_QUEUE.qsize() == 0
    with store.JOBS_LOCK:
        assert store.JOBS == {}
    assert "keeping the file" in caplog.text


def test_restore_transient_lock_then_success_resumes_jobs(monkeypatch, fake_time, store_state):
    store_state.write_text(
        saved_text(make_job("w1", status="queued"), make_job("w2", status="running")), encoding="utf-8"
    )
    real = state_file._read_text  # real read after the faked lock is released
    calls = {"n": 0}

    def locked_then_real(path):
        calls["n"] += 1
        if calls["n"] <= 4:
            raise locked_error()
        return real(path)

    monkeypatch.setattr(state_file, "_read_text", locked_then_real)
    assert store.restore_jobs() == 2
    assert calls["n"] == 5
    assert fake_time.sleeps == [0.2] * 4
    with store.JOBS_LOCK:
        assert set(store.JOBS) == {"w1", "w2"}


def test_restore_oserror_does_not_quarantine(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("n1")), encoding="utf-8")
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, lambda: OSError(5, "EIO"), ""))
    assert store.restore_jobs() == 0
    assert store_state.exists()
    assert not Path(str(store_state) + ".bad").exists()


def test_restore_invalid_utf8_is_quarantined(store_state, caplog):
    store_state.write_bytes(b'{"version": 1, "jobs": [{"id": "\xff"}]}')
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert not store_state.exists()
    assert Path(str(store_state) + ".bad").read_bytes() == b'{"version": 1, "jobs": [{"id": "\xff"}]}'
    assert "renaming it to .bad" in caplog.text


def test_restore_top_level_list_is_quarantined(store_state):
    store_state.write_text('[{"id": "x", "status": "queued"}]', encoding="utf-8")
    assert store.restore_jobs() == 0
    assert not store_state.exists()
    assert Path(str(store_state) + ".bad").exists()


def test_locked_state_is_set_aside_before_next_save(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    real = state_file._read_text
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0
    assert store_state.exists()  # not quarantined, not touched
    # the lock is released (the real reader is back); a new job is submitted before the old one was read
    monkeypatch.setattr(state_file, "_read_text", real)
    store.add_job(make_job("new1", status="queued"))
    store.save_jobs()
    kept = list(store_state.parent.glob("jobs_state.json.locked-*"))
    assert len(kept) == 1
    assert [j["id"] for j in state_file.read_jobs(str(kept[0]))] == ["old1"]
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["new1"]
    assert store._state_unread is False


def test_still_locked_state_is_not_overwritten(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    real_read, real_replace = state_file._read_text, state_file._replace
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0
    calls = []

    def held(src, dst):
        calls.append((src, dst))
        raise permission_error()

    monkeypatch.setattr(state_file, "_replace", held)
    store.add_job(make_job("new1", status="queued"))
    store.save_jobs()
    assert calls and all(src == str(store_state) and ".locked-" in dst for src, dst in calls)
    monkeypatch.setattr(state_file, "_read_text", real_read)
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["old1"]  # the save was skipped
    assert store._state_unread is True
    # the lock goes away: the next save sets the file aside and writes
    monkeypatch.setattr(state_file, "_replace", real_replace)
    store.save_jobs()
    assert len(list(store_state.parent.glob("jobs_state.json.locked-*"))) == 1
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["new1"]


def test_still_locked_state_is_logged_once(monkeypatch, fake_time, store_state, caplog):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0

    def held(src, dst):
        raise permission_error()

    monkeypatch.setattr(state_file, "_replace", held)
    caplog.clear()
    with caplog.at_level("ERROR", logger="whisper"):
        for _ in range(3):
            store.save_jobs()
    assert sum("still unreadable" in r.getMessage() for r in caplog.records) == 1


# ---------------------------------------------------------------- stop and run again


@pytest.mark.usefixtures("_real_runners")
def test_public_hides_stop_requested_flag(state_stop_rerun, _ws_module):
    ws = _ws_module
    ws.JOBS["r3"] = job_dict_stop_rerun("r3", status="running")
    stop(ws, "r3")
    got = asgi_call(ws, "GET", "/v1/jobs/r3")
    assert got["status"] == 200 and "stop_requested" not in got["json"]
    lst = asgi_call(ws, "GET", "/v1/jobs")
    assert lst["status"] == 200 and lst["json"]
    assert all("stop_requested" not in j for j in lst["json"])


@pytest.mark.usefixtures("_real_runners")
def test_stop_flag_helper_reads_live_value(_ws_module):
    job = job_dict_stop_rerun("h1")
    check = _ws_module.stop_check(job)
    assert check() is False
    job["stop_requested"] = True
    assert check() is True


@pytest.mark.usefixtures("_real_runners")
def test_restore_stopped_job_stays_stopped_and_not_queued(state_stop_rerun, _ws_module):
    ws = _ws_module
    resume = {"done": ["a|1"], "files": {}, "stems": {}, "written": [], "used": [], "dur": 0.0, "shares": {}}
    write_state(
        state_stop_rerun.path,
        [url_job_dict_stop_rerun("rs1", status="stopped", resume=resume, items_done=1, finished="2026-12-01T11:00:00")],
    )
    assert ws.restore_jobs() == 0
    assert state_stop_rerun.queue.empty()
    job = ws.JOBS["rs1"]
    assert job["status"] == "stopped" and job["resume"] == resume


@pytest.mark.usefixtures("_real_runners")
def test_restore_running_with_stop_requested_becomes_stopped(state_stop_rerun, _ws_module):
    ws = _ws_module
    write_state(
        state_stop_rerun.path,
        [
            job_dict_stop_rerun(
                "rr1",
                status="running",
                stop_requested=True,
                resumed=0,
                planned_outputs=["C:\\x\\a.md"],
                stage="останавливаю…",
            )
        ],
    )
    assert ws.restore_jobs() == 0  # not resumed
    job = ws.JOBS["rr1"]
    assert job["status"] == "stopped" and job["stage"] == ""
    assert job["resumed"] == 0  # this is not an "interruption", the counter does not grow
    assert "stop_requested" not in job and "planned_outputs" not in job
    assert state_stop_rerun.queue.empty()
    assert "stop_requested" not in read_state(state_stop_rerun.path)["jobs"][0]


@pytest.mark.usefixtures("_real_runners")
def test_restore_running_without_stop_still_resumes(state_stop_rerun, _ws_module):
    """Control: a plain interrupted job is still resumed."""
    ws = _ws_module
    write_state(state_stop_rerun.path, [job_dict_stop_rerun("rr2", status="running", resumed=0)])
    assert ws.restore_jobs() == 1
    assert ws.JOBS["rr2"]["status"] == "queued" and ws.JOBS["rr2"]["resumed"] == 1
    assert drain(state_stop_rerun.queue) == ["rr2"]


@pytest.mark.usefixtures("_real_runners")
def test_restore_then_rerun_stopped_job_queues_it(state_stop_rerun, _ws_module):
    ws = _ws_module
    write_state(state_stop_rerun.path, [job_dict_stop_rerun("rr3", status="stopped", progress=30)])
    ws.restore_jobs()
    r = rerun(ws, "rr3")
    assert r["status"] == 200 and ws.JOBS["rr3"]["status"] == "queued"
    assert drain(state_stop_rerun.queue) == ["rr3"]


# ---------------------------------------------------------------- summaries through the text model


def test_summary_fields_survive_restart(ws, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    job = make_done_summary_job(ws, tmp_path)
    store.save_jobs()
    saved = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    rec = next(j for j in saved["jobs"] if j["id"] == job["id"])
    assert rec["summary"] is True and rec["summary_lang"] == "ru" and rec["summary_outputs"] == job["summary_outputs"]
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert ws.restore_jobs() == 0  # a finished job is not queued
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"].decode("utf-8") == "САММАРИ"


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue


@pytest.mark.usefixtures("_isolate")
def test_restart_keeps_waiting_job_retry_time_and_stage(ws, tmp_path):
    at = time.time() + 1200
    stage = "YouTube блокирует запросы, cookies не подключены — повтор в 12:00"
    _write_state_youtube_block(
        Path(config.STATE_FILE), [youtube_job("rs1", retry_at=at, block_retries=1, need_cookies=True, stage=stage)]
    )
    assert ws.restore_jobs() == 1
    j = ws.JOBS["rs1"]
    assert j["status"] == "queued" and j["retry_at"] == at
    assert j["stage"] == stage and j["block_retries"] == 1
    assert j.get("resumed", 0) == 0  # waiting for YouTube is not an interruption
    assert store.JOB_QUEUE.get_nowait() == "rs1"


@pytest.mark.usefixtures("_isolate")
def test_restart_worker_does_not_run_waiting_job_before_due(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    _write_state_youtube_block(
        Path(config.STATE_FILE), [youtube_job("rs2", retry_at=time.time() + 1200, block_retries=1)]
    )
    ws.restore_jobs()
    run_worker(ws, "rs2")
    assert calls == [] and ws.JOBS["rs2"]["status"] == "queued"


@pytest.mark.usefixtures("_isolate")
def test_restart_interrupted_running_job_is_not_counted_as_block(ws):
    _write_state_youtube_block(
        Path(config.STATE_FILE), [youtube_job("rs3", status="running", block_retries=1, started="x")]
    )
    ws.restore_jobs()
    j = ws.JOBS["rs3"]
    assert j["status"] == "queued" and j["block_retries"] == 1 and j["resumed"] == 1


@pytest.mark.usefixtures("_isolate")
def test_restart_after_block_persists_retry_fields(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job_youtube_block(ws, youtube_job("ps1"))
    run_worker(ws, "ps1")
    data = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
    saved = {j["id"]: j for j in data["jobs"]}["ps1"]
    assert saved["status"] == "queued" and saved["retry_at"] > time.time()
    assert saved["block_retries"] == 1 and saved["need_cookies"] is True
