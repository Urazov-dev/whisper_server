"""DELETE /v1/jobs/{id}?files=true: deleting result files, protecting the source and folders outside INBOX_DIR,
deleting a running job after it stops (pending_delete), state after a restart.

The endpoint is called two ways: as the delete_job function (with authorization=...) and through an ASGI call
of the app with a query string (httpx is not installed, TestClient is unavailable)."""
import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from app import config
from app.jobs import runners
from app.jobs import store


# ---------------------------------------------------------------- helpers

def http_delete(ws, job_id, query="", auth=None):
    """One DELETE to the app without a server: status and JSON response."""
    headers = [(b"host", b"testserver")]
    if auth:
        headers.append((b"authorization", auth.encode("latin-1")))
    path = f"/v1/jobs/{job_id}"
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "DELETE",
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": query.encode(), "headers": headers, "client": ("127.0.0.1", 5555),
             "server": ("testserver", 80)}
    msgs = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        return msgs.pop(0) if msgs else {"type": "http.disconnect"}

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    resp["json"] = json.loads(resp["body"].decode("utf-8"))
    return resp


@pytest.fixture
def inbox(ws, tmp_path, monkeypatch):
    """INBOX_DIR — a separate folder inside tmp_path (the module reads INBOX_DIR on every call)."""
    box = tmp_path / "inbox"
    box.mkdir()
    monkeypatch.setattr(config, "INBOX_DIR", str(box))
    return box


@pytest.fixture
def gate(ws, monkeypatch):
    """Fake transcription: block* holds the worker until release, boom* fails, the rest write
    <stem>.md into output_dir and become done. Nothing but these files is created."""
    g = SimpleNamespace(release=threading.Event(), calls=[])

    def fake_run(job):
        g.calls.append(job["id"])
        name = Path(job["path"]).name
        if name.startswith("block"):
            g.release.wait(5)
        if name.startswith("boom"):
            raise RuntimeError("boom")
        out = Path(job["output_dir"]) / (Path(job["path"]).stem + ".md")
        out.write_text("результат", encoding="utf-8")
        job.update(status="done", progress=100, outputs=[str(out)])

    monkeypatch.setattr(runners, "run_local_job", fake_run)
    yield g
    g.release.set()


def enqueue(ws, path, out_dir):
    job, ev = ws.enqueue_job(Path(path), Path(out_dir), "large-v3", ["md"], "ru", "transcribe",
                             None, None, None, None, source="test")
    return job, ev


def wait_status(ws, wait_for, job_id, status):
    wait_for(lambda: job_id in ws.JOBS and ws.JOBS[job_id]["status"] == status, msg=f"job {status}")


# ---------------------------------------------------------------- _job_result_paths (pure function)

def test_result_paths_collects_every_kind_of_result(ws, inbox):
    job = {"id": "j", "kind": "local", "path": str(inbox / "src.mp3"),
           "outputs": ["o1.md"], "summary_outputs": ["s1.md"], "planned_outputs": ["p1.md"],
           "transcript_done": {"outputs": ["t1.md"]},
           "resume": {"written": ["w1.md"], "files": {"k1": ["f1.md", "f2.srt"], "k2": None}},
           "replaces": {"files": ["r1.md"], "dir": None}}
    files, dirs = ws._job_result_paths(job)
    assert files == {"o1.md", "s1.md", "p1.md", "t1.md", "w1.md", "f1.md", "f2.srt", "r1.md"}
    assert dirs == set()


def test_result_paths_of_empty_job_is_empty(ws, inbox):
    assert ws._job_result_paths({"id": "e"}) == (set(), set())
    assert ws._job_result_paths({"id": "e", "path": None, "outputs": None, "resume": None,
                                 "replaces": None, "transcript_done": None}) == (set(), set())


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
    job = {"id": "u", "kind": "url", "path": "https://example.com/watch?v=1",
           "outputs": [str(inbox / "a.md")]}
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
    job = {"id": "u", "kind": "url", "path": "https://x/pl", "items_total": 2, "output_dir": str(outside),
           "replaces": {"dir": str(inbox)}}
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
    job = {"id": "r", "kind": "url", "path": "https://x/pl", "items_total": 2,
           "output_dir": str(inbox / "new-run"), "replaces": {"files": [], "dir": str(old)}}
    assert ws._job_result_paths(job)[1] == {str(old), str(inbox / "new-run")}


# ---------------------------------------------------------------- delete_job_files (disk)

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
    job = {"id": "up", "kind": "local", "path": str(src), "outputs": [str(out), str(src)],
           "planned_outputs": [str(src)]}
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
    job = {"id": "pl", "kind": "url", "path": "https://x/pl", "items_total": 3, "output_dir": str(folder),
           "outputs": [str(zipped)], "written_files": [str(p) for p in items]}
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
    job = {"id": "st", "kind": "url", "path": "https://x/pl", "status": "stopped", "items_total": 3,
           "output_dir": str(folder), "outputs": [],
           "resume": {"done": ["k1"], "written": [str(done_md)], "files": {"k1": [str(done_md)],
                                                                          "k2": [str(half_srt)]}}}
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
    job = {"id": "rr", "kind": "url", "path": "https://x/pl", "items_total": 2, "output_dir": str(new_dir),
           "outputs": [str(new_md)], "replaces": {"files": [str(old_dir / "a.md")], "dir": str(old_dir)}}
    ws.delete_job_files(job)
    assert not old_dir.exists() and not new_dir.exists()


# ---------------------------------------------------------------- DELETE: done / errors / queue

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


def test_delete_files_flag_accepts_only_true_values(ws, inbox, gate, wait_for, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    job, _ = enqueue(ws, inbox / "f.mp3", out_dir)
    wait_status(ws, wait_for, job["id"], "done")
    res = http_delete(ws, job["id"], query="files=0")
    assert res["status"] == 200 and res["json"]["deleted"] == 0
    assert (out_dir / "f.md").exists()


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


def test_delete_unknown_job_with_files_is_404(ws, inbox):
    res = http_delete(ws, "nosuchid", query="files=true")
    assert res["status"] == 404


def test_delete_with_files_requires_api_key_before_touching_disk(ws, inbox, gate, wait_for, tmp_path,
                                                                  monkeypatch):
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


def test_delete_with_files_is_idempotent_second_call_404(ws, inbox, gate, wait_for, tmp_path):
    job, _ = enqueue(ws, inbox / "twice.mp3", tmp_path)
    wait_status(ws, wait_for, job["id"], "done")
    assert http_delete(ws, job["id"], query="files=true")["status"] == 200
    assert http_delete(ws, job["id"], query="files=true")["status"] == 404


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


# ---------------------------------------------------------------- DELETE: a running job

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
    assert ev.is_set()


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
    assert ev.is_set(), "ожидающие (wait=true) должны выйти, когда задача снята"
    assert job["id"] not in ws.JOB_EVENTS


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
    """"Stop" and then ✕ — the same stop; the deletion is not lost."""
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


# ---------------------------------------------------------------- restart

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


def test_delete_files_multi_url_keeps_foreign_files_and_day_folder(ws, inbox):
    """rmtree is not used: someone else's file in the results folder and the day folder stay."""
    day = inbox / "2026-12-06"
    day.mkdir(parents=True)
    mine = day / "a.md"
    mine.write_text("x", encoding="utf-8")
    other = day / "upload.mp4"
    other.write_bytes(b"v")
    job = {"id": "pl2", "kind": "url", "path": "https://x/pl", "items_total": 2, "output_dir": str(day),
           "written_files": [str(mine)]}
    ws.delete_job_files(job)
    assert not mine.exists() and other.exists() and day.is_dir()
