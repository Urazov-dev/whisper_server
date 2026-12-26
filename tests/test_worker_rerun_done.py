"""app/jobs/worker.py and the job services: rerunning finished jobs and what happens to their old files."""

import json
import queue
from pathlib import Path

import pytest

from app import config
from app.jobs import store, worker as worker_mod
from app.transcription import audio as audio_mod, models as models_mod, transcribe as transcribe_mod
from helpers import (
    ORIG_RUN_LOCAL,
    FakeManager_summary,
    asgi_call,
    fake_transcribe_summary,
    llm_srv,
    local_env,
    put_job,
    real_runners,
    scripted_transcribe,
    stop,
    url_env,
    url_items,
)
from worker_helpers import job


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
