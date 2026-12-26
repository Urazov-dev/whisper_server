"""app/jobs/runners.py: local jobs — transcription to files, resume after a crash, deferred summaries."""

import os
import queue
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
import app.summary.summarize as summ
from app import config
from app.errors.job_errors import JobStopped
from app.jobs import runners, store, worker as worker_mod
from app.jobs.store import JOBS, JOBS_LOCK
from app.transcription import audio as audio_mod, models as models_mod, transcribe as transcribe_mod
from helpers import (
    AUDIO,
    DE_SEGS,
    ORIG_RUN_LOCAL,
    UK_SEGS,
    FakeManager_summary,
    Rec,
    _idle_worker,
    _ws_module,
    deferred_job,
    enqueue_local,
    fake_transcribe_summary,
    fine_progress,
    job_dict,
    llm_srv,
    local_env,
    make_job_summary,
    real_runners,
    record_calls,
    replace_summary,
    scripted_transcribe,
    state,
    stop_when_chatting,
)


def _local_env(state, monkeypatch, tmp_path, ws):
    seen = {"load": 0, "tr": 0}
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: seen.__setitem__("load", seen["load"] + 1) or AUDIO)

    def fake_tr(audio, *a, **kw):
        seen["tr"] += 1
        return [SimpleNamespace(start=0.0, end=2.0, text="Текст")], SimpleNamespace(duration=2.0, language="ru")

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_tr)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return seen, out


def _touch(p, ago_s=0.0):
    p.write_text("готово", encoding="utf-8")
    t = time.time() - ago_s
    os.utime(p, (t, t))


# conftest replaces runners.run_local_job with a no-op for every test; keep the real function from import time.
run_local_job = runners.run_local_job


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Own state file and queue; Whisper, the summary step and the phase switch are fakes that record calls."""
    calls = {"summary": [], "phase": [], "transcribe": []}
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls["phase"].append(job["id"]))

    def fake_summary(job, md_text, out_dir, stem, where, detected=None):
        calls["summary"].append({"md": md_text, "stem": stem, "detected": detected})
        return [str(out_dir / f"{stem}.summary.md")]

    monkeypatch.setattr(runners.summary_step, "job_summary", fake_summary)
    monkeypatch.setattr(runners.audio_mod, "load_audio", lambda path: "AUDIO")
    segs = [
        SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
        SimpleNamespace(start=2.5, end=4.0, text="and more"),
    ]
    fake_info = SimpleNamespace(language="ru", duration=4.04)

    def fake_transcribe(audio, *a, **k):
        calls["transcribe"].append(audio)
        return segs, fake_info

    monkeypatch.setattr(runners.transcribe_mod, "transcribe_audio", fake_transcribe)
    with JOBS_LOCK:
        JOBS.clear()
    yield calls
    with JOBS_LOCK:
        JOBS.clear()


def local_job(tmp_path, jid="x1", **kw):
    out = tmp_path / "out"
    base = {
        "id": jid,
        "kind": "local",
        "status": "running",
        "path": str(tmp_path / "урок 1 (часть).mp3"),
        "output_dir": str(out),
        "formats": ["md", "txt"],
        "summary": False,
        "overwrite": True,
        "model": "large-v3",
        "language": "ru",
        "task": "transcribe",
        "prompt": None,
        "vad_filter": True,
        "hotwords": None,
        "batched": False,
        "prompt_source": None,
        "hotwords_source": None,
        "created": "2026-12-01T10:00:00",
    }
    base.update(kw)
    return base


def set_mtime(path, when):
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def _run(outputs=("a.md",), stem="a"):
    segs = [SimpleNamespace(start=0.0, end=3.0, text="hello world")]
    return {
        "segs": segs,
        "info": SimpleNamespace(language="en", duration=3.0),
        "outputs": list(outputs),
        "stem": stem,
        "res": {"language": "en", "languages": {"en": 1.0}, "duration": 3.0},
    }


def local_job_summary_progress(ws, tmp, **kw):
    """A local file job that run_local_job runs (no queue: Rec, to see progress)."""
    audio = tmp / "lec.mp3"
    if not audio.exists():
        audio.write_bytes(b"x")
    base = dict(
        id="lp" + tmp.name[-4:],
        kind="local",
        status="queued",
        path=str(audio),
        output_dir=str(tmp / "out"),
        formats=["md"],
        model="large-v3",
        language="ru",
        task="transcribe",
        prompt=None,
        prompt_source=None,
        hotwords=None,
        hotwords_source=None,
        vad_filter=True,
        overwrite=False,
        batched=False,
        summary=True,
        summary_lang="en",
        summary_outputs=[],
        outputs=[],
        errors=[],
        stage="",
        started=None,
        finished=None,
        error=None,
        interrupts=0,
        reruns=0,
        resumed=0,
        progress=0,
        source="local",
        items_done=0,
    )
    base.update(kw)
    return Rec(base)


# ---------------------------------------------------------------- batch summaries (variant A)


def test_stop_at_moment_of_deferral_wins_and_job_is_not_requeued(ws, local_env, monkeypatch, wait_for):
    """The stop arrived exactly between "summaries wait for the others" and requeueing: the job must stay stopped."""
    _idle_worker(ws)
    orig = store.summary_jobs_queued
    state = {}

    def stop_then_check(exclude=None):
        if exclude is not None and exclude == state.get("a"):
            ws.JOBS[exclude]["stop_requested"] = True  # the user pressed "Stop" at this moment
        return orig(exclude=exclude)

    monkeypatch.setattr(store, "summary_jobs_queued", stop_then_check)
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate  # alpha waits until its id is known and beta is queued
    ja, ea = enqueue_local(ws, local_env, "alpha.mp3")
    state["a"] = ja["id"]
    jb, eb = enqueue_local(ws, local_env, "beta.mp3")
    gate.set()
    assert ea.wait(10)
    assert ja["status"] == "stopped", ja.get("status")
    assert "summary_deferred" not in ja
    assert eb.wait(10) and jb["status"] == "done", jb.get("error")
    assert local_env.calls.count(f"job {ja['id']} alpha.mp3") == 1  # transcribed once


def test_local_two_srt_only_summary_jobs_do_not_retranscribe(ws, local_env, monkeypatch):
    _idle_worker(ws)
    local_env.unloads.clear()
    count = {"n": 0}
    base = fake_transcribe_summary(local_env.gates, local_env.calls)

    def capped(*a, **kw):
        count["n"] += 1
        if count["n"] > 6:  # a guard against an endless loop
            raise RuntimeError("цикл: распознавание повторяется")
        return base(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", capped)
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate
    ja, ea = enqueue_local(ws, local_env, "alpha.mp3", formats=("srt",))
    jb, eb = enqueue_local(ws, local_env, "beta.mp3", formats=("srt",))
    gate.set()
    assert ea.wait(10) and eb.wait(10)
    assert ja["status"] == "done", ja.get("error")
    assert jb["status"] == "done", jb.get("error")
    assert count["n"] == 2


def test_redone_transcript_clears_summary_deferred_flag(ws, local_env):
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="stale1")
    md.unlink()  # the transcript disappeared from disk
    runners.run_local_job(job)
    assert job["status"] == "done", job.get("error")
    assert "summary_deferred" not in job


def test_enter_summary_phase_whisper_still_busy_no_full_gpu(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(
        models_mod, "manager", SimpleNamespace(unload=lambda *a, **k: [], status=lambda: {"large-v3": {"loaded": True}})
    )
    monkeypatch.setattr(llm_mod.llm, "ensure", lambda full_gpu=False: calls.append(full_gpu))
    runners.enter_summary_phase({"id": "x"})
    assert calls == [False]


# ---------------------------------------------------------------- batched mode and resume after a restart


def test_run_local_job_passes_batched_from_job(_ws_module, monkeypatch, tmp_path):
    seen = []

    def fake(audio, *a, **kw):
        seen.append(kw["batched"])
        return [SimpleNamespace(start=0.0, end=1.0, text="ok")], SimpleNamespace(duration=1.0, language="ru")

    monkeypatch.setattr(audio_mod, "load_audio", lambda p: AUDIO)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake)
    base = dict(path=str(tmp_path / "a.mp3"), output_dir=str(tmp_path / "out"), formats=["txt"])
    ORIG_RUN_LOCAL(job_dict("l1", batched=True, **base))
    legacy = job_dict("l2", **base)
    legacy.pop("batched")  # a job saved before the flag existed
    ORIG_RUN_LOCAL(legacy)
    assert seen == [True, False]


def test_resumed_job_with_fresh_outputs_marked_done_without_transcribing(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    started = time.time() - 120
    started_iso = datetime.fromtimestamp(started).isoformat(timespec="seconds")
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict(
        "res1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1, started=started_iso, status="queued"
    )
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done" and job["progress"] == 100
    assert sorted(Path(p).name for p in job["outputs"]) == ["lecture.md", "lecture.srt"]
    assert seen == {"load": 0, "tr": 0}


def test_resumed_job_with_stale_outputs_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=3600)  # from the previous run, older than the start of this job
    _touch(out / "lecture.srt", ago_s=3600)
    job = job_dict(
        "res2",
        path=str(tmp_path / "lecture.mp3"),
        output_dir=str(out),
        resumed=1,
        started=(datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds"),
    )
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1 and job["status"] == "done"


def test_resumed_job_with_one_format_missing_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")  # the srt did not get written
    job = job_dict(
        "res3",
        path=str(tmp_path / "lecture.mp3"),
        output_dir=str(out),
        resumed=1,
        started=(datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds"),
    )
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1


def test_not_resumed_job_ignores_existing_outputs(state, _ws_module, monkeypatch, tmp_path):
    """A plain (non-resumed) job: existing files are not taken as the result, and the name gets a date."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict("fresh1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=0, started=None)
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert any("lecture_" in Path(p).name for p in job["outputs"])  # not overwritten, but with a suffix


def test_resumed_job_without_started_is_transcribed(state, _ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md")
    _touch(out / "lecture.srt")
    job = job_dict("res4", path=str(tmp_path / "lecture.mp3"), output_dir=str(out), resumed=1, started=None)
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1


def test_resumed_job_with_suffixed_outputs_is_not_transcribed_again(state, _ws_module, monkeypatch, tmp_path):
    """A failure after writing files with a date suffix (the old lecture.md already existed). Before writing, the job
    remembers planned_outputs, so on resume it finds exactly them and does not transcribe again."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=86400)
    _touch(out / "lecture.srt", ago_s=86400)
    started = datetime.now() - timedelta(minutes=5)
    planned = [out / "lecture_20261130-100000.md", out / "lecture_20261130-100000.srt"]
    for x in planned:
        _touch(x)
    job = job_dict(
        "bug1",
        path=str(tmp_path / "lecture.mp3"),
        output_dir=str(out),
        resumed=1,
        started=started.isoformat(timespec="seconds"),
        planned_outputs=[str(x) for x in planned],
    )
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 0
    assert job["status"] == "done" and job["outputs"] == [str(x) for x in planned]


def test_local_job_records_planned_outputs_before_writing(state, _ws_module, monkeypatch, tmp_path):
    """planned_outputs are saved before writing the files and do not appear in the API response."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    _touch(out / "lecture.md", ago_s=86400)
    job = job_dict("plan1", path=str(tmp_path / "lecture.mp3"), output_dir=str(out))
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert job["planned_outputs"] == job["outputs"]
    assert "_20" in Path(job["outputs"][0]).name  # the old lecture.md is not overwritten
    assert "planned_outputs" not in ws.public(job)


def test_partial_outputs_of_interrupted_run_are_replaced(state, _ws_module, monkeypatch, tmp_path):
    """A failure mid-write: the partial file is deleted, the result is written under the same name, no duplicate."""
    ws = _ws_module
    seen, out = _local_env(state, monkeypatch, tmp_path, ws)
    started = datetime.now() - timedelta(minutes=5)
    partial = out / "lecture.md"
    _touch(partial)  # the .srt did not get written
    job = job_dict(
        "part1",
        path=str(tmp_path / "lecture.mp3"),
        output_dir=str(out),
        resumed=1,
        started=started.isoformat(timespec="seconds"),
        planned_outputs=[str(partial), str(out / "lecture.srt")],
    )
    ORIG_RUN_LOCAL(job)
    assert seen["tr"] == 1
    assert sorted(Path(x).name for x in job["outputs"]) == ["lecture.md", "lecture.srt"]
    assert sorted(x.name for x in out.iterdir()) == ["lecture.md", "lecture.srt"]


# ---------------------------------------------------------------- runner steps


def test_transcript_only_job_is_done_and_keeps_no_transcript_done(env, tmp_path):
    j = local_job(tmp_path)
    run_local_job(j)
    assert j["status"] == "done" and j["progress"] == 100
    assert "transcript_done" not in j  # only a job with a summary keeps the transcript state
    assert env["summary"] == [] and env["phase"] == []
    assert j["language"] == "ru" and j["duration"] == 4.0
    assert j["languages"] == {"ru": 0.571, "en": 0.429}


def test_summary_job_without_other_summaries_is_done_with_summary_outputs(env, tmp_path):
    j = local_job(tmp_path, summary=True)
    run_local_job(j)
    assert j["status"] == "done"
    assert j["transcript_done"]["summary_lang"] == "ru"
    assert len(env["summary"]) == 1 and env["summary"][0]["detected"] == "ru"
    assert j["outputs"][-1].endswith(".summary.md")


def test_summary_job_deferred_when_another_summary_waits_and_md_requested(env, tmp_path):
    store.JOBS["other"] = {"id": "other", "summary": True, "status": "queued"}
    j = local_job(tmp_path, summary=True)
    run_local_job(j)
    assert j["status"] == "queued" and j["summary_deferred"] is True and j["progress"] == 50
    assert env["summary"] == []  # the summary waits for the queue end
    assert j["transcript_done"]["outputs"] == j["outputs"]


def test_summary_job_not_deferred_without_md_format(env, tmp_path):
    store.JOBS["other"] = {"id": "other", "summary": True, "status": "queued"}
    j = local_job(tmp_path, summary=True, formats=["txt"])
    run_local_job(j)
    assert j["status"] == "done" and "summary_deferred" not in j
    assert len(env["summary"]) == 1


def test_stop_during_deferral_raises_and_job_stays_running(env, tmp_path):
    store.JOBS["other"] = {"id": "other", "summary": True, "status": "queued"}
    j = local_job(tmp_path, summary=True, stop_requested=True)
    with pytest.raises(JobStopped):
        run_local_job(j)
    assert j["status"] == "running" and "summary_deferred" not in j
    assert j["transcript_done"]["stem"] == "урок 1 (часть)"  # the transcript is still remembered


def test_deferred_summary_runs_only_the_summary_from_ready_md(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    md = out / "урок 1 (часть).md"
    md.write_text("# md\n", encoding="utf-8")
    j = local_job(
        tmp_path,
        summary=True,
        summary_deferred=True,
        transcript_done={
            "outputs": [str(md)],
            "stem": "урок 1 (часть)",
            "info": {"language": "ru"},
            "summary_lang": "he",
        },
    )
    run_local_job(j)
    assert env["phase"] == ["x1"]  # the phase switch before the summary
    assert env["transcribe"] == []  # nothing transcribed again
    assert env["summary"][0]["detected"] == "he"  # the language saved with the transcript wins
    assert j["status"] == "done" and j["outputs"][0] == str(md)


def test_ready_md_without_md_in_outputs_returns_false_and_leaves_job(env, tmp_path):
    j = local_job(tmp_path, status="running")
    td = {"outputs": [str(tmp_path / "a.txt")], "stem": "a"}
    assert runners._summary_from_ready_md(j, td, tmp_path / "a.mp3", False) is False
    assert "summary_outputs" not in j and env["summary"] == []


def test_ready_md_detected_language_falls_back_to_info(env, tmp_path):
    md = tmp_path / "b.md"
    md.write_text("text", encoding="utf-8")
    j = local_job(tmp_path, summary=True)
    td = {"outputs": [str(md)], "stem": "b", "info": {"language": "de", "duration": 9.0}}
    assert runners._summary_from_ready_md(j, td, tmp_path / "b.mp3", False) is True
    assert env["summary"][0]["detected"] == "de"
    assert j["duration"] == 9.0 and j["status"] == "done"


def test_ready_md_without_any_language_passes_none(env, tmp_path):
    md = tmp_path / "c.md"
    md.write_text("text", encoding="utf-8")
    j = local_job(tmp_path, summary=True)
    td = {"outputs": [str(md)], "stem": "c"}
    runners._summary_from_ready_md(j, td, tmp_path / "c.mp3", False)
    assert env["summary"][0]["detected"] is None
    assert env["phase"] == []  # not deferred: no phase switch


def test_ready_md_keeps_unicode_path_and_text(env, tmp_path):
    md = tmp_path / "Лекция №1 — 100%.md"
    md.write_text("Привет, 🙂 и ✓", encoding="utf-8")
    j = local_job(tmp_path, summary=True)
    td = {"outputs": [str(md)], "stem": "Лекция №1 — 100%", "info": {}}
    runners._summary_from_ready_md(j, td, tmp_path / "x.mp3", False)
    assert env["summary"][0]["md"] == "Привет, 🙂 и ✓"
    assert env["summary"][0]["stem"] == "Лекция №1 — 100%"


def test_interrupted_run_with_all_planned_files_written_finishes_job(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    planned = []
    for name in ("a.md", "a.txt"):
        p = out / name
        p.write_text("x", encoding="utf-8")
        set_mtime(p, since + timedelta(minutes=1))
        planned.append(str(p))
    j = local_job(tmp_path, planned_outputs=planned, formats=["md", "txt"], resume={"done": []})
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is True
    assert j["status"] == "done" and j["outputs"] == planned and j["stage"] == ""


def test_interrupted_run_deletes_only_partial_files_written_after_start(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    old = out / "a.md"  # from an earlier run: older than the restart point, must survive
    old.write_text("old", encoding="utf-8")
    set_mtime(old, since - timedelta(hours=1))
    new = out / "a.txt"  # written by the interrupted run: partial, must go
    new.write_text("new", encoding="utf-8")
    set_mtime(new, since + timedelta(seconds=30))
    j = local_job(tmp_path, planned_outputs=[str(old), str(new)], formats=["md", "txt"])
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is False
    assert old.exists() and not new.exists()
    assert "status" in j and j["status"] == "running"


def test_single_planned_file_written_just_before_start_counts_as_written(env, tmp_path):
    # the start is taken 2 s earlier than the stored timestamp, so a file 1 s before it still counts as written:
    # the run finished the files, it does not need a resume
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    p = out / "a.md"
    p.write_text("x", encoding="utf-8")
    set_mtime(p, since - timedelta(seconds=1))
    j = local_job(tmp_path, planned_outputs=[str(p)], formats=["md"])
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is True
    assert p.exists() and j["status"] == "done" and j["outputs"] == [str(p)]


def test_interrupted_run_without_planned_outputs_and_no_files_returns_false(env, tmp_path):
    j = local_job(tmp_path, output_dir=str(tmp_path / "empty"), formats=["md"])
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", "2026-12-01T10:00:00") is False
    assert j["status"] == "running"


def test_interrupted_run_fallback_names_come_from_formats(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    for name in ("clip.md", "clip.srt"):
        p = out / name
        p.write_text("x", encoding="utf-8")
        set_mtime(p, since + timedelta(minutes=5))
    j = local_job(tmp_path, output_dir=str(out), formats=["srt", "md"])  # no planned_outputs: names by src.stem
    assert runners._finish_interrupted_run(j, tmp_path / "clip.mp3", since.isoformat()) is True
    assert j["outputs"] == [str(out / "clip.srt"), str(out / "clip.md")]


def test_interrupted_run_unknown_format_is_not_done_and_does_not_crash(env, tmp_path):
    j = local_job(tmp_path, output_dir=str(tmp_path), formats=["docx"], planned_outputs=None)
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", "2026-12-01T10:00:00") is False


def test_interrupted_run_bad_start_time_is_not_done(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    p = out / "a.md"
    p.write_text("x", encoding="utf-8")
    j = local_job(tmp_path, planned_outputs=[str(p)], formats=["md"])
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", "не дата") is False
    assert p.exists()  # the timestamp cannot be read, so nothing is judged partial and removed


def test_interrupted_run_summary_is_made_when_md_done_but_summary_missing(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    md = out / "a.md"
    md.write_text("# md text", encoding="utf-8")
    set_mtime(md, since + timedelta(minutes=1))
    j = local_job(tmp_path, planned_outputs=[str(md)], formats=["md"], summary=True)
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is True
    assert env["summary"][0]["md"] == "# md text" and env["summary"][0]["stem"] == "a"
    assert j["outputs"][-1].endswith(".summary.md")


def test_interrupted_run_existing_summary_is_not_redone(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    since = datetime(2026, 12, 1, 10, 0, 0)
    md = out / "a.md"
    md.write_text("x", encoding="utf-8")
    set_mtime(md, since + timedelta(minutes=1))
    j = local_job(
        tmp_path, planned_outputs=[str(md)], formats=["md"], summary=True, summary_outputs=["kept.summary.md"]
    )
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is True
    assert env["summary"] == [] and j["outputs"] == [str(md), "kept.summary.md"]


def test_transcribe_writes_each_format_in_order_and_plans_outputs(env, tmp_path):
    j = local_job(tmp_path, formats=["txt", "srt", "md"])
    run = runners._transcribe_to_files(j, tmp_path / "урок 1 (часть).mp3", None)
    names = [os.path.basename(p) for p in run["outputs"]]
    assert names == ["урок 1 (часть).txt", "урок 1 (часть).srt", "урок 1 (часть).md"]
    assert j["planned_outputs"] == run["outputs"]
    assert all(os.path.isfile(p) for p in run["outputs"])
    assert "Привет мир" in open(run["outputs"][0], encoding="utf-8").read()


def test_transcribe_existing_output_gets_timestamp_suffix_when_not_overwriting(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "clip.md").write_text("old", encoding="utf-8")
    j = local_job(tmp_path, output_dir=str(out), path=str(tmp_path / "clip.mp3"), formats=["md"], overwrite=False)
    run = runners._transcribe_to_files(j, tmp_path / "clip.mp3", None)
    assert re.fullmatch(r"clip_\d{8}-\d{6}\.md", os.path.basename(run["outputs"][0]))
    assert (out / "clip.md").read_text(encoding="utf-8") == "old"  # the old result is untouched


def test_transcribe_overwrite_true_keeps_plain_name(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "clip.md").write_text("old", encoding="utf-8")
    j = local_job(tmp_path, output_dir=str(out), path=str(tmp_path / "clip.mp3"), formats=["md"], overwrite=True)
    run = runners._transcribe_to_files(j, tmp_path / "clip.mp3", None)
    assert os.path.basename(run["outputs"][0]) == "clip.md"
    assert "Привет" in (out / "clip.md").read_text(encoding="utf-8")


def test_transcribe_reused_stem_never_gets_suffix(env, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "clip.md").write_text("old", encoding="utf-8")
    j = local_job(tmp_path, output_dir=str(out), path=str(tmp_path / "clip.mp3"), formats=["md"], overwrite=False)
    run = runners._transcribe_to_files(j, tmp_path / "clip.mp3", "clip")
    assert os.path.basename(run["outputs"][0]) == "clip.md" and run["stem"] == "clip"


def test_transcribe_creates_missing_output_folder(env, tmp_path):
    out = tmp_path / "новая папка" / "глубже"
    j = local_job(tmp_path, output_dir=str(out), formats=["txt"])
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert out.is_dir() and os.path.isfile(run["outputs"][0])


def test_transcribe_result_languages_are_rounded_and_duration_rounded(env, tmp_path):
    j = local_job(tmp_path, formats=["txt"])
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert run["res"]["duration"] == 4.0
    assert run["res"]["language"] == "ru"
    assert run["res"]["languages"] == {"ru": 0.571, "en": 0.429}  # 2.0 s vs 1.5 s, rounded to 3 places


def test_transcribe_empty_segments_fall_back_to_detected_language(env, tmp_path, monkeypatch):
    monkeypatch.setattr(
        runners.transcribe_mod,
        "transcribe_audio",
        lambda audio, *a, **k: ([], SimpleNamespace(language="he", duration=0.0)),
    )
    j = local_job(tmp_path, formats=["txt"])
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert run["res"] == {"language": "he", "languages": {}, "duration": 0.0}


def test_transcribe_meta_marks_multi_language_mode(env, tmp_path):
    j = local_job(tmp_path, formats=["md"], language="multi", prompt_source="whisper_prompt.txt")
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert run["meta"]["language_mode"] == "multi"
    assert run["meta"]["prompt_source"] == "whisper_prompt.txt"
    assert "language_mode: multi" in open(run["outputs"][0], encoding="utf-8").read()


def test_defer_remembers_transcript_even_when_not_deferred(env, tmp_path):
    j = local_job(tmp_path, summary=True, formats=["txt"])
    assert runners._defer_summary(j, _run(outputs=["a.txt"])) is False
    assert j["transcript_done"]["outputs"] == ["a.txt"] and j["transcript_done"]["summary_lang"] == "en"
    assert j["status"] == "running"


def test_defer_with_no_other_summary_is_false(env, tmp_path):
    j = local_job(tmp_path, summary=True)
    assert runners._defer_summary(j, _run()) is False
    assert j["status"] == "running" and "summary_deferred" not in j


def test_defer_does_not_count_the_job_itself(env, tmp_path):
    j = local_job(tmp_path, summary=True)
    store.JOBS[j["id"]] = dict(j, status="queued")  # the job is in the list as queued: not "another" job
    assert runners._defer_summary(j, _run()) is False


def test_defer_ignores_other_summary_job_waiting_for_youtube_block(env, tmp_path):
    store.JOBS["blocked"] = {"id": "blocked", "summary": True, "status": "queued", "retry_at": 1e12}
    j = local_job(tmp_path, summary=True)
    assert runners._defer_summary(j, _run()) is False


def test_defer_puts_job_back_with_progress_and_language(env, tmp_path):
    store.JOBS["other"] = {"id": "other", "summary": True, "status": "queued"}
    j = local_job(tmp_path, summary=True, progress=80)
    assert runners._defer_summary(j, _run(outputs=["a.md", "a.txt"])) is True
    assert j["status"] == "queued" and j["summary_deferred"] is True and j["progress"] == 50
    assert j["outputs"] == ["a.md", "a.txt"] and j["language"] == "en"
    assert "расшифровка готова" in j["stage"]


def test_defer_stop_requested_raises_and_status_untouched(env, tmp_path):
    store.JOBS["other"] = {"id": "other", "summary": True, "status": "queued"}
    j = local_job(tmp_path, summary=True, stop_requested=True, progress=80)
    with pytest.raises(JobStopped):
        runners._defer_summary(j, _run())
    assert j["status"] == "running" and j["progress"] == 80 and "summary_deferred" not in j
    assert env["summary"] == [] and store.JOB_QUEUE.empty()
    assert not os.path.exists(config.STATE_FILE)  # no save on the stop path


# ---------------------------------------------------------------- summaries through the text model


def test_local_summary_success_writes_transcript_and_summary(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", lang="en")
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    out = local_env.tmp / "out"
    assert (out / "lec.md").is_file()
    summ = out / "summary_lec.md"
    assert summ.is_file() and "Тезисы готовы" in summ.read_text(encoding="utf-8")
    assert job["summary_outputs"] == [str(summ)]
    assert str(out / "lec.md") in job["outputs"] and str(summ) in job["outputs"]
    assert "summary_error" not in job
    assert local_env.unloads == [1]  # the last job with a summary — the model is unloaded


def test_local_summary_llm_error_keeps_transcript(ws, local_env):
    local_env.llm.chat_code = 500
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert job["status"] == "done"
    assert (local_env.tmp / "out" / "lec.md").is_file()
    assert job["summary_outputs"] == []
    assert job["summary_error"]
    assert all(not Path(o).name.startswith("summary_") for o in job["outputs"])


def test_local_summary_start_failure_keeps_transcript(ws, local_env):
    local_env.llm.models = None
    local_env.llm.start_code = 1
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert job["status"] == "done"
    assert "не удалось запустить" in job["summary_error"]


def test_local_summary_ru_title_and_lang(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", lang="ru")
    assert ev.wait(10)
    text = (local_env.tmp / "out" / "summary_lec.md").read_text(encoding="utf-8")
    assert text.startswith("# Саммари: lec.mp3")
    assert "конспект всегда пиши по-русски" in local_env.llm.requests[0][1]["messages"][0]["content"]


def test_local_summary_with_srt_only_output_gives_md_summary(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", formats=("srt",))
    assert ev.wait(10)
    assert job["status"] == "done"
    assert [Path(o).name for o in job["summary_outputs"]] == ["summary_lec.md"]


def test_local_job_without_summary_never_calls_llm(ws, local_env):
    job, ev = enqueue_local(ws, local_env, "lec.mp3", summary=False)
    assert ev.wait(10)
    assert job["status"] == "done"
    assert local_env.llm.requests == [] and local_env.llm.scripts == []
    assert local_env.unloads == []  # without a summary there is nothing to unload


def test_local_stop_during_summary_stops_unloads_both_models(ws, local_env):
    bind = stop_when_chatting(local_env.llm)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    bind(job)
    assert ev.wait(10)
    assert job["status"] == "stopped"
    assert local_env.mgr.unloads == 1  # Whisper unloaded
    assert local_env.unloads == [1]  # and the text model too
    assert llm_mod.llm.active == 0
    assert "summary_error" not in job


def test_local_batch_summaries_after_all_transcripts(ws, local_env, wait_for):
    """Batch (variant A): the first job's summary waits until the second is transcribed; before the summary
    Whisper is unloaded, the text model is restarted fully on the GPU; the LLM unload comes after the last one."""
    _idle_worker(ws)
    local_env.unloads.clear()
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"first.mp3": ev1, "second.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "first.mp3")
    j2, e2 = enqueue_local(ws, local_env, "second.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    assert j1["progress"] == 50 and j1["outputs"] and j1["transcript_done"]
    assert not e1.is_set() and local_env.llm.requests == []  # the summary has not started yet
    assert local_env.mgr.unloads == 0  # the second job needs Whisper
    ev2.set()
    assert e1.wait(10) and j1["status"] == "done", j1.get("error")
    assert local_env.unloads == []  # the second still waits for its summary
    assert e2.wait(10) and j2["status"] == "done", j2.get("error")
    assert local_env.unloads == [1]
    assert local_env.mgr.unloads >= 1  # Whisper unloaded before the summary
    assert local_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]  # restart fully on the GPU — once
    assert "summary_deferred" not in j1 and "summary_deferred" not in j2
    assert any(Path(x).name.startswith("summary_") for x in j1["outputs"])


def test_local_single_summary_not_deferred_and_no_gpu_restart(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "summary_deferred" not in job
    assert local_env.mgr.unloads == 0 and local_env.llm.start_args == []


def test_local_deferred_job_stopped_in_queue_reruns_summary_only(ws, local_env, wait_for):
    _idle_worker(ws)
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"a.mp3": ev1, "b.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "a.mp3")
    j2, e2 = enqueue_local(ws, local_env, "b.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    worker_mod.stop(j1["id"])
    assert j1["status"] == "stopped"
    ev2.set()
    assert e2.wait(10) and j2["status"] == "done", j2.get("error")
    calls = len(local_env.calls)
    worker_mod.rerun(j1["id"])
    wait_for(lambda: j1["status"] in ("done", "error"), timeout=10)
    assert j1["status"] == "done", j1.get("error")
    assert len(local_env.calls) == calls  # not transcribed again
    assert any(Path(x).name.startswith("summary_") for x in j1["outputs"])


def test_local_failed_summary_still_releases_model_after_job(ws, local_env):
    local_env.llm.chat_code = 500
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10)
    assert local_env.unloads == [1]


def test_local_restart_mid_summary_must_not_drop_summary(ws, local_env):
    """A crash/restart during the summary: the transcript is already on disk, on resume run_local_job
    considers the job done and exits without the summary. Expected: the summary is made anyway."""
    out = local_env.tmp / "out"
    out.mkdir(parents=True)
    job = make_job_summary(
        ws,
        out,
        formats=("md",),
        lang="en",
        id="resume1",
        resumed=1,
        path=str(local_env.tmp / "lec.mp3"),
        model="large-v3",
        language="ru",
        task="transcribe",
        prompt=None,
        prompt_source=None,
        hotwords=None,
        hotwords_source=None,
        vad_filter=True,
        overwrite=False,
        batched=False,
        output_dir=str(out),
        status="queued",
    )
    job["started"] = ws.now_iso()
    (out / "lec.md").write_text("# транскрипт\n", encoding="utf-8")  # written after the run started
    job["planned_outputs"] = [str(out / "lec.md")]
    runners.run_local_job(job)
    assert job["status"] == "done"
    assert (out / "summary_lec.md").is_file()
    assert job["summary_outputs"]


def test_stop_then_rerun_duplicates_transcript(ws, local_env, wait_for):
    """A stop during the summary: the transcript is already written. "Run again" transcribes the file again,
    sees the old transcript and writes a second copy with a time stamp. Expected: no duplicate."""
    bind = stop_when_chatting(local_env.llm)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    local_env.llm.before_stream = None
    ws.rerun_job(job["id"])
    wait_for(lambda: job["status"] == "done", msg="повторный запуск")
    names = sorted(p.name for p in (local_env.tmp / "out").glob("lec*.md"))
    assert names == ["lec.md"]


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
def test_local_job_progress_transcribe_half_then_summary_half(ws, llm_srv, monkeypatch, tmp_path):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, steps=(0, 50, 100))
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(ws, tmp_path)
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done" and job["progress"] == 100
    assert job.hist == sorted(job.hist)  # monotonic
    assert job.hist[:3] == [0, 25, 50]  # transcription: p//2
    assert all(p <= 50 for p in job.hist[:3])
    assert all(50 <= p < 100 for p in job.hist[3:]), job.hist  # summary — the second half
    assert any(p > 50 for p in job.hist[3:])  # and the bar grows during the answer


@pytest.mark.usefixtures("llm_srv")
def test_local_job_without_summary_progress_is_untouched(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, steps=(0, 50, 100))
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(ws, tmp_path, summary=False)
    ORIG_RUN_LOCAL(job)
    assert job.hist[:3] == [0, 50, 100]  # without a summary — as before, the full scale
    assert llm_srv.requests == []


@pytest.mark.usefixtures("llm_srv")
def test_summary_only_rerun_after_stop_starts_at_50_local(ws, llm_srv, monkeypatch, tmp_path):
    """The transcript is already written, the summary was interrupted: "Run again" only makes the summary and
    starts the bar at 50, not 0."""
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    md = tmp_path / "out" / "lec.md"
    md.parent.mkdir(parents=True)
    md.write_text("# Расшифровка\n\n[00:00:01] Привет\n", encoding="utf-8")
    calls = []
    scripted_transcribe(ws, monkeypatch, calls)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(
        ws,
        tmp_path,
        transcript_done={
            "outputs": [str(md)],
            "stem": "lec",
            "info": {"language": "ru", "languages": {"ru": 1.0}, "duration": 4.0},
        },
    )
    ORIG_RUN_LOCAL(job)
    assert calls == []  # transcription did not run
    assert job.hist[0] == 50 and job.hist == sorted(job.hist)
    assert job["status"] == "done" and job["progress"] == 100


@pytest.mark.usefixtures("llm_srv")
def test_local_summary_language_follows_detected_not_page(ws, llm_srv, monkeypatch, tmp_path):
    """A Russian recording with en requested: the summary is in Russian (detected from the text)."""
    calls = []
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    scripted_transcribe(ws, monkeypatch, calls, language="ru")
    job = local_job_summary_progress(ws, tmp_path, language="en", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert "конспект всегда пиши по-русски" in llm_srv.requests[-1][1]["messages"][0]["content"]


@pytest.mark.usefixtures("llm_srv")
def test_local_summary_german_latin_transcript_asks_for_german(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    de = [
        SimpleNamespace(start=0.0, end=2.0, text="Guten Tag und willkommen zur Vorlesung"),
        SimpleNamespace(start=2.0, end=4.0, text="Heute sprechen wir über Geschichte"),
    ]
    scripted_transcribe(ws, monkeypatch, calls, segs=de, language="de")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(ws, tmp_path, language="auto")
    ORIG_RUN_LOCAL(job)
    assert "(ISO code 'de')" in llm_srv.requests[-1][1]["messages"][0]["content"]


@pytest.mark.usefixtures("llm_srv")
def test_local_ukrainian_summary_asks_for_uk_and_records_it(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, segs=UK_SEGS, language="uk")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(ws, tmp_path, language="auto", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done", job.get("error")
    assert "(ISO code 'uk')" in llm_srv.requests[-1][1]["messages"][0]["content"]
    assert job["summary_lang"] == "uk"


@pytest.mark.usefixtures("llm_srv")
def test_local_german_job_records_summary_lang_de(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, segs=DE_SEGS, language="de")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager_summary())
    job = local_job_summary_progress(ws, tmp_path, language="auto", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert job["summary_lang"] == "de"


# ---------------------------------------------------------------- callers go through summary_step


def test_local_job_summary_goes_through_summary_step(ws, local_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [c["where"] for c in calls] == ["lec.mp3"]
    assert calls[0]["job_id"] == job["id"]
    assert job["summary_outputs"] and all(p in job["outputs"] for p in job["summary_outputs"])


def test_local_job_keeps_the_list_returned_by_summary_step(ws, local_env, monkeypatch):
    _idle_worker(ws)
    stub_out = [str(local_env.tmp / "summary_stub.md")]
    replace_summary(monkeypatch, lambda job, *a, **kw: list(stub_out))
    job, ev = enqueue_local(ws, local_env, "lec2.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_outputs"] == stub_out
    assert set(stub_out) <= set(job["outputs"])


def test_local_job_summary_error_from_step_keeps_transcript(ws, local_env, monkeypatch):
    """A summary error is stored on the job; the transcript still makes the job done (not an error)."""
    _idle_worker(ws)

    def failing(job, md_text, out_dir, stem, where, **kw):
        job["summary_error"] = "модель недоступна"
        return []

    replace_summary(monkeypatch, failing)
    job, ev = enqueue_local(ws, local_env, "lec3.mp3")
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    assert job["summary_error"] == "модель недоступна"
    assert job["summary_outputs"] == []
