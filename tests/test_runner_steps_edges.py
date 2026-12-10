"""Edge cases of the split of app/jobs/runners.py run_local_job into _summary_from_ready_md, _finish_interrupted_run,
_transcribe_to_files and _defer_summary. Offline: the audio load and the Whisper call are faked, the summary step
and the text model are faked, files live in tmp_path, and the state file is in tmp_path.
File times are set with os.utime, so "written by the interrupted run" is decided by real mtimes."""
import os
import queue
import re
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from app import config
from app.errors.job_errors import JobStopped
from app.jobs import runners, store
from app.jobs.store import JOBS, JOBS_LOCK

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
    segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир"), SimpleNamespace(start=2.5, end=4.0, text="and more")]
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
    base = {"id": jid, "kind": "local", "status": "running", "path": str(tmp_path / "урок 1 (часть).mp3"),
            "output_dir": str(out), "formats": ["md", "txt"], "summary": False, "overwrite": True,
            "model": "large-v3", "language": "ru", "task": "transcribe", "prompt": None, "vad_filter": True,
            "hotwords": None, "batched": False, "prompt_source": None, "hotwords_source": None,
            "created": "2026-12-01T10:00:00"}
    base.update(kw)
    return base


def set_mtime(path, when):
    ts = when.timestamp()
    os.utime(path, (ts, ts))


# --- run_local_job end to end: the transcript-only path and the summary path -----------------------

def test_transcript_only_job_is_done_and_keeps_no_transcript_done(env, tmp_path):
    j = local_job(tmp_path)
    run_local_job(j)
    assert j["status"] == "done" and j["progress"] == 100
    assert "transcript_done" not in j       # only a job with a summary keeps the transcript state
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
    assert env["summary"] == []                 # the summary waits for the queue end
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
    j = local_job(tmp_path, summary=True, summary_deferred=True,
                  transcript_done={"outputs": [str(md)], "stem": "урок 1 (часть)", "info": {"language": "ru"},
                                   "summary_lang": "he"})
    run_local_job(j)
    assert env["phase"] == ["x1"]                # the phase switch before the summary
    assert env["transcribe"] == []               # nothing transcribed again
    assert env["summary"][0]["detected"] == "he"  # the language saved with the transcript wins
    assert j["status"] == "done" and j["outputs"][0] == str(md)


# --- _summary_from_ready_md ---------------------------------------------------------------------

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
    assert env["phase"] == []                    # not deferred: no phase switch


def test_ready_md_keeps_unicode_path_and_text(env, tmp_path):
    md = tmp_path / "Лекция №1 — 100%.md"
    md.write_text("Привет, 🙂 и ✓", encoding="utf-8")
    j = local_job(tmp_path, summary=True)
    td = {"outputs": [str(md)], "stem": "Лекция №1 — 100%", "info": {}}
    runners._summary_from_ready_md(j, td, tmp_path / "x.mp3", False)
    assert env["summary"][0]["md"] == "Привет, 🙂 и ✓"
    assert env["summary"][0]["stem"] == "Лекция №1 — 100%"


# --- _finish_interrupted_run -------------------------------------------------------------------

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
    old = out / "a.md"            # from an earlier run: older than the restart point, must survive
    old.write_text("old", encoding="utf-8")
    set_mtime(old, since - timedelta(hours=1))
    new = out / "a.txt"           # written by the interrupted run: partial, must go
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
    j = local_job(tmp_path, planned_outputs=[str(md)], formats=["md"], summary=True,
                  summary_outputs=["kept.summary.md"])
    assert runners._finish_interrupted_run(j, tmp_path / "a.mp3", since.isoformat()) is True
    assert env["summary"] == [] and j["outputs"] == [str(md), "kept.summary.md"]


# --- _transcribe_to_files -----------------------------------------------------------------------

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
    monkeypatch.setattr(runners.transcribe_mod, "transcribe_audio",
                        lambda audio, *a, **k: ([], SimpleNamespace(language="he", duration=0.0)))
    j = local_job(tmp_path, formats=["txt"])
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert run["res"] == {"language": "he", "languages": {}, "duration": 0.0}


def test_transcribe_meta_marks_multi_language_mode(env, tmp_path):
    j = local_job(tmp_path, formats=["md"], language="multi", prompt_source="whisper_prompt.txt")
    run = runners._transcribe_to_files(j, tmp_path / "a.mp3", None)
    assert run["meta"]["language_mode"] == "multi"
    assert run["meta"]["prompt_source"] == "whisper_prompt.txt"
    assert "language_mode: multi" in open(run["outputs"][0], encoding="utf-8").read()


# --- _defer_summary ----------------------------------------------------------------------------

def _run(outputs=("a.md",), stem="a"):
    segs = [SimpleNamespace(start=0.0, end=3.0, text="hello world")]
    return {"segs": segs, "info": SimpleNamespace(language="en", duration=3.0), "outputs": list(outputs),
            "stem": stem, "res": {"language": "en", "languages": {"en": 1.0}, "duration": 3.0}}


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
