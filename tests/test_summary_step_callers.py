"""The three job kinds reach the summary through summary_step.job_summary (local file, link, summary-only .md):
a patch of summary_step intercepts all of them, the callers use the returned value and the error / stop outcomes,
and store no longer offers a summary entry point. Offline: Whisper, the download and the model are stubs from
test_summary.py; the llama-server is the fake there too. Fixtures are reused, not copied."""
import pytest

from app.errors.job_errors import JobStopped
from app.jobs import store, summary_step
from test_md_summary import enqueue_md  # noqa: F401
from test_summary import (  # fixtures and helpers of the summary tests  # noqa: F401
    _idle_worker, enqueue_local, llm_srv, local_env, real_runners, url_env, url_items,
)


def record_calls(monkeypatch):
    """Wraps summary_step.job_summary (the real one runs inside): records where and the job id of each call."""
    calls = []
    real = summary_step.job_summary

    def spy(job, md_text, out_dir, stem, where, **kw):
        calls.append({"where": where, "job_id": job["id"]})
        return real(job, md_text, out_dir, stem, where, **kw)
    monkeypatch.setattr(summary_step, "job_summary", spy)
    return calls


def replace_summary(monkeypatch, fn):
    """Puts a stub in place of summary_step.job_summary (the callers look it up on the module each time)."""
    monkeypatch.setattr(summary_step, "job_summary", fn)


# ------------------------------------------------------------ local file job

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


# ------------------------------------------------------------ link job (batch and single)

def test_url_batch_every_file_goes_through_summary_step(ws, url_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [c["where"] for c in calls] == ["a.mp4", "b.mp4"]
    assert {c["job_id"] for c in calls} == {job["id"]}


def test_url_batch_summary_error_of_one_file_goes_to_errors(ws, url_env, monkeypatch):
    """Only where == a.mp4 fails: the batch goes on, the error is listed for that file (url_job, multi)."""
    _idle_worker(ws)
    real = summary_step.job_summary

    def one_fails(job, md_text, out_dir, stem, where, **kw):
        if where == "a.mp4":
            job["summary_error"] = "таймаут"
            return []
        return real(job, md_text, out_dir, stem, where, **kw)
    replace_summary(monkeypatch, one_fails)
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert any("a.mp4" in e and "таймаут" in e for e in job.get("errors", []))
    assert "summary_error" not in job


def test_url_single_file_goes_through_summary_step(ws, url_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [c["where"] for c in calls] == ["lec.mp4"]


# ------------------------------------------------------------ summary-only job from a .md

def test_md_job_goes_through_summary_step(ws, local_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    job, ev = enqueue_md(local_env, "lec.md")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [c["where"] for c in calls] == ["lec.md"]
    assert calls[0]["job_id"] == job["id"]


def test_md_job_summary_error_from_step_fails_the_job(ws, local_env, monkeypatch):
    """For a summary-only job a summary error is a job error (md_summary raises it)."""
    _idle_worker(ws)

    def failing(job, md_text, out_dir, stem, where, **kw):
        job["summary_error"] = "модель вернула пустой ответ"
        return []
    replace_summary(monkeypatch, failing)
    job, ev = enqueue_md(local_env, "lec2.md")
    assert ev.wait(10)
    assert job["status"] == "error"
    assert "модель вернула пустой ответ" in str(job.get("error"))


def test_md_job_stop_raised_in_step_is_a_stop_not_an_error(ws, local_env, monkeypatch):
    _idle_worker(ws)

    def stopping(job, md_text, out_dir, stem, where, **kw):
        raise JobStopped()
    replace_summary(monkeypatch, stopping)
    job, ev = enqueue_md(local_env, "lec3.md")
    assert ev.wait(10)
    assert job["status"] == "stopped"


# ------------------------------------------------------------ the old entry point is gone from store

def test_store_offers_no_summary_entry_point_to_patch(monkeypatch):
    """A test or caller that still patches store.job_summary fails at once (no silent no-op)."""
    assert not hasattr(store, "job_summary")
    with pytest.raises(AttributeError):
        monkeypatch.setattr(store, "job_summary", lambda *a, **kw: [])
