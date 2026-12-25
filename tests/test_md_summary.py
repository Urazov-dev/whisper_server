"""app/jobs/md_summary.py: summary-only jobs from a ready .md — read_md checks, run, batch, errors."""
import pytest

import app.summary.llm as llm_mod
from app.errors.job_errors import JobStopped
from app.jobs import md_summary, summary_step, worker as worker_mod
from app.results import result_files
from app.transcription import transcribe as transcribe_mod
from helpers import (
    MD,
    _idle_worker,
    asgi_call,
    enqueue_local,
    enqueue_md,
    hold_audio,
    llm_srv,
    local_env,
    md_file,
    real_runners,
    record_calls,
    replace_summary,
)


def spy(monkeypatch, env):
    """Order of steps: ("tr", label) transcription, ("sum", name) summary, ("whisper_unload",) Whisper unload."""
    order = []
    prev_tr = transcribe_mod.transcribe_audio  # already replaced by the fake from local_env (with gates)
    real_js = summary_step.job_summary
    real_unload = env.mgr.unload

    def tr(audio, *a, label="", **kw):
        name = label.split(" ")[-1]                          # label: "job <id> <name>"
        order.append(("tr", name))
        return prev_tr(audio, *a, label=label, **kw)

    def js(job, md_text, out_dir, stem, where, **kw):
        order.append(("sum", where))
        return real_js(job, md_text, out_dir, stem, where, **kw)

    def unload(*a, **kw):
        order.append(("whisper_unload",))
        return real_unload(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", tr)
    monkeypatch.setattr(summary_step, "job_summary", js)
    monkeypatch.setattr(env.mgr, "unload", unload)
    return order


MD_OK = "# Лекция\n\n[00:00:00] текст\n".encode("utf-8")


# ---------------------------------------------------------------- summary from a ready .md

def test_md_job_writes_summary_without_whisper(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "lec.md")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    out = local_env.tmp / "summary_lec.md"
    assert out.is_file() and job["outputs"] == [str(out)] == job["summary_outputs"]
    assert local_env.calls == []                                  # Whisper was not called
    assert local_env.mgr.unloads == 0 and local_env.llm.start_args == []
    assert local_env.unloads == [1]                               # the model is unloaded after the last summary


def test_md_batch_unloads_whisper_and_uses_full_gpu(ws, local_env):
    _idle_worker(ws)
    j1, e1 = enqueue_md(local_env, "a.md", deferred=True)
    j2, e2 = enqueue_md(local_env, "b.md", deferred=True)
    assert e1.wait(10) and e2.wait(10)
    assert j1["status"] == j2["status"] == "done"
    assert local_env.mgr.unloads >= 1
    assert local_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]
    assert local_env.unloads == [1]                               # unload — once, after the second


def test_md_job_summary_failure_is_job_error(ws, local_env):
    _idle_worker(ws)
    local_env.llm.chat_code = 500
    job, ev = enqueue_md(local_env, "lec.md")
    assert ev.wait(10) and job["status"] == "error"
    assert job["error"] and "summary_error" not in job


def test_md_job_source_deleted_before_run_is_error(ws, local_env):
    _idle_worker(ws)
    p = local_env.tmp / "gone.md"
    p.write_bytes(MD)
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp)
    p.unlink()
    assert ev.wait(10) and job["status"] == "error" and "не найден" in job["error"]


def test_md_job_rerun_after_done_makes_summary_again(ws, local_env, wait_for):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "lec.md")
    assert ev.wait(10) and job["status"] == "done"
    out = local_env.tmp / "summary_lec.md"
    out.unlink()
    worker_mod.rerun(job["id"])
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10)
    assert job["status"] == "done", job.get("error")
    assert out.is_file()                                           # recreated; the previous result has the same path


def test_md_batch_job_prepares_gpu_and_clears_flag_when_done(ws, local_env):
    """The batch flag is cleared only when done: after a restart in the middle of the job the GPU is prepared again."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "a.md", deferred=True)
    assert ev.wait(10) and job["status"] == "done"
    assert "summary_deferred" not in job and local_env.mgr.unloads >= 1


# ---------------------------------------------------------------- summary from a ready .md

def test_md_summary_language_from_request_is_used(ws, local_env):
    _idle_worker(ws)
    p = md_file(local_env.tmp, "page_ru.md")
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == "ru"


@pytest.mark.parametrize("asked, expected", [("auto", "ru"), ("en", "en")])
def test_md_summary_language_asked_or_from_frontmatter(ws, local_env, asked, expected):
    """.md made by this server: "auto" keeps the recording language from the frontmatter; ru / en asked wins."""
    _idle_worker(ws)
    text = "---\nlanguage: ru\n---\n# Лекция\n\nтекст\n".encode("utf-8")
    p = md_file(local_env.tmp, "fm.md", text)
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, asked)
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == expected


def test_md_job_emptied_after_enqueue_is_error(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "blocker.mp3")      # the worker is busy, the md waits in the queue
    p = md_file(local_env.tmp, "emptied.md")
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    p.write_bytes(b"  \n")
    gate.set()
    assert ev.wait(10) and job["status"] == "error" and "пустой" in job["error"]


def test_md_job_too_big_at_run_is_error(ws, local_env, monkeypatch):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "blocker2.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "grew.md"), local_env.tmp, "ru")
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 5)      # the limit was tightened after queueing
    gate.set()
    assert ev.wait(10) and job["status"] == "error" and "больше" in job["error"]


def test_md_summary_empty_model_reply_is_error_without_file(ws, local_env):
    _idle_worker(ws)
    local_env.llm.reply = []                                # the model answered with nothing
    job, ev = enqueue_md(local_env, "empty_reply.md")
    assert ev.wait(10) and job["status"] == "error"
    assert "пуст" in job["error"]
    assert not (local_env.tmp / "summary_empty_reply.md").exists()
    assert job["summary_outputs"] == []


def test_md_summary_error_then_rerun_succeeds(ws, local_env, wait_for):
    _idle_worker(ws)
    local_env.llm.chat_code = 500
    job, ev = enqueue_md(local_env, "retry.md")
    assert ev.wait(10) and job["status"] == "error"
    local_env.llm.chat_code = 200
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert (local_env.tmp / "summary_retry.md").is_file()
    assert "summary_error" not in job and job["error"] is None


def test_mixed_queue_audio_then_md_batch_then_audio_summary(ws, local_env, monkeypatch, wait_for):
    """Queue: transcription A (held) → a batch of two .md → audio B with a summary."""
    _idle_worker(ws)
    order = spy(monkeypatch, local_env)
    jx, gate = hold_audio(ws, local_env, "gate.mp3")
    wait_for(lambda: jx["status"] == "running", msg="gate running")
    m1, e1 = enqueue_md(local_env, "m1.md", deferred=True)
    m2, e2 = enqueue_md(local_env, "m2.md", deferred=True)
    jy, ey = enqueue_local(ws, local_env, "y.mp3", summary=True, lang="ru")
    gate.set()
    assert ey.wait(15) and jy["status"] == "done", jy.get("error")
    assert m1["status"] == m2["status"] == "done"
    assert order[0] == ("tr", "gate.mp3")
    i = order.index
    assert i(("sum", "m1.md")) < i(("sum", "m2.md")) < i(("tr", "y.mp3")) < i(("sum", "y.mp3"))
    assert i(("whisper_unload",)) < i(("sum", "m1.md"))     # Whisper is unloaded before the batch summary
    assert local_env.unloads == [1]                         # the model is unloaded once — after the last summary
    assert local_env.llm.start_args[0] == llm_mod.LLM_BATCH_ARGS


def test_md_batch_only_unloads_llm_once_and_md_not_transcribed(ws, local_env, monkeypatch):
    _idle_worker(ws)
    order = spy(monkeypatch, local_env)
    m1, e1 = enqueue_md(local_env, "bb1.md", deferred=True)
    m2, e2 = enqueue_md(local_env, "bb2.md", deferred=True)
    assert e1.wait(10) and e2.wait(10)
    assert m1["status"] == m2["status"] == "done"
    assert [o for o in order if o[0] == "tr"] == []         # .md files are not transcribed
    assert local_env.unloads == [1]


def test_single_md_does_not_switch_model_to_full_gpu(ws, local_env):
    """A single .md (not a batch) does not move the text model onto the whole GPU."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "single.md")
    assert ev.wait(10) and job["status"] == "done"
    assert local_env.llm.start_args == []


# ---------------------------------------------------------------- result files

def test_read_md_missing_file_is_md_error(tmp_path):
    with pytest.raises(md_summary.MdError, match="не найден"):
        md_summary.read_md(tmp_path / "нет такого.md")


def test_read_md_size_exactly_at_limit_is_accepted(tmp_path, monkeypatch):
    p = tmp_path / "edge.md"
    p.write_bytes(MD_OK)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", len(MD_OK))
    assert md_summary.read_md(p).startswith("# Лекция")


def test_read_md_one_byte_over_limit_is_md_error(tmp_path, monkeypatch):
    p = tmp_path / "over.md"
    p.write_bytes(MD_OK)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", len(MD_OK) - 1)
    with pytest.raises(md_summary.MdError, match="больше"):
        md_summary.read_md(p)


def test_read_md_strips_bom_and_keeps_cyrillic(tmp_path):
    p = tmp_path / "bom.md"
    p.write_bytes(b"\xef\xbb\xbf" + MD_OK)
    text = md_summary.read_md(p)
    assert text.startswith("# Лекция")
    assert "﻿" not in text


@pytest.mark.parametrize("data", [b"\xff\xfe\x00\x00", b"\x80\x81\x82", "# ok".encode("utf-16")])
def test_read_md_not_utf8_is_md_error(tmp_path, data):
    p = tmp_path / "bad.md"
    p.write_bytes(data)
    with pytest.raises(md_summary.MdError, match="UTF-8"):
        md_summary.read_md(p)


@pytest.mark.parametrize("data", [b"", b"   \r\n\t ", b"\xef\xbb\xbf"])
def test_read_md_empty_or_blank_is_md_error(tmp_path, data):
    p = tmp_path / "empty.md"
    p.write_bytes(data)
    with pytest.raises(md_summary.MdError, match="пустой"):
        md_summary.read_md(p)


def test_read_md_directory_is_md_error(tmp_path):
    d = tmp_path / "папка.md"
    d.mkdir()
    with pytest.raises(md_summary.MdError):
        md_summary.read_md(d)


def test_read_md_directory_message_names_the_folder(tmp_path):
    d = tmp_path / "папка с записями.md"
    d.mkdir()
    with pytest.raises(md_summary.MdError, match="это не файл") as exc:
        md_summary.read_md(d)
    assert "папка с записями.md" in str(exc.value)


def test_read_md_permission_error_becomes_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# текст", encoding="utf-8")

    def denied(path):
        raise PermissionError(13, "Access is denied", str(path))

    monkeypatch.setattr(result_files, "read_bytes", denied)
    with pytest.raises(md_summary.MdError, match="не удалось прочитать") as exc:
        md_summary.read_md(p)
    assert isinstance(exc.value, ValueError)
    assert "Access is denied" in str(exc.value)


def test_read_md_generic_oserror_without_strerror_still_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("text", encoding="utf-8")

    def broken(path):
        raise OSError("disk on fire")

    monkeypatch.setattr(result_files, "read_bytes", broken)
    with pytest.raises(md_summary.MdError, match="disk on fire"):
        md_summary.read_md(p)


def test_read_md_size_oserror_becomes_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("text", encoding="utf-8")

    def broken(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(result_files, "size", broken)
    with pytest.raises(md_summary.MdError, match="не удалось прочитать"):
        md_summary.read_md(p)


def test_read_md_file_removed_before_read_is_not_found(tmp_path):
    p = tmp_path / "исчезнувший.md"
    with pytest.raises(md_summary.MdError, match="не найден"):
        md_summary.read_md(p)


# ---------------------------------------------------------------- callers go through summary_step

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
