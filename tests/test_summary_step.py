"""Summary step as a service on plain data (app.jobs.summary_step, moved out of store in §12.7 step 7):
the summary language rules and job_summary's outcomes (success, empty answer, model error, stop, progress,
write error). No server, no queue, no network: the model call summarize_md is replaced in summary_step.
The job is a plain dict; the summary files are written to a temp folder."""
from pathlib import Path

import pytest

from app.errors.job_errors import JobStopped
from app.jobs import summary_step


def plain_job(**kw):
    """A job dict as the worker holds it (only the keys job_summary reads)."""
    job = {"id": "jt01", "formats": ["md"], "status": "running", "stage": "", "progress": 0}
    job.update(kw)
    return job


def stub_model(monkeypatch, answer="Тезисы", error=None, record=None):
    """summarize_md stub: records (lang, job-progress at entry), reports progress 0.5, returns answer or raises."""
    def fake(md_text, lang, should_stop=None, progress=None, **kw):
        if record is not None:
            record.append({"lang": lang, "should_stop": should_stop, "progress": progress})
        if progress:
            progress(0.5)
        if error is not None:
            raise error
        return answer
    monkeypatch.setattr(summary_step, "summarize_md", fake)


# ------------------------------------------------------------ summary_lang_for: language rules

@pytest.mark.parametrize("detected, job_lang, expected", [
    ("ru", "de", "ru"),              # the detected language wins over the job's
    ("  RU ", None, "ru"),           # trimmed and lower-cased
    ("auto", "de", "de"),            # "auto" is not a language: the job's one
    ("multi", "fr", "fr"),           # "multi" likewise
    ("AUTO", None, "en"),            # case-insensitive, and nothing else known: en
    ("zh-hant", None, "zh-hant"),    # a region subtag is kept
    ("pt-BR", None, "pt-br"),        # ... lower-cased
    ("haw", None, "haw"),            # a 3-letter code
    ("russian", "fr", "fr"),         # a word is not a code: falls back to the job's language
    ("r", None, "en"),               # too short
    ("e1", None, "en"),              # a digit is not allowed
    ("ru-", None, "en"),             # a dangling subtag separator
    ("ß", None, "en"),               # not ASCII letters
    ("", "", "en"),                  # empty on both sides
    (None, None, "en"),              # nothing known at all
    ("ru\n", None, "ru"),            # a trailing newline is stripped
])
def test_summary_lang_for_rules(detected, job_lang, expected):
    job = plain_job(language=job_lang) if job_lang is not None else plain_job()
    assert summary_step.summary_lang_for(job, detected) == expected


def test_summary_lang_for_job_without_language_key():
    assert summary_step.summary_lang_for({}) == "en"
    assert summary_step.summary_lang_for({}, "uk") == "uk"


def test_summary_lang_for_never_returns_unknown_placeholder():
    # the placeholders are never a summary language, even when they are the only value
    for v in ("auto", "multi"):
        assert summary_step.summary_lang_for(plain_job(language=v), v) == "en"


# ------------------------------------------------------------ job_summary: outcomes

def test_job_summary_success_writes_files_and_sets_stage(tmp_path, monkeypatch):
    stub_model(monkeypatch, answer="# Итог\n\nТезис один.")
    job = plain_job()
    paths = summary_step.job_summary(job, "текст", tmp_path, "лекция 1", "лекция 1.mp3")
    assert paths and all(Path(p).is_file() for p in paths)
    assert job["stage"] == "делаю саммари: лекция 1.mp3"
    assert "summary_error" not in job


def test_job_summary_detected_none_takes_language_from_md_header(tmp_path, monkeypatch):
    record = []
    stub_model(monkeypatch, record=record)
    job = plain_job()
    summary_step.job_summary(job, "---\nlanguage: de\n---\ntext", tmp_path, "a", "a.md")
    assert record[0]["lang"] == "de"
    assert job["summary_lang"] == "de"                      # visible in GET /v1/jobs


def test_job_summary_detected_beats_md_header(tmp_path, monkeypatch):
    record = []
    stub_model(monkeypatch, record=record)
    summary_step.job_summary(plain_job(), "language: de\ntext", tmp_path, "a", "a.md", detected="ru")
    assert record[0]["lang"] == "ru"


def test_job_summary_progress_maps_into_base_and_span(tmp_path, monkeypatch):
    """Model progress 0..1 becomes job progress base..base+span; the start sets base."""
    seen_at_entry = []

    def fake(md_text, lang, should_stop=None, progress=None, **kw):
        seen_at_entry.append(job["progress"])
        progress(0.5)
        return "ok"
    monkeypatch.setattr(summary_step, "summarize_md", fake)
    job = plain_job()
    summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3", base=50, span=50)
    assert seen_at_entry == [50]
    assert job["progress"] == 75


def test_job_summary_progress_zero_span_keeps_base(tmp_path, monkeypatch):
    stub_model(monkeypatch)
    job = plain_job()
    summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3", base=0, span=0)
    assert job["progress"] == 0


def test_job_summary_empty_answer_is_error_not_exception(tmp_path, monkeypatch):
    stub_model(monkeypatch, answer="")
    job = plain_job()
    assert summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3") == []
    assert job["summary_error"] == "модель вернула пустой ответ"
    assert not any(p.is_file() for p in tmp_path.iterdir())  # nothing written


def test_job_summary_model_error_keeps_text_as_summary_error(tmp_path, monkeypatch):
    stub_model(monkeypatch, error=RuntimeError("llama-server 503"))
    job = plain_job()
    assert summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3") == []
    assert job["summary_error"] == "llama-server 503"
    assert job.get("status") == "running"                    # the job itself is not failed here


def test_job_summary_jobstopped_from_model_is_reraised(tmp_path, monkeypatch):
    stub_model(monkeypatch, error=JobStopped())
    job = plain_job()
    with pytest.raises(JobStopped):
        summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3")
    assert "summary_error" not in job


def test_job_summary_error_after_stop_becomes_jobstopped(tmp_path, monkeypatch):
    """A model error that arrives after "Stop" is a stop, not a summary error."""
    stub_model(monkeypatch, error=RuntimeError("connection reset"))
    job = plain_job(stop_requested=True)
    with pytest.raises(JobStopped) as info:
        summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3")
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "summary_error" not in job


def test_job_summary_should_stop_follows_job_flag(tmp_path, monkeypatch):
    """The callback handed to the model reads stop_requested of THIS job (live, not a copy)."""
    record = []
    stub_model(monkeypatch, record=record)
    job = plain_job()
    summary_step.job_summary(job, "t", tmp_path, "a", "a.mp3")
    should_stop = record[0]["should_stop"]
    assert should_stop() is False
    job["stop_requested"] = True
    assert should_stop() is True


def test_job_summary_write_error_is_summary_error(tmp_path, monkeypatch):
    """out_dir that is a file, not a folder: the write fails inside the step and is kept as a summary error."""
    stub_model(monkeypatch)
    blocker = tmp_path / "not_a_dir.txt"
    blocker.write_text("x", encoding="utf-8")
    job = plain_job()
    assert summary_step.job_summary(job, "t", blocker, "a", "a.mp3") == []
    assert job.get("summary_error")


def test_job_summary_cyrillic_and_spaces_in_where(tmp_path, monkeypatch):
    stub_model(monkeypatch)
    job = plain_job()
    where = "Лекция № 3 (черновик) final.mp3"
    paths = summary_step.job_summary(job, "t", tmp_path, "Лекция 3", where)
    assert paths and job["stage"] == f"делаю саммари: {where}"
