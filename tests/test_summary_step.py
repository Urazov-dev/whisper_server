"""app/jobs/summary_step.py: job_summary (language, progress, errors, stop) and summary_lang_for."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.errors.job_errors import JobStopped
from app.jobs import runners, summary_step
from helpers import DE_SEGS, META, UK_SEGS, Rec, _segs, fine_progress, llm_srv, make_job_summary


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


# ---------------------------------------------------------------- summaries through the text model


def test_job_summary_start_failure_message_reaches_job(ws, llm_srv, tmp_path):
    llm_srv.models = None
    llm_srv.start_code = 5
    job = make_job_summary(ws, tmp_path)
    summary_step.job_summary(
        job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x"
    )
    assert "код 5" in job["summary_error"]


def test_job_summary_stop_in_stream_propagates(ws, llm_srv, tmp_path):
    job = make_job_summary(ws, tmp_path)
    llm_srv.before_stream = lambda: job.__setitem__("stop_requested", True)
    with pytest.raises(ws.JobStopped):
        summary_step.job_summary(
            job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x"
        )
    assert "summary_error" not in job


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
@pytest.mark.parametrize("i, n", [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (9, 10)])
def test_job_summary_progress_stays_in_item_slice(ws, llm_srv, monkeypatch, tmp_path, i, n):
    """Share of file i of n: summary — (i*100+50)/n .. (i*100+100)/n; values stay inside it."""
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    job = Rec(make_job_summary(ws, out_dir=tmp_path))
    base, span = (i * 100 + 50) / n, 50 / n
    summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp4", base=base, span=span)
    assert job.hist[0] == int(base)
    assert all(int(base) <= p <= int(base + span) for p in job.hist), job.hist
    assert job.hist == sorted(job.hist)


@pytest.mark.usefixtures("llm_srv")
def test_job_summary_default_slice_is_second_half(ws, llm_srv, monkeypatch, tmp_path):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    job = Rec(make_job_summary(ws, out_dir=tmp_path))
    summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp3")
    assert job.hist[0] == 50 and all(50 <= p < 100 for p in job.hist)


@pytest.mark.usefixtures("llm_srv")
def test_job_summary_error_leaves_progress_at_slice_start(ws, llm_srv, tmp_path):
    llm_srv.chat_code = 500
    job = Rec(make_job_summary(ws, out_dir=tmp_path))
    assert summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp3") == []
    assert job["summary_error"]
    assert job.hist == [50]  # an error does not move the bar back and does not set 100


@pytest.mark.usefixtures("llm_srv")
def test_summary_lang_for_ignores_explicit_summary_lang_field(ws):
    assert ws.summary_lang_for({"language": "auto", "summary_lang": "ru"}, None) == "en"


@pytest.mark.usefixtures("llm_srv")
def test_job_summary_explicit_ru_but_detected_en_writes_english(ws, llm_srv, tmp_path):
    """The language set at launch does not decide: English was recorded — the summary is in English."""
    job = Rec(make_job_summary(ws, out_dir=tmp_path, lang="ru"))
    summary_step.job_summary(job, "Hello world", tmp_path, "lec", "lec.mp3", detected="en")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in English" in sys_msg


@pytest.mark.usefixtures("llm_srv")
def test_invalid_detected_code_gives_english_prompt_without_iso_hint(ws, llm_srv, tmp_path):
    job = Rec(make_job_summary(ws, out_dir=tmp_path, lang="auto"))
    summary_step.job_summary(job, "Hello", tmp_path, "lec", "lec.mp3", detected="x'}]; drop")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in English" in sys_msg and "ISO code" not in sys_msg
    assert job["summary_lang"] == "en"


@pytest.mark.usefixtures("llm_srv")
def test_frontmatter_without_language_falls_back_to_en(ws, llm_srv, tmp_path):
    job = Rec(make_job_summary(ws, out_dir=tmp_path, lang="auto"))
    summary_step.job_summary(job, "---\nsource: x\n---\ntext", tmp_path, "lec", "lec.mp3")
    assert job["summary_lang"] == "en"


@pytest.mark.usefixtures("llm_srv")
def test_frontmatter_language_is_the_real_language_not_script_bucket(ws):
    meta = {"model": "large-v3", "task": "transcribe", "source": "lec.mp3"}
    de = ws.render_md(DE_SEGS, SimpleNamespace(duration=4.0, language="de"), meta)
    uk = ws.render_md(UK_SEGS, SimpleNamespace(duration=4.0, language="uk"), meta)
    assert "\nlanguage: de\n" in de
    assert "\nlanguage: uk\n" in uk


# ---------------------------------------------------------------- summary step


@pytest.mark.parametrize(
    "detected, job_lang, expected",
    [
        ("ru", "de", "ru"),  # the detected language wins over the job's
        ("  RU ", None, "ru"),  # trimmed and lower-cased
        ("auto", "de", "de"),  # "auto" is not a language: the job's one
        ("multi", "fr", "fr"),  # "multi" likewise
        ("AUTO", None, "en"),  # case-insensitive, and nothing else known: en
        ("zh-hant", None, "zh-hant"),  # a region subtag is kept
        ("pt-BR", None, "pt-br"),  # ... lower-cased
        ("haw", None, "haw"),  # a 3-letter code
        ("russian", "fr", "fr"),  # a word is not a code: falls back to the job's language
        ("r", None, "en"),  # too short
        ("e1", None, "en"),  # a digit is not allowed
        ("ru-", None, "en"),  # a dangling subtag separator
        ("ß", None, "en"),  # not ASCII letters
        ("", "", "en"),  # empty on both sides
        (None, None, "en"),  # nothing known at all
        ("ru\n", None, "ru"),  # a trailing newline is stripped
    ],
)
def test_summary_lang_for_rules(detected, job_lang, expected):
    job = plain_job(language=job_lang) if job_lang is not None else plain_job()
    assert summary_step.summary_lang_for(job, detected) == expected


def test_summary_lang_for_job_without_language_key():
    assert summary_step.summary_lang_for({}) == "en"
    assert summary_step.summary_lang_for({}, "uk") == "uk"


@pytest.mark.parametrize(
    "target, detected, job_lang, expected",
    [
        ("ru", "de", "fr", "ru"),  # the asked language wins over the detected one and the job's
        ("en", "ru", None, "en"),
        ("auto", "de", None, "de"),  # "auto" keeps the old rule
        ("junk", "ru", None, "ru"),  # anything not ru / en is "auto"
        (None, "de", "fr", "de"),  # no field at all (job saved before the change): the old rule
    ],
)
def test_summary_lang_for_asked_target(target, detected, job_lang, expected):
    job = plain_job(language=job_lang)
    if target is not None:
        job["summary_target"] = target
    assert summary_step.summary_lang_for(job, detected) == expected


def test_summary_lang_for_never_returns_unknown_placeholder():
    # the placeholders are never a summary language, even when they are the only value
    for v in ("auto", "multi"):
        assert summary_step.summary_lang_for(plain_job(language=v), v) == "en"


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
    assert job["summary_lang"] == "de"  # visible in GET /v1/jobs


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
    assert job.get("status") == "running"  # the job itself is not failed here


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


@pytest.mark.parametrize("loaded", [True, False], ids=["whisper-loaded", "not-loaded"])
def test_whisper_is_unloaded_before_the_summary_only_if_loaded(monkeypatch, tmp_path, loaded):
    # Risk: the text model is loaded next to Whisper and does not fit on the GPU.
    events = []
    manager = SimpleNamespace(status=lambda: {"large-v3": {"loaded": loaded}}, unload=lambda: events.append("unload"))
    monkeypatch.setattr(summary_step.models, "manager", manager)
    monkeypatch.setattr(summary_step, "summarize_md", lambda *a, **kw: events.append("summary") or "Тезисы")
    monkeypatch.setattr(summary_step, "write_summary", lambda *a: [])
    summary_step.job_summary(plain_job(), "# t", tmp_path, "t", "t.mp3")
    assert events == (["unload", "summary"] if loaded else ["summary"])
