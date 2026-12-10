"""Summary progress (transcription 0–50, summary 50–100), summary language from the recognised speech,
"Run again" for a finished job and the ↻ button on the page.

Offline: llama-server is the fake from test_summary.py, Whisper, yt-dlp and network are stubs. The queue is replaced
with an own one so the background worker does not take jobs the test runs itself."""
import json
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.transcription import models as models_mod

import app.summary.llm as llm_mod
import app.summary.summarize as summ
from app import config
from app.transcription import audio as audio_mod
from app.jobs import store
from app.jobs import summary_step
from app.transcription import transcribe as transcribe_mod
from app.jobs import worker as worker_mod
from test_summary import (  # summary fixtures and helpers (same module, same fakes)
    FakeManager, ORIG_RUN_LOCAL, ORIG_RUN_URL, asgi_call, fake_transcribe, llm_srv, local_env, make_job,  # noqa: F401
    needs_node, put_job, real_runners, run_page, stop_when_chatting, url_env, url_items, _segs, JOB_OK,
)

pytestmark = pytest.mark.usefixtures("llm_srv")  # llm_srv — the fake llama-server, so no check goes to the network


class Rec(dict):
    """A job that records every progress value (job.__setitem__ and obj[...] = ...)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hist = []

    def __setitem__(self, k, v):
        if k == "progress":
            self.hist.append(v)
        super().__setitem__(k, v)


def fine_progress(ws, monkeypatch, expected=100):
    """One "batch" of tokens gives a visible bar step: 20 chunks = 0.2 with 100 tokens expected."""
    monkeypatch.setattr(llm_mod, "SUMMARY_EXPECTED_TOKENS", expected)


def scripted_transcribe(ws, monkeypatch, calls, segs=None, language="ru", steps=(0, 100)):
    """transcribe_audio stub: reports progress steps and segments segs (Russian by default)."""
    def fake(audio, model_name, language_=None, task="transcribe", prompt=None, vad_filter=True,
             progress=None, label="", hotwords=None, batched=False, should_stop=None, **kw):
        calls.append(label)
        for p in steps:
            if progress:
                progress(p)
        return (segs if segs is not None else _segs()), SimpleNamespace(duration=4.0, language=language)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake)


def local_job(ws, tmp, **kw):
    """A local file job that run_local_job runs (no queue: Rec, to see progress)."""
    audio = tmp / "lec.mp3"
    if not audio.exists():
        audio.write_bytes(b"x")
    base = dict(id="lp" + tmp.name[-4:], kind="local", status="queued", path=str(audio),
                output_dir=str(tmp / "out"), formats=["md"], model="large-v3", language="ru", task="transcribe",
                prompt=None, prompt_source=None, hotwords=None, hotwords_source=None, vad_filter=True,
                overwrite=False, batched=False, summary=True, summary_lang="en", summary_outputs=[],
                outputs=[], errors=[], stage="", started=None, finished=None, error=None, interrupts=0,
                reruns=0, resumed=0, progress=0, source="local", items_done=0)
    base.update(kw)
    return Rec(base)


def url_job_rec(ws, monkeypatch, url="https://example.com/pl", **kw):
    """A link job created as at launch (enqueue_url_job), but without the queue; returns Rec."""
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    job, _ = ws.enqueue_url_job(url, "large-v3", ["md"], "ru", "transcribe", None, None, True, False,
                                summary=True, summary_lang="en")
    rec = Rec(job)
    rec.update(kw)
    return rec


# ============================================================ 1. progress: building blocks

def test_chat_reports_every_20_pieces_capped_at_095(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch, expected=100)
    llm_srv.reply = ["w"] * 200
    seen = []
    llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=seen.append)
    assert len(seen) == 10                       # every 20 chunks
    assert seen[:4] == pytest.approx([0.2, 0.4, 0.6, 0.8])
    assert seen[-1] == 0.95 and max(seen) <= 0.95  # the bar does not reach 100 without an answer
    assert seen == sorted(seen)


def test_chat_no_progress_call_before_20_pieces(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 19
    seen = []
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=seen.append) == "w" * 19
    assert seen == []


def test_chat_without_progress_callback_still_answers(ws, llm_srv):
    llm_srv.reply = ["w"] * 50
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "w" * 50


def test_chat_progress_callback_exception_is_not_swallowed_silently(ws, llm_srv, monkeypatch):
    """The progress callback is part of the stream: its error must not silently eat the model's answer."""
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 40

    def boom(f):
        raise ValueError("progress boom")
    with pytest.raises(ValueError, match="progress boom"):
        llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=boom)
    assert llm_mod.llm.active == 0  # the busy counter went back


def test_summarize_single_part_progress_monotonic_in_unit_range(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    seen = []
    ws.summarize_md("короткий текст", "ru", progress=seen.append)
    assert seen and seen == sorted(seen)
    assert all(0 < f <= 0.95 for f in seen)


def test_summarize_multi_part_progress_spreads_over_calls_monotonic(ws, llm_srv, monkeypatch):
    """3 parts + merge = 4 requests; each request gets a quarter, no jumps back."""
    fine_progress(ws, monkeypatch)
    monkeypatch.setattr(summ, "SUMMARY_CHUNK_CHARS", 4000)
    llm_srv.reply = ["w"] * 60
    para = "а" * 3000
    seen = []
    ws.summarize_md(f"{para}\n\n{para}\n\n{para}", "ru", progress=seen.append)
    assert len(llm_srv.requests) == 4
    assert len(seen) == 4 * 3                      # 3 reports per request (20, 40, 60 chunks)
    assert seen == sorted(seen)                    # monotonic across request boundaries
    assert all(0 < f < 1 for f in seen)
    assert seen[-1] > 0.75                         # the last request (merge) — the top quarter


def test_summarize_without_progress_callback_unchanged(ws, llm_srv):
    llm_srv.reply = ["Тезисы", " готовы"]
    assert ws.summarize_md("текст", "ru") == "Тезисы готовы"


@pytest.mark.parametrize("i, n", [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (9, 10)])
def test_job_summary_progress_stays_in_item_slice(ws, llm_srv, monkeypatch, tmp_path, i, n):
    """Share of file i of n: summary — (i*100+50)/n .. (i*100+100)/n; values stay inside it."""
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    job = Rec(make_job(ws, out_dir=tmp_path))
    base, span = (i * 100 + 50) / n, 50 / n
    summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp4", base=base, span=span)
    assert job.hist[0] == int(base)
    assert all(int(base) <= p <= int(base + span) for p in job.hist), job.hist
    assert job.hist == sorted(job.hist)


def test_job_summary_default_slice_is_second_half(ws, llm_srv, monkeypatch, tmp_path):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    job = Rec(make_job(ws, out_dir=tmp_path))
    summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp3")
    assert job.hist[0] == 50 and all(50 <= p < 100 for p in job.hist)


def test_job_summary_error_leaves_progress_at_slice_start(ws, llm_srv, tmp_path):
    llm_srv.chat_code = 500
    job = Rec(make_job(ws, out_dir=tmp_path))
    assert summary_step.job_summary(job, "текст", tmp_path, "lec", "lec.mp3") == []
    assert job["summary_error"]
    assert job.hist == [50]  # an error does not move the bar back and does not set 100


# ============================================================ 2. progress: whole jobs

def test_local_job_progress_transcribe_half_then_summary_half(ws, llm_srv, monkeypatch, tmp_path):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 60
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, steps=(0, 50, 100))
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path)
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done" and job["progress"] == 100
    assert job.hist == sorted(job.hist)                        # monotonic
    assert job.hist[:3] == [0, 25, 50]                         # transcription: p//2
    assert all(p <= 50 for p in job.hist[:3])
    assert all(50 <= p < 100 for p in job.hist[3:]), job.hist  # summary — the second half
    assert any(p > 50 for p in job.hist[3:])                   # and the bar grows during the answer


def test_local_job_without_summary_progress_is_untouched(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, steps=(0, 50, 100))
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path, summary=False)
    ORIG_RUN_LOCAL(job)
    assert job.hist[:3] == [0, 50, 100]                        # without a summary — as before, the full scale
    assert llm_srv.requests == []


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
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path, transcript_done={"outputs": [str(md)], "stem": "lec",
                                                   "info": {"language": "ru", "languages": {"ru": 1.0},
                                                            "duration": 4.0}})
    ORIG_RUN_LOCAL(job)
    assert calls == []                                          # transcription did not run
    assert job.hist[0] == 50 and job.hist == sorted(job.hist)
    assert job["status"] == "done" and job["progress"] == 100


def test_url_multi_item_summary_progress_slices_per_item(ws, url_env, monkeypatch):
    """A playlist of 2 files (a batch): both are transcribed first (0..50), then the summaries (50..100)."""
    fine_progress(ws, monkeypatch)
    url_env.llm.reply = ["w"] * 60
    url_env.items = url_items("a.mp4", "b.mp4")
    rec = url_job_rec(ws, monkeypatch)
    ORIG_RUN_URL(rec)
    assert rec["status"] == "done", rec.get("error")
    h = rec.hist
    assert h == sorted(h)                                       # monotonic all the way
    assert all(p < 100 for p in h)                              # 100 — only when the job is finished
    # transcription: file 0 (fake sends 50) → 12, file 1 → 37; summary: file 0 — 50..75, file 1 — 75..100
    assert h[0] == 12 and 37 in h and 50 in h and 75 in h
    assert max(h[: h.index(50)]) < 50                           # while transcription runs — less than half


def test_url_single_summary_only_rerun_after_stop_starts_at_50(ws, url_env, monkeypatch, wait_for):
    """A single link: a stop during the summary → "Run again" only makes the summary, the bar from 50."""
    seen = []
    real_js = summary_step.job_summary

    def spy(job, *a, **kw):
        seen.append(kw.get("base"))
        return real_js(job, *a, **kw)
    monkeypatch.setattr(summary_step, "job_summary", spy)
    url_env.items = url_items("lec.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    url_env.llm.before_stream = None
    seen.clear()
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"))
    assert job["status"] == "done", job.get("error")
    assert seen == [50.0]                                       # one summary, starting at half


# ============================================================ 3. summary language

@pytest.mark.parametrize("job_lang, detected, expected", [
    ("ru", "de", "de"),         # the recognised language beats the requested one
    ("en", "RU", "ru"),         # case does not matter
    ("en", "fr", "fr"),
    ("ru", None, "ru"),         # no recognised language (finishing after a failure) — the job language
    ("auto", None, "en"),       # "auto" without a recognised one — English
    ("multi", None, "en"),
    (None, None, "en"),
    ("fr", "auto", "fr"),       # the internal value detected is skipped
    ("AUTO", "", "en"),
])
def test_summary_lang_for_priority(ws, job_lang, detected, expected):
    assert ws.summary_lang_for({"language": job_lang}, detected) == expected


def test_summary_lang_for_ignores_explicit_summary_lang_field(ws):
    assert ws.summary_lang_for({"language": "auto", "summary_lang": "ru"}, None) == "en"


@pytest.mark.parametrize("lang", ["de", "fr", "zh", "he"])
def test_summarize_other_language_asks_model_for_that_language(ws, llm_srv, lang):
    ws.summarize_md("text", lang)
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert f"(ISO code '{lang}')" in sys_msg
    assert "You write thesis-style summaries" in sys_msg       # the prompt set — English


def test_summarize_russian_has_no_iso_hint(ws, llm_srv):
    ws.summarize_md("text", "ru")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "ISO code" not in sys_msg and "по-русски" in sys_msg


def test_job_summary_detected_de_asks_for_de(ws, llm_srv, tmp_path):
    job = Rec(make_job(ws, out_dir=tmp_path, lang="en"))
    summary_step.job_summary(job, "Guten Tag", tmp_path, "lec", "lec.mp3", detected="de")
    assert "(ISO code 'de')" in llm_srv.requests[-1][1]["messages"][0]["content"]


def test_job_summary_explicit_ru_but_detected_en_writes_english(ws, llm_srv, tmp_path):
    """The language set at launch does not decide: English was recorded — the summary is in English."""
    job = Rec(make_job(ws, out_dir=tmp_path, lang="ru"))
    summary_step.job_summary(job, "Hello world", tmp_path, "lec", "lec.mp3", detected="en")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in English" in sys_msg


def test_job_summary_missing_detection_uses_job_language(ws, llm_srv, tmp_path):
    job = Rec(make_job(ws, out_dir=tmp_path, lang="ru", language="ru"))
    summary_step.job_summary(job, "Привет", tmp_path, "lec", "lec.mp3", detected=None)
    assert "конспект всегда пиши по-русски" in llm_srv.requests[-1][1]["messages"][0]["content"]


def test_local_summary_language_follows_detected_not_page(ws, llm_srv, monkeypatch, tmp_path):
    """A Russian recording with en requested: the summary is in Russian (detected from the text)."""
    calls = []
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    scripted_transcribe(ws, monkeypatch, calls, language="ru")
    job = local_job(ws, tmp_path, language="en", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert "конспект всегда пиши по-русски" in llm_srv.requests[-1][1]["messages"][0]["content"]


def test_url_summary_language_follows_detected(ws, url_env):
    """Link: language "auto", Russian speech — the summary is in Russian."""
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "конспект всегда пиши по-русски" in url_env.llm.requests[-1][1]["messages"][0]["content"]


@pytest.mark.parametrize("lang", ["en", "ru", "fr", "auto", None])
def test_url_endpoint_summary_lang_field_accepted_and_ignored(ws, monkeypatch, lang):
    """The summary_lang field is still accepted (old clients) but does not affect the summary language."""
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    body = {"url": "https://example.com/v/1", "summary": True}
    if lang is not None:
        body["summary_lang"] = lang
    r = asgi_call(ws, "POST", "/v1/url/transcribe", json_body=body)
    assert r["status"] == 200, r["body"]


@pytest.mark.parametrize("lang", ["fr", "auto"])
def test_local_endpoint_summary_lang_field_accepted(ws, monkeypatch, tmp_path, lang):
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x")
    r = asgi_call(ws, "POST", "/v1/local/transcribe",
                  json_body={"path": str(f), "summary": True, "summary_lang": lang})
    assert r["status"] == 200, r["body"]


def test_local_summary_german_latin_transcript_asks_for_german(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    de = [SimpleNamespace(start=0.0, end=2.0, text="Guten Tag und willkommen zur Vorlesung"),
          SimpleNamespace(start=2.0, end=4.0, text="Heute sprechen wir über Geschichte")]
    scripted_transcribe(ws, monkeypatch, calls, segs=de, language="de")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path, language="auto")
    ORIG_RUN_LOCAL(job)
    assert "(ISO code 'de')" in llm_srv.requests[-1][1]["messages"][0]["content"]


# ============================================================ 4. "Run again" for a finished job

def _state(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    return q


def _done_with_leftovers(ws, tmp_path, **kw):
    md = tmp_path / "out" / "lec.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("old", encoding="utf-8")
    base = dict(id="dn1", status="done", started="2026-12-01T10:00:00", resumed=1, progress=100,
                outputs=[str(md)], summary_outputs=[str(md)], planned_outputs=[str(md)], errors=["x"],
                items_done=3, summary_error="old error", output_dir=str(md.parent),
                transcript_done={"outputs": [str(md)], "stem": "lec", "info": {}},
                resume={"done": ["k"]}, reruns=0, error=None, finished="2026-12-01T10:05:00")
    base.update(kw)
    return put_job(ws, **base)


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


def test_rerun_done_persists_queued_state_to_disk(ws, monkeypatch, tmp_path):
    _state(ws, monkeypatch, tmp_path)
    _done_with_leftovers(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 200
    saved = json.loads((tmp_path / "st.json").read_text(encoding="utf-8"))
    rows = saved["jobs"] if isinstance(saved, dict) else saved
    row = next(j for j in rows if j["id"] == "dn1")
    assert row["status"] == "queued" and "transcript_done" not in row and "resume" not in row


def test_rerun_done_twice_counts_reruns_and_queues_once_each(ws, monkeypatch, tmp_path):
    q = _state(ws, monkeypatch, tmp_path)
    job = _done_with_leftovers(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 200
    assert asgi_call(ws, "POST", "/v1/jobs/dn1/rerun")["status"] == 409  # already queued
    assert job["reruns"] == 1 and q.qsize() == 1


@pytest.mark.parametrize("status", ["queued", "running"])
def test_rerun_queued_or_running_still_409(ws, monkeypatch, tmp_path, status):
    q = _state(ws, monkeypatch, tmp_path)
    _done_with_leftovers(ws, tmp_path, id="dn2", status=status)
    assert asgi_call(ws, "POST", "/v1/jobs/dn2/rerun")["status"] == 409
    assert q.empty()


def _finish_url(ws, url_env, wait_for, job):
    wait_for(lambda: job["status"] in ("done", "error", "stopped"))
    assert job["status"] == "done", job.get("error")


def _settled(job, *gone):
    """The run finished successfully and the previous result was deleted: replaces is cleared at the start of the deletion, so
    also wait for the files/folders that must disappear (gone) to be absent."""
    return (job["status"] == "done" and "replaces" not in job
            and all(not Path(p).exists() for p in gone))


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
    base = dict(id="ld1", kind="local", path=str(audio), status="done", summary=False, formats=["md"],
                output_dir=str(md.parent), outputs=[str(md)], started="2026-12-01T10:00:00", resumed=0,
                progress=100, language="ru", task="transcribe", model="large-v3", prompt=None,
                prompt_source=None, hotwords=None, hotwords_source=None, vad_filter=True, overwrite=False,
                batched=False, source="local", items_done=0, interrupts=0, reruns=0, error=None,
                summary_outputs=[], errors=[])
    base.update(kw)
    return md, put_job(ws, **base)


def _stopping_transcribe(ws, job):
    def stop(*a, **kw):
        job["stop_requested"] = True  # like "Stop" during transcription
        raise ws.JobStopped()
    return stop


def test_rerun_done_local_retranscribes_no_crash_resume_shortcut(ws, real_runners, llm_srv, monkeypatch,
                                                                tmp_path, wait_for):
    """A finished local job: transcribes the file again (does not take the "failure between write and mark" path,
    even though the files are newer than started). During the run the previous .md is in place; after success it is replaced."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: None)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    calls = []
    scripted_transcribe(ws, monkeypatch, calls)
    md, job = _done_local(ws, tmp_path, resumed=1)
    seen = _spy_old(ws, monkeypatch, [md])
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job, md) and job["reruns"] == 1)
    assert len(calls) == 1 and seen == [[True]]                 # transcribed again, the old file was in place
    assert not md.exists()                                      # after success the previous result is deleted
    assert len(job["outputs"]) == 1 and Path(job["outputs"][0]).is_file()
    assert "lec_" in Path(job["outputs"][0]).name               # the new one has a suffix while the old one existed


def test_rerun_done_url_single_retranscribes_and_keeps_old_files(ws, url_env, wait_for, monkeypatch):
    """A finished single link: the second run starts over; the old .md stays until success, then is replaced."""
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=False)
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


def test_rerun_done_multi_url_does_not_overwrite_previous_files(ws, url_env, wait_for, monkeypatch):
    """A playlist: the second run writes into a new folder and a new zip; the previous folder and zip live until success."""
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/pl", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=False)
    _finish_url(ws, url_env, wait_for, job)
    old_dir, old_zip = Path(job["output_dir"]), Path(job["outputs"][0])
    old = sorted(old_dir.glob("*.md"))                       # transcripts of the folder items
    assert [p.name for p in old] == ["a.md", "b.md"] and old_zip.is_file()
    for p in old:
        p.write_text("PREVIOUS RUN", encoding="utf-8")        # distinguishable from the new result
    seen = _spy_old(ws, monkeypatch, old + [old_zip])
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: _settled(job, old_dir, old_zip) and job["reruns"] == 1)
    assert seen == [[True, True, True]] * 2                  # both items transcribed while the old result is alive
    assert not old_dir.exists() and not old_zip.exists()     # after success: the old folder and zip are deleted
    new_dir, new_zip = Path(job["output_dir"]), Path(job["outputs"][0])
    assert new_dir != old_dir and new_dir.is_dir() and new_zip.is_file() and new_zip != old_zip
    assert sorted(p.name for p in new_dir.glob("*.md")) == ["a.md", "b.md"]


@pytest.mark.parametrize("how, status", [("stop", "stopped"), ("error", "error")])
def test_rerun_done_stopped_or_failed_keeps_old_file_and_record(ws, local_env, monkeypatch, tmp_path, wait_for,
                                                               how, status):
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


def test_rerun_after_stop_then_success_removes_original(ws, local_env, monkeypatch, tmp_path, wait_for):
    """A rerun was stopped, then "Run again" finished it: the ORIGINAL result is deleted,
    not the intermediate one (the replaces record is not overwritten on a stop)."""
    md, job = _done_local(ws, tmp_path)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", _stopping_transcribe(ws, job))
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: job["status"] == "stopped" and job["reruns"] == 1)
    assert md.is_file()
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200   # from "stopped" — allowed
    wait_for(lambda: _settled(job, md) and job["reruns"] == 2)
    assert not md.exists()
    assert [Path(p).is_file() for p in job["outputs"]] == [True]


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


def test_rerun_overwrite_local_rewrites_same_file_and_keeps_it(ws, local_env, monkeypatch, tmp_path, wait_for):
    """overwrite=True: the new result is written over the same name; the file is not deleted as "previous"."""
    md, job = _done_local(ws, tmp_path, overwrite=True)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(job) and job["reruns"] == 1)
    assert md.is_file() and "Привет" in md.read_text(encoding="utf-8")
    assert sorted(p.name for p in md.parent.iterdir()) == ["lec.md"]
    assert job["outputs"] == [str(md)]


def test_replaces_record_hidden_from_api_but_kept_internally(ws, monkeypatch, tmp_path):
    _state(ws, monkeypatch, tmp_path)
    md, job = _done_local(ws, tmp_path)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    body = asgi_call(ws, "GET", "/v1/jobs/ld1")["json"]
    assert "replaces" not in body and body["status"] == "queued"
    rows = asgi_call(ws, "GET", "/v1/jobs")["json"]
    assert rows and all("replaces" not in r for r in rows)
    assert job["replaces"]["files"] == [str(md)]               # kept inside for the worker
    assert "replaces" not in ws.public(job)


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
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    wait_for(lambda: _settled(restored, md) and restored["reruns"] == 2)
    assert not md.exists()


def test_rerun_done_local_restart_mid_rerun_is_not_faked_done(ws, real_runners, llm_srv, monkeypatch, tmp_path):
    """The service crashed during "Run again" of a finished local job. After a restart the job
    is restored as interrupted, but the previous file (written after the old started) must not
    pass for a finished run: transcription starts over."""
    q = queue.Queue()
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: None)
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    calls = []
    scripted_transcribe(ws, monkeypatch, calls)
    md, job = _done_local(ws, tmp_path, resumed=0)
    assert asgi_call(ws, "POST", "/v1/jobs/ld1/rerun")["status"] == 200
    # the state the worker wrote when the run started
    saved = dict(job, status="running")
    Path(config.STATE_FILE).write_text(json.dumps({"version": 1, "jobs": [saved]}, ensure_ascii=False),
                                   encoding="utf-8")
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["ld1"]
    assert restored.get("resumed") == 1
    ORIG_RUN_LOCAL(restored)
    assert len(calls) == 1
    assert restored["status"] == "done"


# ============================================================ 4b. drop_replaced: errors and edges


def test_drop_replaced_tolerates_missing_files_and_keeps_current_dir(ws, tmp_path):
    cur = tmp_path / "cur"
    cur.mkdir()
    keep = cur / "lec.md"
    keep.write_text("new", encoding="utf-8")
    job = {"id": "u1", "outputs": [str(keep)], "output_dir": str(cur),
           "replaces": {"files": [str(tmp_path / "gone.md"), str(keep)], "dir": str(cur)}}
    ws.drop_replaced(job)                                       # neither an error nor deletion of the new one
    assert keep.read_text(encoding="utf-8") == "new" and cur.is_dir() and "replaces" not in job


def test_drop_replaced_without_record_is_noop(ws, tmp_path):
    f = tmp_path / "x.md"
    f.write_text("x", encoding="utf-8")
    job = {"id": "u2", "outputs": [str(f)], "output_dir": str(tmp_path)}
    ws.drop_replaced(job)
    assert f.is_file()


def _cyr_segs(text):
    return [SimpleNamespace(start=0.0, end=2.0, text=text), SimpleNamespace(start=2.0, end=4.0, text=text)]


UK_SEGS = _cyr_segs("Сьогодні ми говоримо про історію України і її культуру")
DE_SEGS = [SimpleNamespace(start=0.0, end=2.0, text="Guten Tag und willkommen zur Vorlesung"),
           SimpleNamespace(start=2.0, end=4.0, text="Heute sprechen wir über Geschichte")]


def test_main_language_cyrillic_other_than_ru_keeps_whisper_code(ws):
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="uk")) == "uk"
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="bg")) == "bg"
    assert ws.main_language(UK_SEGS, SimpleNamespace(language="ru")) == "ru"
    assert ws.main_language(DE_SEGS, SimpleNamespace(language="de")) == "de"
    assert ws.main_language([], SimpleNamespace(language="fr")) == "fr"


def test_local_ukrainian_summary_asks_for_uk_and_records_it(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, segs=UK_SEGS, language="uk")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path, language="auto", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert job["status"] == "done", job.get("error")
    assert "(ISO code 'uk')" in llm_srv.requests[-1][1]["messages"][0]["content"]
    assert job["summary_lang"] == "uk"


@pytest.mark.parametrize("job_lang, detected, expected", [
    ("auto", "bad code!", "en"),
    ("auto", "<script>", "en"),
    ("zz9", None, "en"),
    ("english", None, "en"),
    ("", "", "en"),
    ("auto", "abcdefghi", "en"),
    ("ru", "x'); DROP", "ru"),                                   # a broken code is skipped — the job language
])
def test_summary_lang_invalid_codes_never_reach_prompt(ws, job_lang, detected, expected):
    assert ws.summary_lang_for({"language": job_lang}, detected) == expected


def test_invalid_detected_code_gives_english_prompt_without_iso_hint(ws, llm_srv, tmp_path):
    job = Rec(make_job(ws, out_dir=tmp_path, lang="auto"))
    summary_step.job_summary(job, "Hello", tmp_path, "lec", "lec.mp3", detected="x'}]; drop")
    sys_msg = llm_srv.requests[-1][1]["messages"][0]["content"]
    assert "always write the summary in English" in sys_msg and "ISO code" not in sys_msg
    assert job["summary_lang"] == "en"


def test_job_summary_reads_language_from_md_frontmatter_when_undetected(ws, llm_srv, tmp_path):
    md_text = "---\nsource: lec.mp3\nlanguage: de\n---\n\n**[00:00:01]** Guten Tag"
    job = Rec(make_job(ws, out_dir=tmp_path, lang="auto"))
    summary_step.job_summary(job, md_text, tmp_path, "lec", "lec.mp3")
    assert "(ISO code 'de')" in llm_srv.requests[-1][1]["messages"][0]["content"]
    assert job["summary_lang"] == "de"


def test_frontmatter_without_language_falls_back_to_en(ws, llm_srv, tmp_path):
    job = Rec(make_job(ws, out_dir=tmp_path, lang="auto"))
    summary_step.job_summary(job, "---\nsource: x\n---\ntext", tmp_path, "lec", "lec.mp3")
    assert job["summary_lang"] == "en"


def test_frontmatter_language_is_the_real_language_not_script_bucket(ws):
    meta = {"model": "large-v3", "task": "transcribe", "source": "lec.mp3"}
    de = ws.render_md(DE_SEGS, SimpleNamespace(duration=4.0, language="de"), meta)
    uk = ws.render_md(UK_SEGS, SimpleNamespace(duration=4.0, language="uk"), meta)
    assert "\nlanguage: de\n" in de
    assert "\nlanguage: uk\n" in uk


def test_local_german_job_records_summary_lang_de(ws, llm_srv, monkeypatch, tmp_path):
    calls = []
    scripted_transcribe(ws, monkeypatch, calls, segs=DE_SEGS, language="de")
    monkeypatch.setattr(audio_mod, "load_audio", lambda p: None)
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "st.json"))
    monkeypatch.setattr(models_mod, "manager", FakeManager())
    job = local_job(ws, tmp_path, language="auto", summary_lang="en")
    ORIG_RUN_LOCAL(job)
    assert job["summary_lang"] == "de"


def test_url_german_job_records_summary_lang_de(ws, url_env, monkeypatch):
    url_env.items = url_items("lec.mp4")
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_lang(DE_SEGS, "de"))
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=True)
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == "de"
    assert "(ISO code 'de')" in url_env.llm.requests[-1][1]["messages"][0]["content"]


def fake_transcribe_lang(segs, language):
    def fake(audio, model_name, language_=None, task="transcribe", prompt=None, vad_filter=True,
             progress=None, label="", hotwords=None, batched=False, should_stop=None, **kw):
        if progress:
            progress(50)
        return segs, SimpleNamespace(duration=4.0, language=language)
    return fake


def test_rerun_done_url_resets_progress_to_zero(ws, url_env, monkeypatch):
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    put_job(ws, id="ur1", kind="url", path="https://example.com/v/1", status="done", progress=100,
            output_dir=None, items_total=1, items_done=1, summary=False, reruns=0, resume=None,
            transcript_done=None, planned_outputs=None, resumed=0)
    assert asgi_call(ws, "POST", "/v1/jobs/ur1/rerun")["status"] == 200
    assert ws.JOBS["ur1"]["status"] == "queued"
    assert ws.JOBS["ur1"]["progress"] == 0


# ============================================================ 5. the ↻ button on the page

@needs_node
@pytest.mark.parametrize("status, again, sym", [
    ("done", True, "↻"),
    ("stopped", True, "▶"),
    ("error", True, "▶"),
    ("queued", False, None),
    ("running", False, None),
])
def test_page_again_button_only_for_wanted_statuses(ws, status, again, sym):
    row = dict(json.loads(json.dumps(JOB_OK)), id="x1", status=status)
    html = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    if sym:  # the "run again" button with the right icon (▶ for stopped/error, ↻ for done)
        assert html.count(f"onclick=\"jobAct('x1','rerun')\">{sym}</button>") == 1
        assert html.count("jobAct('x1','rerun')") == 1
        assert ("↻" in html) == (sym == "↻")
    else:
        assert "jobAct('x1','rerun')" not in html and "↻" not in html
    assert "delJob('x1'," in html    # ✕ stays for all statuses (the running flag is a separate argument)


@needs_node
def test_page_done_again_title_is_per_language(ws):
    row = dict(JOB_OK, id="x2", status="done")
    en = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    ru = json.loads(run_page(ws, jobs=[row], storage={"whisperLang": "ru"},
                             expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    assert "Run again from scratch" in en and "Перезапустить заново" in ru
    assert "Перезапустить заново" not in en and "Run again from scratch" not in ru


@needs_node
def test_page_done_url_playlist_also_gets_again_button(ws):
    row = dict(JOB_OK, id="x3", status="done", kind="url", items_total=5)
    html = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    assert html.count("↻") == 1 and "jobAct('x3','rerun')" in html


def test_rerun_done_multi_url_stopped_midway_keeps_old_folder_until_success(ws, url_env, wait_for, monkeypatch):
    """A playlist: a rerun stopped at the second file — the previous folder and zip are intact; the next successful
    rerun (the same new directory) deletes exactly the previous folder and zip."""
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/pl", "large-v3", ["md"], None, "transcribe", None,
                                 None, True, False, summary=False)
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
    assert old_dir.is_dir() and old_zip.is_file()               # the stop did not touch the previous result
    assert job["replaces"]["files"] == [str(old_zip)] and job["replaces"]["dir"] == str(old_dir)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", real)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: _settled(job, old_dir, old_zip) and job["reruns"] == 2)
    new_zip = Path(job["outputs"][0])
    assert new_zip.is_file() and new_zip != old_zip and Path(job["output_dir"]) != old_dir
