"""app/jobs/url_job.py: link jobs — playlists, retries, resume into the same folder, summaries, zip."""

import contextlib
import queue
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import app.summary.llm as llm_mod
import app.summary.summarize as summ
from app import config
from app.errors.job_errors import JobStopped, YtBlocked
from app.jobs import retries, runners, store, summary_step, url_job, worker as worker_mod
from app.jobs.url_job import _item_key, _UrlRun
from app.sources import download as src_download
from app.transcription import transcribe as transcribe_mod
from helpers import (
    _WS,
    AUDIO,
    DE_SEGS,
    ITEM as ITEM_stop_download,
    ORIG_RUN_URL,
    REAL_RUN_URL,
    Crash,
    Rec,
    TimeStub,
    _idle_worker,
    _isolate,
    _real_runners,
    _wait_status,
    _ws_module,
    asgi_call,
    drain,
    fake_transcribe,
    fake_transcribe_summary,
    fine_progress,
    isolated,
    llm_srv,
    make_job_summary,
    make_url_job,
    put_job,
    put_job_youtube_block,
    real_runners,
    record_calls,
    replace_summary,
    rerun,
    run_worker,
    scripts,
    sleep_download,
    state,
    state_stop_rerun,
    stop,
    stop_later,
    stop_when_chatting,
    url_env,
    url_items,
    url_job_dict,
    url_job_dict as url_job_dict_stop_rerun,
    worker_stop_rerun,
    write_state,
    youtube_job,
)


def marked_transcribe(monkeypatch, fail=(), calls=None):
    """Whisper stub: the segment text holds the job label (visible in the .md and the summary); fail — substrings
    of labels on which transcription fails."""

    def fake(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
        **kw,
    ):
        if calls is not None:
            calls.append(label)
        if should_stop and should_stop():
            raise JobStopped()
        if any(f in label for f in fail):
            raise RuntimeError("декодирование не удалось")
        if progress:
            progress(50)
        segs = [SimpleNamespace(start=0.0, end=2.0, text=f"MARK {label}")]
        return segs, SimpleNamespace(duration=2.0, language="ru")

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake)


def zip_names(job):
    return sorted(zipfile.ZipFile(job["outputs"][0]).namelist())


class TimeProxy:
    """A ws.time stand-in: sleep is recorded in a list, the rest is the real time module."""

    def __init__(self, sleeps):
        self.sleeps = sleeps

    def sleep(self, s):
        self.sleeps.append(s)

    def __getattr__(self, name):
        return getattr(time, name)


def live_url(*a, **kw):
    """A job that save_jobs sees (as in the real queue: JOBS contains the job)."""
    job = url_job_dict(*a, **kw)
    _WS.JOBS[job["id"]] = job
    return job


class FakeWeb:
    """Link source stub: file list, download, transcription with failure points."""

    def __init__(self, items, title="Курс 1/2"):
        self.items = items
        self.title = title
        self.transcribed = []
        self.downloads = []
        self.fail_download = {}  # rel -> list of exceptions (one per download attempt)
        self.fail_transcribe = {}  # rel -> list of exceptions (one per transcription)
        self.crash_on = None  # rel: raise Crash once during transcription
        self.listing_failures = 0
        self.batched_flags = []


ITEMS = [
    {"rel": "Лекции/01 Вступление.mp3", "url": "https://x.example/1", "title": "Вступление", "id": "1"},
    {"rel": "Лекции/02 Модели.mp3", "url": "https://x.example/2", "title": "Модели", "id": "2"},
    {"rel": "Лекции/03 Итоги.m4a", "url": "https://x.example/3", "title": "Итоги", "id": "3"},
    {"rel": "Лекции/04 Вопросы.mp3", "url": "https://x.example/4", "title": "Вопросы", "id": "4"},
]


@pytest.fixture
def web(state, _ws_module, monkeypatch):
    w = FakeWeb([dict(i) for i in ITEMS])
    sleeps = []

    def list_url_items(url):
        if w.listing_failures:
            w.listing_failures -= 1
            raise ConnectionError("reset by peer")
        return w.title, list(w.items)

    def item_audio(item):
        w.downloads.append(item["rel"])
        errs = w.fail_download.get(item["rel"])
        if errs:
            raise errs.pop(0)
        return AUDIO

    def transcribe(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        temperature=None,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
    ):
        rel = next(i["rel"] for i in w.items if label.endswith(i["rel"]))
        if w.crash_on == rel:
            w.crash_on = None
            raise Crash("питание пропало")
        errs = w.fail_transcribe.get(rel)
        if errs:
            raise errs.pop(0)
        w.transcribed.append(rel)
        w.batched_flags.append(batched)
        if progress:
            progress(50)
        segs = [
            SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
            SimpleNamespace(start=2.0, end=4.0, text="hello world"),
        ]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30.0)
    monkeypatch.setattr(retries, "time", TimeProxy(sleeps))
    monkeypatch.setattr(retries, "retry_pause", lambda job, d: sleeps.append(d))  # the whole pause, without steps
    w.sleeps = sleeps
    return w


ITEM = {"rel": "Лекция 1.mp4", "title": "Лекция 1", "kind": "ytdlp", "url": "https://example.com/v1"}


def _batch_run(tmp_path, monkeypatch, n_items, summary=True, formats=("md",)):
    """A _UrlRun over n_items transcribed items whose .md files are ready for the second phase."""
    items, files, stems, todo = [], {}, {}, []
    for i in range(n_items):
        it = {"rel": f"f{i}.mp3", "url": f"http://example.invalid/{i}", "title": f"T{i}"}
        md = tmp_path / f"f{i}.md"
        md.write_text("# t\n", encoding="utf-8")
        key = _item_key(it)
        items.append(it)
        files[key] = [str(md)]
        stems[key] = ["", f"f{i}"]
        todo.append(key)
    job = {
        "id": "u1",
        "kind": "url",
        "path": "http://example.invalid/list",
        "title": "List",
        "formats": list(formats),
        "summary": summary,
        "status": "running",
        "outputs": [],
        "resume": {"done": list(files), "files": files, "stems": stems, "sum_todo": todo},
    }
    run = _UrlRun(job, items, "List")
    summarized = []
    monkeypatch.setattr(run, "summarize_item", lambda key, *a, **k: summarized.append(key))
    return run, items, summarized


class UrlFake:
    """Link stub: file list, download, transcription with a way to stop at a step."""

    ITEMS = [
        {"rel": "Курс/01 Вступление.mp3", "url": "https://x.example/1", "title": "Вступление", "id": "1"},
        {"rel": "Курс/02 Модели.mp3", "url": "https://x.example/2", "title": "Модели", "id": "2"},
        {"rel": "Курс/03 Итоги.m4a", "url": "https://x.example/3", "title": "Итоги", "id": "3"},
        {"rel": "Курс/04 Вопросы.mp3", "url": "https://x.example/4", "title": "Вопросы", "id": "4"},
    ]

    def __init__(self):
        self.transcribed = []
        self.downloads = []
        self.fail_download = {}  # rel -> list of exceptions (one per attempt)
        self.on_transcribe = None  # callable(rel), called after a file is transcribed
        self.listing_error = None  # the exception the listing raises (once)


@pytest.fixture
def url_fake(state_stop_rerun, _ws_module, monkeypatch):
    ws = _ws_module
    f = UrlFake()

    def list_url_items(url):
        if f.listing_error is not None:
            err, f.listing_error = f.listing_error, None
            raise err
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    def item_audio(item):
        f.downloads.append(item["rel"])
        errs = f.fail_download.get(item["rel"])
        if errs:
            raise errs.pop(0)
        return AUDIO

    def transcribe(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        temperature=None,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
    ):
        rel = next(i["rel"] for i in UrlFake.ITEMS if label.endswith(i["rel"]))
        if should_stop and should_stop():
            raise ws.JobStopped()
        f.transcribed.append(rel)
        if progress:
            progress(50)
        if f.on_transcribe:
            f.on_transcribe(rel)
        segs = [
            SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
            SimpleNamespace(start=2.0, end=4.0, text="hello world"),
        ]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_url_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    monkeypatch.setattr(config, "INBOX_DIR", str(state_stop_rerun.inbox))
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30.0)
    return f


def url_dict_live(ws, jid, **kw):
    job = url_job_dict_stop_rerun(jid, **kw)
    ws.JOBS[jid] = job
    return job


def day_dir(ws):
    return Path(config.INBOX_DIR) / time.strftime("%Y-%m-%d")


def _order_spy(monkeypatch, env):
    """Order of steps: ("tr", label) — transcription, ("sum", file) — summary, ("whisper_unload",)."""
    order = []
    fake = fake_transcribe_summary()

    def tr(audio, *a, label="", **kw):
        order.append(("tr", label))
        return fake(audio, *a, label=label, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", tr)
    real_js = summary_step.job_summary

    def js(job, md_text, out_dir, stem, where, **kw):
        order.append(("sum", where))
        return real_js(job, md_text, out_dir, stem, where, **kw)

    monkeypatch.setattr(summary_step, "job_summary", js)
    real_unload = env.mgr.unload

    def unload(*a, **kw):
        order.append(("whisper_unload",))
        return real_unload(*a, **kw)

    monkeypatch.setattr(env.mgr, "unload", unload)
    return order


def url_job_rec(ws, monkeypatch, url="https://example.com/pl", **kw):
    """A link job created as at launch (enqueue_url_job), but without the queue; returns Rec."""
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    job, _ = ws.enqueue_url_job(
        url, "large-v3", ["md"], "ru", "transcribe", None, None, True, False, summary=True, summary_lang="en"
    )
    rec = Rec(job)
    rec.update(kw)
    return rec


def fake_transcribe_lang(segs, language):
    def fake(
        audio,
        model_name,
        language_=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
        **kw,
    ):
        if progress:
            progress(50)
        return segs, SimpleNamespace(duration=4.0, language=language)

    return fake


# ---------------------------------------------------------------- batch summaries (variant A)


def test_url_batch_one_item_transcription_fails_others_summarised(ws, url_env, monkeypatch):
    url_env.items = url_items("a.mp4", "b.mp4", "c.mp4")
    marked_transcribe(monkeypatch, fail=("b.mp4",))
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert len(job["errors"]) == 1 and job["errors"][0].startswith("b.mp4:")
    assert job["items_done"] == 2
    names = zip_names(job)
    assert any(n.endswith("summary_a.md") for n in names)
    assert any(n.endswith("summary_c.md") for n in names)
    assert not any(n.endswith("summary_b.md") for n in names)
    assert "_errors.txt" in names
    assert "resume" not in job


def test_url_batch_one_summary_fails_others_still_summarised(ws, url_env, monkeypatch):
    url_env.items = url_items("a.mp4", "b.mp4", "c.mp4")
    marked_transcribe(monkeypatch)
    orig = summary_step.summarize_md

    def flaky(md_text, *a, **kw):
        if "b.mp4" in md_text:
            raise RuntimeError("модель недоступна")
        return orig(md_text, *a, **kw)

    monkeypatch.setattr(summary_step, "summarize_md", flaky)
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["errors"] == ["b.mp4: summary: модель недоступна"]
    names = zip_names(job)
    assert any(n.endswith("summary_a.md") for n in names)
    assert any(n.endswith("summary_c.md") for n in names)
    assert not any(n.endswith("summary_b.md") for n in names)
    assert any(n.endswith("b.md") for n in names)  # the b transcript is saved
    assert "_errors.txt" in names


def test_url_todo_on_resume_keeps_only_done_items_without_duplicates(ws, url_env, tmp_path):
    """State after a restart: sum_todo gets only transcribed items, without duplicates
    from the old sum_pending field."""
    items = url_items("a.mp4", "b.mp4")
    ka = url_job._item_key(items[0])
    kb = url_job._item_key(items[1])
    out = tmp_path / "root"
    out.mkdir()
    md = out / "a.md"
    md.write_text("# a\n", encoding="utf-8")
    job = put_job(
        ws, id="urlres", kind="url", summary=True, status="queued", path="https://example.com/list", output_dir=str(out)
    )
    job["resume"] = {
        "done": [ka],
        "written": [str(md)],
        "used": [],
        "files": {ka: [str(md)]},
        "stems": {ka: ["", "a"]},
        "dur": 1.0,
        "shares": {},
        "sum_todo": [ka, kb],
        "sum_pending": ka,
    }
    run = url_job._UrlRun(job, items, "T")
    assert run.todo == [ka]


def test_url_batch_srt_only_still_gets_summaries(ws, url_env, monkeypatch):
    url_env.items = url_items("a.mp4", "b.mp4")
    marked_transcribe(monkeypatch)
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["srt"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert sum("summary_" in n for n in zip_names(job)) == 2


def test_url_single_item_srt_only_still_gets_summary(ws, url_env, monkeypatch):
    url_env.items = url_items("lec.mp4")
    marked_transcribe(monkeypatch)
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0",
        "large-v3",
        ["srt"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_outputs"]


def test_url_batch_without_md_summarises_each_item_right_away(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["srt"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [o[0] for o in order] == ["tr", "sum", "tr", "sum"]  # without .md — as before, no second phase
    assert url_env.llm.start_args == []


# ---------------------------------------------------------------- batched mode and resume after a restart


def test_run_url_job_passes_batched_from_job(state, _ws_module, monkeypatch):
    seen = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Видео", [{"rel": "a.mp3", "url": "u"}]))
    monkeypatch.setattr(url_job, "item_audio", lambda it: AUDIO)
    monkeypatch.setattr(
        transcribe_mod,
        "transcribe_audio",
        lambda audio, *a, **kw: (
            seen.append(kw["batched"])
            or ([SimpleNamespace(start=0, end=1, text="ok")], SimpleNamespace(duration=1.0, language="ru"))
        ),
    )
    ORIG_RUN_URL(url_job_dict("u9", batched=True))
    assert seen == [True]


def test_playlist_full_run_builds_zip_with_folder_structure(web, _ws_module, state):
    job = live_url("p1")
    ORIG_RUN_URL(job)
    assert job["status"] == "done" and job["items_done"] == 4 and job["items_total"] == 4
    assert len(job["outputs"]) == 1 and job["outputs"][0].endswith(".zip")
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == sorted(
        f"Лекции/{stem}{ext}"
        for stem in ["01 Вступление", "02 Модели", "03 Итоги", "04 Вопросы"]
        for ext in (".md", ".srt")
    )
    assert job["title"] == "Курс 1/2"
    assert job["duration"] == 16.0 and job["language"] == "ru"


def test_single_item_writes_files_without_zip(web, _ws_module, state):
    web.items = [{"rel": "Вступление.mp3", "url": "https://x.example/1"}]
    job = live_url("s1", title=None)
    ORIG_RUN_URL(job)
    assert job["status"] == "done"
    assert sorted(Path(p).suffix for p in job["outputs"]) == [".md", ".srt"]
    assert all(Path(p).parent == Path(job["output_dir"]) for p in job["outputs"])
    assert not any(Path(p).suffix == ".zip" for p in job["outputs"])


def test_empty_listing_raises(web, _ws_module, state):
    web.items = []
    with pytest.raises(RuntimeError, match="не найдено"):
        ORIG_RUN_URL(live_url("e0"))


def test_listing_retries_with_growing_delay(web, _ws_module, state):
    web.listing_failures = 2
    job = live_url("l1")
    ORIG_RUN_URL(job)
    assert job["status"] == "done"
    assert web.sleeps == [30.0, 60.0]  # URL_RETRY_DELAY * (attempt + 1)


def test_item_download_retried_once_then_succeeds(web, _ws_module, state):
    web.fail_download["Лекции/02 Модели.mp3"] = [ConnectionError("reset")]
    job = live_url("d1")
    ORIG_RUN_URL(job)
    assert job["items_done"] == 4 and job["errors"] == []
    assert web.sleeps == [30.0]
    assert web.downloads.count("Лекции/02 Модели.mp3") == 2


def test_download_retries_exhausted_becomes_item_error_in_zip(web, _ws_module, state):
    retries = config.URL_RETRIES
    web.fail_download["Лекции/02 Модели.mp3"] = [ConnectionError("down")] * (retries + 5)
    job = live_url("d2")
    ORIG_RUN_URL(job)
    assert job["status"] is not None and job["items_done"] == 3
    assert web.downloads.count("Лекции/02 Модели.mp3") == retries + 1
    assert web.sleeps == [30.0 * (k + 1) for k in range(retries)]  # 30, 60, 90
    assert len(job["errors"]) == 1 and job["errors"][0].startswith("Лекции/02 Модели.mp3")
    with zipfile.ZipFile(job["outputs"][0]) as z:
        assert "_errors.txt" in z.namelist()
        assert "Лекции/02 Модели.md" not in z.namelist()


def test_single_item_download_failure_raises_after_retries(web, _ws_module, state):
    web.items = [ITEMS[0]]
    web.fail_download[ITEMS[0]["rel"]] = [ConnectionError("x")] * 10
    with pytest.raises(ConnectionError):
        ORIG_RUN_URL(live_url("sf"))


def test_all_items_failing_raises_with_first_errors(web, _ws_module, state):
    for it in ITEMS:
        web.fail_transcribe[it["rel"]] = [ValueError("битый звук")] * 2
    with pytest.raises(RuntimeError, match="Ни один файл не распознан"):
        ORIG_RUN_URL(live_url("allfail"))


def test_duplicate_stems_in_playlist_get_numbered(web, _ws_module, state):
    web.items = [{"rel": "Видео/a.mp3", "url": "u1"}, {"rel": "Видео/a.wav", "url": "u2"}]
    job = live_url("dup")
    ORIG_RUN_URL(job)
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == ["Видео/a (2).md", "Видео/a (2).srt", "Видео/a.md", "Видео/a.srt"]


def test_crash_mid_folder_then_restart_transcribes_only_remaining(web, _ws_module, state):
    ws = _ws_module
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("crash1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    assert web.transcribed == [ITEMS[0]["rel"], ITEMS[1]["rel"]]
    assert len(job["resume"]["done"]) == 2
    root_before = job["output_dir"]

    # restart: the job is back in memory from the state file
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1
    restored = ws.JOBS["crash1"]
    assert restored["status"] == "queued" and restored["resumed"] == 1
    web.transcribed, web.downloads = [], []
    ORIG_RUN_URL(restored)

    assert web.transcribed == [ITEMS[2]["rel"], ITEMS[3]["rel"]]  # finished ones are not transcribed
    assert web.downloads == [ITEMS[2]["rel"], ITEMS[3]["rel"]]  # and not downloaded
    assert restored["status"] == "done" and restored["items_done"] == 4
    assert restored["output_dir"] == root_before  # the same results folder
    assert restored["duration"] == 16.0  # total duration since the first run
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        names = z.namelist()
    assert len([n for n in names if n.endswith(".md")]) == 4
    assert "_errors.txt" not in names


def test_resume_retries_previously_failed_item(web, _ws_module, state):
    ws = _ws_module
    web.fail_transcribe[ITEMS[1]["rel"]] = [ValueError("временно")]  # one failure, no download retry
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("retry1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    assert job["errors"] and job["errors"][0].startswith(ITEMS[1]["rel"])
    assert ITEMS[1]["rel"] not in job["resume"]["done"]

    ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["retry1"]
    web.transcribed = []
    ORIG_RUN_URL(restored)
    assert web.transcribed == [ITEMS[1]["rel"], ITEMS[2]["rel"], ITEMS[3]["rel"]]
    assert restored["errors"] == []
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert "_errors.txt" not in z.namelist()
        assert "Лекции/02 Модели.md" in z.namelist()


def test_resume_keeps_items_written_before_crash_even_if_checkpoint_is_old(web, _ws_module, state):
    """Edge case: the state is saved after each file — so after a restart
    exactly the files written before the failure go into the zip, without transcribing again."""
    ws = _ws_module
    web.crash_on = ITEMS[1]["rel"]
    job = live_url("chk1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    ws.restore_jobs()
    web.transcribed = []
    restored = ws.JOBS["chk1"]
    ORIG_RUN_URL(restored)
    assert web.transcribed == [ITEMS[1]["rel"], ITEMS[2]["rel"], ITEMS[3]["rel"]]
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert "Лекции/01 Вступление.md" in z.namelist()


def test_file_deleted_between_runs_is_transcribed_again(web, _ws_module, state):
    """A file written before the failure, then deleted by hand: on resume its item is transcribed
    again and goes into the zip again."""
    ws = _ws_module
    web.crash_on = ITEMS[2]["rel"]
    job = live_url("gone1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    written_first = Path(job["resume"]["written"][0])
    written_first.unlink()
    ws.JOBS.clear()
    ws.restore_jobs()
    restored = ws.JOBS["gone1"]
    ORIG_RUN_URL(restored)
    with zipfile.ZipFile(restored["outputs"][0]) as z:
        assert f"Лекции/{written_first.name}" in z.namelist()


def test_batched_flag_applies_to_every_item(web, _ws_module, state):
    ORIG_RUN_URL(live_url("bat", batched=True))
    assert web.batched_flags == [True] * 4


def test_item_key_prefers_rel_and_url(_ws_module):
    assert _ws_module._item_key({"rel": "a.mp3", "url": "https://h/x"}) == "a.mp3|https://h/x"
    assert _ws_module._item_key({"rel": "a.mp3", "id": "7"}) == "a.mp3|7"
    assert _ws_module._item_key({"rel": "a.mp3"}) == "a.mp3|"


def test_permanent_error_is_not_retried(web, _ws_module, state):
    """A deleted video / unsupported link — straight to errors, without the 30+60+90 s pauses."""
    web.fail_download[ITEMS[1]["rel"]] = [RuntimeError("yt-dlp/ffmpeg: ERROR: Video unavailable")]
    job = live_url("perm1")
    ORIG_RUN_URL(job)
    assert web.sleeps == []
    assert web.downloads.count(ITEMS[1]["rel"]) == 1
    assert job["status"] == "done" and len(job["errors"]) == 1


def test_interrupts_reset_after_progress(web, _ws_module, state, monkeypatch):
    """MAX_RESUMES counts interruptions in a row: the counter resets after each finished file of a folder."""
    ws = _ws_module
    monkeypatch.setattr(config, "MAX_RESUMES", 1)
    web.crash_on = ITEMS[1]["rel"]
    job = live_url("int1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1  # 1st interruption: within the limit
    j = ws.JOBS["int1"]
    web.crash_on = ITEMS[3]["rel"]
    with pytest.raises(Crash):
        ORIG_RUN_URL(j)  # progress made (files 2 and 3), then another failure
    assert j["interrupts"] == 0
    ws.JOBS.clear()
    assert ws.restore_jobs() == 1  # 1 in a row again, not 2 — the job continues
    j = ws.JOBS["int1"]
    assert j["status"] == "queued" and j["resumed"] == 2 and j["interrupts"] == 1


def test_give_up_drops_internal_state(state, _ws_module):
    ws = _ws_module
    write_state(
        state.path,
        [
            url_job_dict(
                "g1", status="running", resumed=config.MAX_RESUMES, resume={"done": ["x"]}, planned_outputs=["a"]
            )
        ],
    )
    ws.restore_jobs()
    j = ws.JOBS["g1"]
    assert j["status"] == "error" and "resume" not in j and "planned_outputs" not in j


def test_case_insensitive_stems_survive_restart(web, _ws_module, state):
    """ "Intro" and "intro" in one folder: after a restart the second does not overwrite the first."""
    ws = _ws_module
    web.items = [
        {"rel": "V/Intro.mp3", "url": "https://x.example/a"},
        {"rel": "V/intro.mp3", "url": "https://x.example/b"},
    ]
    web.crash_on = "V/intro.mp3"
    job = live_url("case1")
    with pytest.raises(Crash):
        ORIG_RUN_URL(job)
    ws.JOBS.clear()
    ws.restore_jobs()
    j = ws.JOBS["case1"]
    ORIG_RUN_URL(j)
    with zipfile.ZipFile(j["outputs"][0]) as z:
        names = sorted(z.namelist())
    assert names == ["V/Intro.md", "V/Intro.srt", "V/intro (2).md", "V/intro (2).srt"]


# ---------------------------------------------------------------- jobs lock passed into the download adapter


def test_url_job_download_passes_real_jobs_lock(monkeypatch):
    calls = []

    @contextlib.contextmanager
    def spy_for_job(job, lock=None):
        calls.append((job, lock))
        yield

    monkeypatch.setattr(url_job.src_download, "for_job", spy_for_job)
    monkeypatch.setattr(url_job, "item_audio", lambda it: ("audio", it["rel"]))
    job = {"stage": "old"}
    out = url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "скачиваю")

    assert out == ("audio", ITEM["rel"])
    assert url_job.JOBS_LOCK is store.JOBS_LOCK
    assert len(calls) == 1
    assert calls[0][0] is job
    assert calls[0][1] is store.JOBS_LOCK
    assert job["stage"] == "скачиваю"


def test_url_job_download_sets_thread_marker_while_item_audio_runs(monkeypatch):
    seen = {}

    def fake_item_audio(it):
        seen["job"] = src_download._DL.job
        seen["lock"] = src_download._DL.lock
        return "ok"

    monkeypatch.setattr(url_job, "item_audio", fake_item_audio)
    job = {"stage": "s"}
    assert url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "d") == "ok"
    assert seen["job"] is job
    assert seen["lock"] is store.JOBS_LOCK
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


def test_url_job_download_clears_marker_when_item_audio_fails(monkeypatch):
    def failing_item_audio(it):
        raise RuntimeError("ffmpeg died")

    monkeypatch.setattr(url_job, "item_audio", failing_item_audio)
    with pytest.raises(RuntimeError):
        url_job._UrlRun.download(SimpleNamespace(job={"stage": "s"}), ITEM, "d")
    assert getattr(src_download._DL, "job", None) is None
    assert getattr(src_download._DL, "lock", None) is None


def test_url_job_download_stop_before_start_does_not_enter_download(monkeypatch):
    entered = []

    @contextlib.contextmanager
    def spy_for_job(job, lock=None):
        entered.append(job)
        yield

    monkeypatch.setattr(url_job.src_download, "for_job", spy_for_job)
    monkeypatch.setattr(url_job, "item_audio", lambda it: "never")
    job = {"stage": "x", "stop_requested": True}
    with pytest.raises(JobStopped):
        url_job._UrlRun.download(SimpleNamespace(job=job), ITEM, "d")
    assert entered == []
    assert job["stage"] == "x"


# ---------------------------------------------------------------- summary phase of batches


def test_batch_phase_switch_is_taken_from_runners_module(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job["id"]))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=2)
    assert run.two_phase is True
    run.summarize_todo(items)
    assert calls == ["u1"]  # the patch in runners is seen by url_job
    assert len(summarized) == 2  # both files summarised after the switch


def test_single_file_batch_does_not_enter_summary_phase(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=1)
    assert run.two_phase is False
    run.summarize_todo(items)
    assert calls == []
    assert len(summarized) == 1


def test_no_summary_requested_clears_todo_without_phase_switch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=2, summary=False)
    run.summarize_todo(items)
    assert calls == [] and summarized == [] and run.todo == []


def test_outputs_exist_patch_in_runners_changes_single_file_stem(tmp_path, monkeypatch):
    run, _, _ = _batch_run(tmp_path, monkeypatch, n_items=1)
    # real check: no file on disk, so the stem is kept as is
    assert run._pick_stem(run.root, "", "clip") == "clip"
    # the same name is taken on disk: a timestamp is appended
    (run.root / "clip.md").write_text("x", encoding="utf-8")
    stem = run._pick_stem(run.root, "", "clip")
    assert stem.startswith("clip_") and stem != "clip"
    # the patch in runners wins over the disk check
    monkeypatch.setattr(runners, "outputs_exist", lambda *a: False)
    assert run._pick_stem(run.root, "", "clip") == "clip"


def test_multi_file_stem_ignores_outputs_exist(tmp_path, monkeypatch):
    # several files: the uniqueness comes from self.used, not from outputs_exist
    run, _, _ = _batch_run(tmp_path, monkeypatch, n_items=2)
    monkeypatch.setattr(runners, "outputs_exist", lambda *a: True)
    assert run._pick_stem(run.root, "", "a") == "a"
    assert run._pick_stem(run.root, "", "a") == "a (2)"


# ---------------------------------------------------------------- stop while a link downloads


@pytest.mark.usefixtures("isolated")
def test_stop_during_download_raises_JobStopped_and_clears_DL(monkeypatch, scripts):
    sleep_download(monkeypatch, scripts)
    job = make_url_job()
    stop_later(job, 0.4)
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert time.monotonic() - t0 < 6
    assert src_download._DL.job is None


@pytest.mark.usefixtures("isolated")
def test_error_while_stop_requested_becomes_JobStopped(monkeypatch):
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM_stop_download)]))

    def item_audio(item):
        src_download._DL.job["stop_requested"] = True  # aborted because of the stop
        raise RuntimeError("read error")

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    job = make_url_job()
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert src_download._DL.job is None


@pytest.mark.usefixtures("isolated")
def test_stop_before_download_never_calls_item_audio(monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM_stop_download)]))
    monkeypatch.setattr(url_job, "item_audio", lambda item: calls.append(1) or AUDIO)
    job = make_url_job(stop_requested=True)
    with pytest.raises(JobStopped):
        REAL_RUN_URL(job)
    assert calls == []


@pytest.mark.usefixtures("isolated")
def test_retry_resets_stage_to_download_label(monkeypatch):
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM_stop_download)]))
    stages = []
    state = {"n": 0}

    def item_audio(item):
        state["n"] += 1
        stages.append(job["stage"])
        if state["n"] == 1:
            raise ConnectionError("connection reset")
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert state["n"] == 2
    assert stages[1] == "скачиваю звук: Лекция 1.mp4"
    assert job["status"] == "done"


@pytest.mark.usefixtures("isolated")
def test_post_live_stage_prefix(monkeypatch):
    seen = []
    monkeypatch.setattr(
        url_job, "list_url_items", lambda url: ("Стрим", [dict(ITEM_stop_download, live_status="post_live")])
    )

    def item_audio(item):
        seen.append(job["stage"])
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert seen == ["скачиваю звук недавнего стрима (медленно): Лекция 1.mp4"]


@pytest.mark.usefixtures("isolated")
def test_plain_video_stage_has_no_slow_label(monkeypatch):
    seen = []
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Видео", [dict(ITEM_stop_download, live_status=None)]))

    def item_audio(item):
        seen.append(job["stage"])
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert seen == ["скачиваю звук: Лекция 1.mp4"]


@pytest.mark.usefixtures("isolated")
def test_multi_item_one_error_other_success_is_done_with_errors(monkeypatch):
    items = [
        dict(ITEM_stop_download, rel="A.mp4", url="https://example.com/a"),
        dict(ITEM_stop_download, rel="B.mp4", url="https://example.com/b"),
    ]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", items))

    def item_audio(item):
        if item["rel"] == "A.mp4":
            raise RuntimeError("удалено")
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job()
    REAL_RUN_URL(job)
    assert job["status"] == "done"
    assert any("A.mp4" in e for e in job["errors"])
    assert src_download._DL.job is None


# ---------------------------------------------------------------- stop and run again


@pytest.mark.usefixtures("_real_runners")
def test_url_retry_stop_during_download_retry_ends_job_as_stopped(url_fake, _ws_module, monkeypatch):
    """Lost connection during a download: the pause is interrupted by the stop, the file is not marked as an error."""
    ws = _ws_module
    job = url_dict_live(ws, "ur1")
    url_fake.fail_download[UrlFake.ITEMS[0]["rel"]] = [ConnectionError("reset by peer")] * 5

    def on_sleep(n):
        if n == 2:
            job["stop_requested"] = True

    t = TimeStub(on_sleep)
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert url_fake.downloads == [UrlFake.ITEMS[0]["rel"]]  # no retry happened
    assert t.sleeps == [1.0, 1.0]
    assert job.get("errors") == []


@pytest.mark.usefixtures("_real_runners")
def test_url_listing_retry_stop_raises_job_stopped(url_fake, _ws_module, monkeypatch):
    ws = _ws_module
    job = url_dict_live(ws, "ur2")
    url_fake.listing_error = ConnectionError("reset by peer")

    def on_sleep(n):
        job["stop_requested"] = True

    monkeypatch.setattr(retries, "time", TimeStub(on_sleep))
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert url_fake.downloads == [] and url_fake.transcribed == []


@pytest.mark.usefixtures("_real_runners")
def test_url_item_error_while_stopping_is_stop_not_item_error(url_fake, _ws_module, monkeypatch):
    """A file error (not network) at a moment when "Stop" was already pressed is a stop."""
    ws = _ws_module
    job = url_dict_live(ws, "ur3")
    rel = UrlFake.ITEMS[1]["rel"]

    def boom(item):
        if item["rel"] == rel:
            job["stop_requested"] = True
            raise RuntimeError("ffmpeg: broken pipe on stop")
        return AUDIO

    monkeypatch.setattr(url_job, "item_audio", boom)
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    assert job.get("errors") == []
    assert url_fake.transcribed == [UrlFake.ITEMS[0]["rel"]]


@pytest.mark.usefixtures("_real_runners")
def test_url_item_error_without_stop_is_recorded_and_job_goes_on(url_fake, _ws_module):
    ws = _ws_module
    job = url_dict_live(ws, "ur4")
    url_fake.fail_download[UrlFake.ITEMS[1]["rel"]] = [ValueError("битый файл")]
    url_job.run_url_job(job)
    assert job["status"] == "done"
    assert any("битый файл" in e for e in job["errors"])
    assert len(url_fake.transcribed) == 3


@pytest.mark.usefixtures("_real_runners")
def test_url_job_stopped_then_rerun_continues_from_next_file(worker_stop_rerun, _ws_module, monkeypatch, wait_for):
    """Stopped after the second file → "Run again" goes from the third, in the same folder,
    the zip holds all files."""
    ws = _ws_module
    run = {"first": True}
    seen_transcribed = []

    def list_items(url):
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    def item_audio(item):
        return AUDIO

    def transcribe(
        audio,
        model_name,
        language=None,
        task="transcribe",
        prompt=None,
        vad_filter=True,
        temperature=None,
        progress=None,
        label="",
        hotwords=None,
        batched=False,
        should_stop=None,
    ):
        rel = next(i["rel"] for i in UrlFake.ITEMS if label.endswith(i["rel"]))
        if should_stop and should_stop():
            raise ws.JobStopped()
        seen_transcribed.append(rel)
        if run["first"] and rel == UrlFake.ITEMS[1]["rel"]:
            run["first"] = False
            stop(ws, "zip1")
        segs = [
            SimpleNamespace(start=0.0, end=2.0, text="Привет мир"),
            SimpleNamespace(start=2.0, end=4.0, text="hello world"),
        ]
        return segs, SimpleNamespace(duration=4.0, language="ru")

    monkeypatch.setattr(url_job, "list_url_items", list_items)
    monkeypatch.setattr(url_job, "item_audio", item_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", transcribe)
    ws.JOBS["zip1"] = url_job_dict_stop_rerun("zip1", status="queued")
    worker_stop_rerun.queue.put("zip1")
    _wait_status(wait_for, ws, "zip1", "stopped")
    first_dir = ws.JOBS["zip1"]["output_dir"]
    assert ws.JOBS["zip1"]["items_done"] == 2
    assert rerun(ws, "zip1")["status"] == 200
    _wait_status(wait_for, ws, "zip1", "done")
    job = ws.JOBS["zip1"]
    assert seen_transcribed == [i["rel"] for i in UrlFake.ITEMS]  # no repeats, in order
    assert job["output_dir"] == first_dir
    assert job["items_done"] == 4
    zips = [Path(p) for p in job["outputs"]]
    assert len(zips) == 1 and zips[0].suffix == ".zip"
    with zipfile.ZipFile(zips[0]) as z:
        names = sorted(z.namelist())
    assert len(names) == 8  # 4 files × (md, srt)
    assert all(n.startswith("Курс/") for n in names)
    assert "Курс/01 Вступление.md" in names and "Курс/04 Вопросы.srt" in names


@pytest.mark.usefixtures("_real_runners")
def test_url_rerun_stopped_before_first_file_reuses_folder(worker_stop_rerun, _ws_module, monkeypatch, wait_for):
    """Stopped before the first file: the folder is already created. "Run again" must write into the same folder
    (as on a service restart), not create a second one with a time suffix."""
    ws = _ws_module
    stopped_once = {"v": False}

    def list_items(url):
        if not stopped_once["v"]:
            stopped_once["v"] = True
            stop(ws, "early")  # stop while getting the list — before the first file
        return "Курс", [dict(i) for i in UrlFake.ITEMS]

    monkeypatch.setattr(url_job, "list_url_items", list_items)
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    monkeypatch.setattr(
        transcribe_mod,
        "transcribe_audio",
        lambda *a, **kw: (
            [SimpleNamespace(start=0.0, end=2.0, text="x")],
            SimpleNamespace(duration=2.0, language="ru"),
        ),
    )
    ws.JOBS["early"] = url_job_dict_stop_rerun("early", status="queued")
    worker_stop_rerun.queue.put("early")
    _wait_status(wait_for, ws, "early", "stopped")
    first_dir = ws.JOBS["early"]["output_dir"]
    assert first_dir  # the folder is already assigned
    rerun(ws, "early")
    _wait_status(wait_for, ws, "early", "done")
    assert ws.JOBS["early"]["output_dir"] == first_dir


@pytest.mark.usefixtures("_real_runners")
def test_url_stopped_resume_state_survives_restart_and_rerun_continues(url_fake, state_stop_rerun, _ws_module):
    """Stop after the first file → service restart → "Run again" continues from the second."""
    ws = _ws_module
    job = url_dict_live(ws, "rst")
    url_fake.on_transcribe = lambda rel: (
        job.__setitem__("stop_requested", True) if rel == UrlFake.ITEMS[0]["rel"] else None
    )
    with pytest.raises(ws.JobStopped):
        url_job.run_url_job(job)
    # as in the worker: status "stopped", the resume state stays, then a save
    job.update(status="stopped", stage="")
    job.pop("stop_requested", None)
    store.save_jobs()
    ws.JOBS.clear()
    assert ws.restore_jobs() == 0
    job = ws.JOBS["rst"]
    assert job["status"] == "stopped" and job["resume"]["done"]
    assert rerun(ws, "rst")["status"] == 200
    assert drain(state_stop_rerun.queue) == ["rst"]
    url_fake.on_transcribe = None
    url_job.run_url_job(job)
    assert url_fake.transcribed == [i["rel"] for i in UrlFake.ITEMS]  # the first is not transcribed again
    assert job["items_done"] == 4


# ---------------------------------------------------------------- summaries through the text model


def test_url_single_summary_success(ws, url_env):
    url_env.items = url_items("Лекция 1.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    summ = day_dir(ws) / "summary_Лекция 1.md"
    assert summ.is_file()
    assert job["summary_outputs"] == [str(summ)]
    assert summ.read_text(encoding="utf-8").startswith("# Саммари: Лекция 1.mp4")


def test_url_single_summary_error_keeps_transcript(ws, url_env):
    url_env.items = url_items("lec.mp4")
    url_env.llm.chat_code = 500
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    assert ev.wait(10)
    assert job["status"] == "done"
    assert (day_dir(ws) / "lec.md").is_file()
    assert job["summary_error"] and job["summary_outputs"] == []


def test_url_multi_summary_error_goes_to_errors_txt_in_zip(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    url_env.llm.chat_code = 500
    job, ev = ws.enqueue_url_job(
        "https://example.com/list", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    assert ev.wait(10)
    assert job["status"] == "done", job.get("error")
    assert "summary_error" not in job  # in a multi-file job — only in _errors.txt
    assert len(job["errors"]) == 2 and all("summary:" in e for e in job["errors"])
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = z.namelist()
        assert "Курс/a.md" in names and "Курс/b.md" in names
        errs = z.read("_errors.txt").decode("utf-8")
    assert "a.mp4: summary:" in errs and "b.mp4: summary:" in errs


def test_url_multi_success_zip_contains_summaries(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        None,
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="en",
    )
    assert ev.wait(10)
    assert job["status"] == "done"
    with zipfile.ZipFile(job["outputs"][0]) as z:
        names = set(z.namelist())
    assert {"Курс/a.md", "Курс/b.md", "Курс/summary_a.md", "Курс/summary_b.md"} <= names
    assert "_errors.txt" not in names


def test_url_summary_lang_ru_in_multi_zip(ws, url_env):
    url_env.items = url_items("Курс/a.mp4", "Курс/b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        None,
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10)
    with zipfile.ZipFile(job["outputs"][0]) as z:
        assert z.read("Курс/summary_a.md").decode("utf-8").startswith("# Саммари:")


def test_url_stop_during_summary_stops_and_unloads(ws, url_env):
    url_env.items = url_items("lec.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    bind(job)
    assert ev.wait(10)
    assert job["status"] == "stopped"
    assert url_env.mgr.unloads == 1 and url_env.unloads == [1]


def test_url_without_summary_has_no_summary_outputs(ws, url_env):
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False
    )
    assert ev.wait(10)
    assert job["status"] == "done" and job["summary_outputs"] == []
    assert url_env.llm.requests == []


def test_url_stop_during_summary_then_rerun_does_only_summary(ws, url_env, wait_for):
    """A single link: a stop during the summary → "Run again" does not transcribe the file again (no duplicate),
    it only makes the summary from the ready .md."""
    url_env.items = url_items("lec.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    url_env.llm.before_stream = None
    out_dir = Path(job["output_dir"])
    before = sorted(p.name for p in out_dir.rglob("*.md"))
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"))
    assert job["status"] == "done", job.get("error")
    after = sorted(p.name for p in out_dir.rglob("*.md"))
    transcripts = [n for n in after if not n.startswith("summary_")]
    assert transcripts == [n for n in before if not n.startswith("summary_")]  # no duplicate
    assert any(n.startswith("summary_") for n in after)
    assert job["summary_outputs"]


def test_url_batch_transcribes_all_then_summaries_on_full_gpu(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4", "c.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    kinds = [o[0] for o in order]
    assert kinds[:3] == ["tr", "tr", "tr"]  # all transcriptions first
    assert kinds[3] == "whisper_unload"  # then Whisper is unloaded
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4", "c.mp4"]
    assert url_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]  # the model is restarted fully on the GPU
    assert "resume" not in job  # done: the resume state is cleared
    names = sorted(zipfile.ZipFile(job["outputs"][0]).namelist())
    assert sum(n.split("/")[-1].startswith("summary_") for n in names) == 3


def test_url_single_item_summary_keeps_whisper_and_mode(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [o[0] for o in order] == ["tr", "sum"]  # a single file: as before
    assert url_env.llm.start_args == []


def test_url_batch_stop_during_summaries_rerun_does_only_remaining(ws, url_env, monkeypatch, wait_for):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4")
    bind = stop_when_chatting(url_env.llm)
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    assert job["resume"]["sum_todo"]  # summaries still needed — saved
    url_env.llm.before_stream = None
    order.clear()
    worker_mod.rerun(job["id"])
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10)
    assert job["status"] == "done", job.get("error")
    assert [o[0] for o in order if o[0] == "tr"] == []  # not transcribed again
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4"]


def test_url_resume_old_state_sum_pending_still_summarized(ws, url_env, monkeypatch):
    """State of an older version (sum_pending) after an update: the summary is made anyway."""
    url_env.items = url_items("a.mp4", "b.mp4")
    out = url_env.tmp / "inbox" / "old"
    out.mkdir(parents=True)
    md = out / "a.md"
    md.write_text("# a\n\nтекст\n", encoding="utf-8")
    key = "a.mp4|https://example.com/v/0"
    job = make_job_summary(
        ws,
        out,
        formats=("md",),
        lang="ru",
        kind="url",
        path="https://example.com/list",
        model="large-v3",
        language="ru",
        task="transcribe",
        prompt=None,
        prompt_source=None,
        hotwords=None,
        hotwords_source=None,
        vad_filter=True,
        batched=False,
        resumed=1,
    )
    job["output_dir"] = str(out)
    job["resume"] = {
        "done": [key],
        "written": [str(md)],
        "used": [["", "a"]],
        "files": {key: [str(md)]},
        "stems": {key: ["", "a"]},
        "dur": 4.0,
        "shares": {"ru": 4.0},
        "sum_pending": key,
    }
    order = _order_spy(monkeypatch, url_env)
    ORIG_RUN_URL(job)
    assert job["status"] == "done", job.get("error")
    assert [o[0] for o in order].count("tr") == 1  # only b.mp4 is transcribed
    assert [o[1] for o in order if o[0] == "sum"] == ["a.mp4", "b.mp4"]


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
def test_url_multi_item_summary_progress_slices_per_item(ws, url_env, monkeypatch):
    """A playlist of 2 files (a batch): both are transcribed first (0..50), then the summaries (50..100)."""
    fine_progress(ws, monkeypatch)
    url_env.llm.reply = ["w"] * 60
    url_env.items = url_items("a.mp4", "b.mp4")
    rec = url_job_rec(ws, monkeypatch)
    ORIG_RUN_URL(rec)
    assert rec["status"] == "done", rec.get("error")
    h = rec.hist
    assert h == sorted(h)  # monotonic all the way
    assert all(p < 100 for p in h)  # 100 — only when the job is finished
    # transcription: file 0 (fake sends 50) → 12, file 1 → 37; summary: file 0 — 50..75, file 1 — 75..100
    assert h[0] == 12 and 37 in h and 50 in h and 75 in h
    assert max(h[: h.index(50)]) < 50  # while transcription runs — less than half


@pytest.mark.usefixtures("llm_srv")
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
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    bind(job)
    assert ev.wait(10) and job["status"] == "stopped"
    url_env.llm.before_stream = None
    seen.clear()
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"))
    assert job["status"] == "done", job.get("error")
    assert seen == [50.0]  # one summary, starting at half


@pytest.mark.usefixtures("llm_srv")
def test_url_summary_language_follows_detected(ws, url_env):
    """Link: language "auto", Russian speech — the summary is in Russian."""
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "конспект всегда пиши по-русски" in url_env.llm.requests[-1][1]["messages"][0]["content"]


@pytest.mark.usefixtures("llm_srv")
def test_url_german_job_records_summary_lang_de(ws, url_env, monkeypatch):
    url_env.items = url_items("lec.mp4")
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe_lang(DE_SEGS, "de"))
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0", "large-v3", ["md"], None, "transcribe", None, None, True, False, summary=True
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == "de"
    assert "(ISO code 'de')" in url_env.llm.requests[-1][1]["messages"][0]["content"]


# ---------------------------------------------------------------- callers go through summary_step


def test_url_batch_every_file_goes_through_summary_step(ws, url_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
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
    job, ev = ws.enqueue_url_job(
        "https://example.com/list",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert any("a.mp4" in e and "таймаут" in e for e in job.get("errors", []))
    assert "summary_error" not in job


def test_url_single_file_goes_through_summary_step(ws, url_env, monkeypatch):
    _idle_worker(ws)
    calls = record_calls(monkeypatch)
    url_env.items = url_items("lec.mp4")
    job, ev = ws.enqueue_url_job(
        "https://example.com/v/0",
        "large-v3",
        ["md"],
        "ru",
        "transcribe",
        None,
        None,
        True,
        False,
        summary=True,
        summary_lang="ru",
    )
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [c["where"] for c in calls] == ["lec.mp4"]


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue


@pytest.mark.usefixtures("_isolate")
def test_playlist_aborts_on_block_and_resumes_in_same_folder(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)
    items = [
        {"rel": f"v{i}.mp4", "kind": "ytdlp", "url": f"https://www.youtube.com/watch?v=v{i}", "title": f"v{i}"}
        for i in (1, 2, 3)
    ]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", items))
    audio_calls, blocked = [], {"v2.mp4"}

    def fake_audio(item):
        audio_calls.append(item["rel"])
        if item["rel"] in blocked:
            blocked.discard(item["rel"])
            raise YtBlocked(True)
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(url_job, "item_audio", fake_audio)
    monkeypatch.setattr(
        transcribe_mod, "transcribe_audio", lambda *a, **k: ([], SimpleNamespace(duration=1.0, language="ru"))
    )
    monkeypatch.setattr(url_job, "render", lambda fmt, segs, info, meta: "text")

    job = youtube_job("pl1", path="https://www.youtube.com/playlist?list=PL1", title="Курс")
    put_job_youtube_block(ws, job)
    run_worker(ws, "pl1")
    j = ws.JOBS["pl1"]
    assert j["status"] == "queued" and j["retry_at"] > time.time()
    assert audio_calls == ["v1.mp4", "v2.mp4"]  # v3 was not tried: the playlist was aborted on the block
    assert j["items_done"] == 1
    first_root = j["output_dir"]
    assert Path(first_root, "v1.md").is_file()

    assert ws.release_blocked(lambda x: True) == ["pl1"]
    run_worker(ws, "pl1")
    j = ws.JOBS["pl1"]
    assert j["status"] == "done", j.get("error")
    assert audio_calls == ["v1.mp4", "v2.mp4", "v2.mp4", "v3.mp4"]  # v1 was not transcribed again
    assert j["output_dir"] == first_root  # the same results folder
    assert j["block_retries"] == 0
    assert {Path(p).name for p in j["written_files"]} == {"v1.md", "v2.md", "v3.md"}


@pytest.mark.usefixtures("_isolate")
def test_single_video_block_retry_keeps_output_folder(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)
    items = [{"rel": "lecture.mp4", "kind": "ytdlp", "url": "https://youtu.be/abc", "title": "Лекция"}]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Лекция", items))
    attempts = []

    def fake_audio(item):
        attempts.append(1)
        if len(attempts) == 1:
            raise YtBlocked(False)
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(url_job, "item_audio", fake_audio)
    monkeypatch.setattr(
        transcribe_mod, "transcribe_audio", lambda *a, **k: ([], SimpleNamespace(duration=1.0, language="ru"))
    )
    monkeypatch.setattr(url_job, "render", lambda fmt, segs, info, meta: "text")
    put_job_youtube_block(ws, youtube_job("sv1", path="https://youtu.be/abc"))
    run_worker(ws, "sv1")
    assert ws.JOBS["sv1"]["status"] == "queued"
    ws.release_blocked(lambda x: True)
    run_worker(ws, "sv1")
    j = ws.JOBS["sv1"]
    assert j["status"] == "done" and len(attempts) == 2
    assert Path(j["output_dir"]).is_dir()
    assert j["block_retries"] == 0
