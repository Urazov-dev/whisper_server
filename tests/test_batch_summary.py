"""Batch with summaries (variant A): edge cases on top of tests/test_summary.py.

Offline: Whisper, audio, network and PowerShell are stubs (fixtures from test_summary); llama-server is a fake on
127.0.0.1. The queue is the real worker; tests that wait for it set gate events so the order is
deterministic. Application bugs are marked xfail(strict=True) with the reason "BUG: ..."."""
import queue
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
from app import api, config
from app.transcription import models as models_mod
from app.transcription import transcribe as transcribe_mod
from app.errors.job_errors import JobStopped
from app.jobs import runners, store, url_job
from app.jobs import summary_step
from app.jobs import worker as worker_mod

from test_summary import (  # fixtures and helpers of the same tests
    AUDIO, _idle_worker, _order_spy, asgi_call, enqueue_local, fake_transcribe, llm_srv, local_env, put_job,
    real_runners, url_env, url_items)


# ============================================================ helpers

def deferred_job(ws, env, name, **kw):
    """A job in the state "transcript ready, summary deferred" (as after run_local_job)."""
    out = env.tmp / "out"
    out.mkdir(exist_ok=True)
    stem = Path(name).stem
    md = out / f"{stem}.md"
    md.write_text(f"# {stem}\n\nтекст\n", encoding="utf-8")
    base = dict(status="queued", summary=True, summary_lang="en", summary_deferred=True, progress=50,
                outputs=[str(md)], path=str(env.tmp / name), output_dir=str(out), formats=["md"],
                started=ws.now_iso(), created="2026-12-01T10:00:00", language="ru", stage="ждёт саммари",
                transcript_done={"outputs": [str(md)], "stem": stem, "summary_lang": "ru",
                                 "info": {"language": "ru", "languages": {"ru": 1.0}, "duration": 4.0}})
    base.update(kw)
    return put_job(ws, **base), md


def marked_transcribe(monkeypatch, fail=(), calls=None):
    """Whisper stub: the segment text holds the job label (visible in the .md and the summary); fail — substrings
    of labels on which transcription fails."""
    def fake(audio, model_name, language=None, task="transcribe", prompt=None, vad_filter=True,
             progress=None, label="", hotwords=None, batched=False, should_stop=None, **kw):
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


# ============================================================ 1. restore after a restart

def test_restart_orders_deferred_summary_after_plain_jobs(ws, monkeypatch, tmp_path):
    """After a restart a deferred summary is queued AFTER all other jobs, even if it was created earlier."""
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "state.json"))
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)  # the real worker waits on its own queue — it does not interfere
    _idle_worker(ws)
    put_job(ws, id="deferred1", status="queued", summary=True, summary_deferred=True, started="2026-12-01T10:05:00",
            created="2026-12-01T10:00:00", transcript_done={"outputs": [], "stem": "x", "info": {}})
    put_job(ws, id="plain1", status="queued", summary=False, created="2026-12-02T10:00:00")
    put_job(ws, id="summ1", status="queued", summary=True, created="2026-12-03T10:00:00")
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    assert store.restore_jobs() == 3
    order = [q.get_nowait() for _ in range(3)]
    assert order == ["plain1", "summ1", "deferred1"]


def test_restart_deferred_job_does_summary_only_no_retranscription(ws, local_env, wait_for, tmp_path):
    """Job deferred, service restarted: on resume the transcription is not repeated, only the summary runs."""
    _idle_worker(ws)
    local_env.unloads.clear()
    job, md = deferred_job(ws, local_env, "lec.mp3", id="rst1")
    store.save_jobs()
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
    calls = len(local_env.calls)
    assert store.restore_jobs() == 1
    restored = ws.JOBS["rst1"]
    wait_for(lambda: restored["status"] in ("done", "error"), msg="восстановленная задача")
    assert restored["status"] == "done", restored.get("error")
    assert len(local_env.calls) == calls                       # no second transcription
    assert any(Path(x).name.startswith("summary_") for x in restored["outputs"])
    assert "summary_deferred" not in restored
    assert local_env.mgr.unloads >= 1                          # Whisper unloaded before the summary
    assert local_env.llm.start_args == [llm_mod.LLM_BATCH_ARGS]


# ============================================================ 2. deleting (✕) a deferred job

def test_delete_deferred_queued_job_with_files_removes_transcript(ws, local_env):
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del1")
    assert md.is_file()
    res = worker_mod.delete("del1", files=True)
    assert res["was"] == "queued" and res["deleted"] >= 1 and "pending" not in res
    assert not md.exists()
    assert "del1" not in ws.JOBS


def test_delete_deferred_job_without_files_keeps_transcript(ws, local_env):
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del2")
    res = worker_mod.delete("del2", files=False)
    assert res["deleted"] == 0 and md.is_file()
    assert "del2" not in ws.JOBS


def test_delete_deferred_job_releases_wait_request(ws, local_env):
    """✕ on a deferred job also releases the waiting request (wait=true), otherwise it hangs forever."""
    _idle_worker(ws)
    job, md = deferred_job(ws, local_env, "lec.mp3", id="del3")
    ev = threading.Event()
    store.JOB_EVENTS["del3"] = ev
    worker_mod.delete("del3", files=False)
    assert ev.is_set()


# ============================================================ 3. wait=true for a folder of two files

def test_wait_true_folder_returns_only_after_both_summaries(ws, local_env, monkeypatch, wait_for):
    monkeypatch.setattr(api, "check_allowed_path", lambda p: None)
    _idle_worker(ws)
    folder = local_env.tmp / "pack"
    folder.mkdir()
    for n in ("alpha.mp3", "beta.mp3"):
        (folder / n).write_bytes(b"ID3")
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate  # hold the alpha transcription until both jobs are queued
    box = {}
    th = threading.Thread(target=lambda: box.update(r=asgi_call(
        ws, "POST", "/v1/local/transcribe",
        json_body={"path": str(folder), "formats": "md", "summary": True, "wait": True})))
    th.start()
    wait_for(lambda: len(ws.JOBS) >= 2, msg="обе задачи поставлены")
    gate.set()
    th.join(20)
    assert not th.is_alive()
    r = box["r"]
    assert r["status"] == 200, r["body"]
    jobs = r["json"]["jobs"]
    assert len(jobs) == 2
    assert all(j["status"] == "done" for j in jobs), [(j["status"], j.get("error")) for j in jobs]
    assert all(j["summary_outputs"] for j in jobs)


# ============================================================ 4. a stop at the moment of deferral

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


# ============================================================ 5. a plain job between jobs with summaries

def test_plain_job_between_summary_jobs_is_transcribed_before_summaries(ws, local_env, monkeypatch):
    """Queue: alpha(summary), beta(summary), plain(no summary). The alpha summary does not start until plain is transcribed."""
    _idle_worker(ws)
    local_env.unloads.clear()
    base = fake_transcribe(local_env.gates, local_env.calls)
    snap = {}

    def spy(*a, **kw):
        if "plain" in kw.get("label", ""):
            snap["llm_before_plain"] = list(local_env.llm.requests)
        return base(*a, **kw)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", spy)
    gate = threading.Event()
    local_env.gates["alpha.mp3"] = gate
    ja, ea = enqueue_local(ws, local_env, "alpha.mp3")
    jb, eb = enqueue_local(ws, local_env, "beta.mp3")
    jp, ep = enqueue_local(ws, local_env, "plain.mp3", summary=False)
    gate.set()
    assert ea.wait(10) and ja["status"] == "done", ja.get("error")
    assert eb.wait(10) and jb["status"] == "done", jb.get("error")
    assert ep.wait(10) and jp["status"] == "done", jp.get("error")
    assert snap.get("llm_before_plain") == []                 # summaries have not started yet
    names = [c.split(" ", 2)[2] for c in local_env.calls]
    assert names == ["alpha.mp3", "beta.mp3", "plain.mp3"]  # transcription: all of them, summaries later
    assert "summary_deferred" not in ja and "summary_deferred" not in jb
    assert all(any(Path(x).name.startswith("summary_") for x in j["outputs"]) for j in (ja, jb))


# ============================================================ 6. YouTube link jobs (retry_at)

def test_youtube_retry_summary_job_does_not_defer_others(ws, local_env, monkeypatch):
    """A job with a summary waiting for a YouTube block to lift (retry_at) does not count as "summary in the queue"."""
    _idle_worker(ws)
    put_job(ws, id="ytwait", status="queued", kind="url", summary=True, retry_at=time.time() + 3600,
            path="https://example.com/v/1")
    assert store.summary_jobs_queued() is False
    job, ev = enqueue_local(ws, local_env, "lec.mp3")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert "summary_deferred" not in job
    assert any(Path(x).name.startswith("summary_") for x in job["outputs"])


@pytest.mark.parametrize("status, expected", [("queued", True), ("running", False), ("done", False),
                                              ("stopped", False), ("error", False)])
def test_summary_jobs_queued_counts_only_queued_summary_jobs(ws, status, expected):
    put_job(ws, id="sq1", status=status, summary=True)
    assert store.summary_jobs_queued() is expected


def test_summary_jobs_queued_excludes_self_and_plain_jobs(ws):
    put_job(ws, id="self1", status="queued", summary=True)
    put_job(ws, id="plain2", status="queued", summary=False)
    assert store.summary_jobs_queued(exclude="self1") is False
    assert store.summary_jobs_queued(exclude="other") is True


# ============================================================ 7. a link batch: per-item failures

def test_url_batch_one_item_transcription_fails_others_summarised(ws, url_env, monkeypatch):
    url_env.items = url_items("a.mp4", "b.mp4", "c.mp4")
    marked_transcribe(monkeypatch, fail=("b.mp4",))
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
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
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["md"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["errors"] == ["b.mp4: summary: модель недоступна"]
    names = zip_names(job)
    assert any(n.endswith("summary_a.md") for n in names)
    assert any(n.endswith("summary_c.md") for n in names)
    assert not any(n.endswith("summary_b.md") for n in names)
    assert any(n.endswith("b.md") for n in names)              # the b transcript is saved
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
    job = put_job(ws, id="urlres", kind="url", summary=True, status="queued", path="https://example.com/list",
                  output_dir=str(out))
    job["resume"] = {"done": [ka], "written": [str(md)], "used": [], "files": {ka: [str(md)]},
                     "stems": {ka: ["", "a"]}, "dur": 1.0, "shares": {}, "sum_todo": [ka, kb],
                     "sum_pending": ka}
    run = url_job._UrlRun(job, items, "T")
    assert run.todo == [ka]


def test_url_batch_srt_only_still_gets_summaries(ws, url_env, monkeypatch):
    url_env.items = url_items("a.mp4", "b.mp4")
    marked_transcribe(monkeypatch)
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["srt"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert sum("summary_" in n for n in zip_names(job)) == 2


def test_url_single_item_srt_only_still_gets_summary(ws, url_env, monkeypatch):
    url_env.items = url_items("lec.mp4")
    marked_transcribe(monkeypatch)
    job, ev = ws.enqueue_url_job("https://example.com/v/0", "large-v3", ["srt"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_outputs"]


# ============================================================ 8. a local batch: srt without .md

def test_local_two_srt_only_summary_jobs_do_not_retranscribe(ws, local_env, monkeypatch):
    _idle_worker(ws)
    local_env.unloads.clear()
    count = {"n": 0}
    base = fake_transcribe(local_env.gates, local_env.calls)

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


# ============================================================ 9. VRAM: free_vram_for_whisper and transcribe_audio

def test_free_vram_after_external_stop_resets_flag(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_mod.llm.full_gpu
    llm_srv.models = None                          # the model was stopped from outside: the port is silent
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_mod.llm.full_gpu is False
    assert llm_srv.scripts == []


def test_free_vram_after_other_profile_took_port_resets_flag(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.models = ["qwen-coder"]                # another profile on the port: our model is unloaded
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_mod.llm.full_gpu is False
    assert llm_srv.scripts == []


def test_transcribe_audio_frees_text_model_before_acquiring_whisper(ws, monkeypatch):
    order = []
    monkeypatch.setattr(llm_mod.llm, "free_vram_for_whisper", lambda *a: order.append("free"))

    class Mgr:
        def acquire(self, name):
            order.append("acquire")
            raise RuntimeError("дальше не идём")
    monkeypatch.setattr(models_mod, "manager", Mgr())
    with pytest.raises(RuntimeError, match="дальше не идём"):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3")
    assert order == ["free", "acquire"]


def test_transcribe_audio_stop_before_load_does_not_touch_text_model(ws, monkeypatch):
    order = []
    monkeypatch.setattr(llm_mod.llm, "free_vram_for_whisper", lambda *a: order.append("free"))

    class Mgr:
        def acquire(self, name):
            order.append("acquire")
    monkeypatch.setattr(models_mod, "manager", Mgr())
    with pytest.raises(JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", should_stop=lambda: True)
    assert order == []


# ------------------------------------------------------------ review fixes: VRAM and a batch without .md

def test_free_vram_waits_for_busy_model_then_unloads(llm_srv, monkeypatch):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.busy = True
    threading.Timer(0.8, lambda: setattr(llm_srv, "busy", False)).start()
    t0 = time.monotonic()
    llm_mod.llm.free_vram_for_whisper()
    assert time.monotonic() - t0 >= 0.5                          # waited until the model was free
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu


def test_free_vram_stop_while_waiting_raises_jobstopped(llm_srv, monkeypatch):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.busy = True
    with pytest.raises(JobStopped):
        llm_mod.llm.free_vram_for_whisper(should_stop=lambda: True)
    assert llm_mod.llm.full_gpu


def test_free_vram_silent_server_resets_flag_after_retries(llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_SILENT_SECONDS", 0.6)
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.models = None                                        # the server does not answer
    llm_mod.llm.free_vram_for_whisper()
    assert not llm_mod.llm.full_gpu and llm_srv.scripts == []


def test_failed_start_with_model_up_keeps_full_gpu_flag(llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 1                                       # the script returned an error, but the server came up
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure(full_gpu=True)
    assert llm_mod.llm.full_gpu


def test_enter_summary_phase_whisper_still_busy_no_full_gpu(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(models_mod, "manager", SimpleNamespace(
        unload=lambda *a, **k: [], status=lambda: {"large-v3": {"loaded": True}}))
    monkeypatch.setattr(llm_mod.llm, "ensure", lambda full_gpu=False: calls.append(full_gpu))
    runners.enter_summary_phase({"id": "x"})
    assert calls == [False]


def test_stop_last_deferred_job_unloads_text_model(ws, local_env, wait_for):
    _idle_worker(ws)
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"s1.mp3": ev1, "s2.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "s1.mp3")
    j2, e2 = enqueue_local(ws, local_env, "s2.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    worker_mod.stop(j2["id"])                                    # the second one is not transcribed yet — removed
    ev2.set()
    wait_for(lambda: j1["status"] == "done", timeout=10)
    local_env.unloads.clear()
    j3, e3 = enqueue_local(ws, local_env, "s3.mp3")
    assert e3.wait(10)
    assert local_env.unloads == [1]


def test_url_batch_without_md_summarises_each_item_right_away(ws, url_env, monkeypatch):
    order = _order_spy(monkeypatch, url_env)
    url_env.items = url_items("a.mp4", "b.mp4")
    job, ev = ws.enqueue_url_job("https://example.com/list", "large-v3", ["srt"], "ru", "transcribe", None,
                                 None, True, False, summary=True, summary_lang="ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert [o[0] for o in order] == ["tr", "sum", "tr", "sum"]   # without .md — as before, no second phase
    assert url_env.llm.start_args == []


def test_free_vram_short_silence_is_not_treated_as_stopped(llm_srv, monkeypatch):
    """The model may still be loading after a failed start: a short silence — wait, do not give away VRAM."""
    monkeypatch.setattr(llm_mod, "LLM_SILENT_SECONDS", 5)
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.models = None
    threading.Timer(0.8, lambda: setattr(llm_srv, "models", [llm_mod.LLM_MODEL])).start()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu  # got an answer and unloaded
