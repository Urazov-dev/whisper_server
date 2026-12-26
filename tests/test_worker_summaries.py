"""app/jobs/worker.py and the job services: summaries: deferred ones, those of a ready .md, rerun and stop-all with them."""

import json
import threading
import time
from pathlib import Path

from app.jobs import md_summary, store, worker as worker_mod
from app.transcription import models as models_mod, transcribe as transcribe_mod
from helpers import (
    FakeManager_summary,
    _idle_worker,
    asgi_call,
    deferred_job,
    enqueue_local,
    enqueue_md,
    fake_transcribe_summary,
    gate,
    hold_audio,
    llm_srv,
    local_env,
    md_file,
    parked,
    put_job,
    real_runners,
)
from worker_helpers import job


def hold_chat(llm):
    """The summary is held at the start of the llama-server stream until the test releases it. Returns (entered, release)."""
    entered, release = threading.Event(), threading.Event()

    def hook():
        entered.set()
        release.wait(10)

    llm.before_stream = hook
    return entered, release


def _wait_worker_idle(ws):
    """The shared worker may still be finishing the previous test's job — wait so it has no effect."""
    for _ in range(200):
        if not any(j["status"] in ("running", "queued") for j in ws.JOBS.values()):
            break
        time.sleep(0.05)
    time.sleep(0.3)  # the worker may have marked the job done but not yet reached the unload in finally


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


def test_plain_job_between_summary_jobs_is_transcribed_before_summaries(ws, local_env, monkeypatch):
    """Queue: alpha(summary), beta(summary), plain(no summary). The alpha summary does not start until plain is transcribed."""
    _idle_worker(ws)
    local_env.unloads.clear()
    base = fake_transcribe_summary(local_env.gates, local_env.calls)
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
    assert snap.get("llm_before_plain") == []  # summaries have not started yet
    names = [c.split(" ", 2)[2] for c in local_env.calls]
    assert names == ["alpha.mp3", "beta.mp3", "plain.mp3"]  # transcription: all of them, summaries later
    assert "summary_deferred" not in ja and "summary_deferred" not in jb
    assert all(any(Path(x).name.startswith("summary_") for x in j["outputs"]) for j in (ja, jb))


def test_stop_last_deferred_job_unloads_text_model(ws, local_env, wait_for):
    _idle_worker(ws)
    ev1, ev2 = threading.Event(), threading.Event()
    local_env.gates.update({"s1.mp3": ev1, "s2.mp3": ev2})
    j1, e1 = enqueue_local(ws, local_env, "s1.mp3")
    j2, e2 = enqueue_local(ws, local_env, "s2.mp3")
    ev1.set()
    wait_for(lambda: j1.get("summary_deferred") and j1["status"] == "queued", msg="first deferred")
    worker_mod.stop(j2["id"])  # the second one is not transcribed yet — removed
    ev2.set()
    wait_for(lambda: j1["status"] == "done", timeout=10)
    local_env.unloads.clear()
    j3, e3 = enqueue_local(ws, local_env, "s3.mp3")
    assert e3.wait(10)
    assert local_env.unloads == [1]


def test_stop_queued_md_never_runs(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_s.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "skip.md"), local_env.tmp, "ru")
    r = asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    assert r["status"] == 200 and r["json"]["was"] == "queued"
    assert job["status"] == "stopped"
    gate.set()
    time.sleep(0.3)  # the worker will reach the removed job
    assert job["status"] == "stopped"
    assert not (local_env.tmp / "summary_skip.md").exists()
    assert local_env.llm.requests == []


def test_stop_running_md_writes_nothing_and_unloads(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "stop_me.md")
    assert entered.wait(10)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")["status"] == 200
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped", job.get("error")
    assert not (local_env.tmp / "summary_stop_me.md").exists()
    assert local_env.mgr.unloads >= 1 and local_env.unloads == [1]


def test_stop_then_rerun_md_makes_summary(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "again.md")
    assert entered.wait(10)
    asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped"
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert (local_env.tmp / "summary_again.md").is_file()


def test_rerun_keeps_asked_summary_language(ws, local_env, wait_for):
    """A rerun keeps the language asked for (en), even when the .md header says ru."""
    _idle_worker(ws)
    p = md_file(local_env.tmp, "rr.md", "---\nlanguage: ru\n---\n# Лекция\n\nтекст\n".encode("utf-8"))
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "en")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert job["summary_target"] == "en" and job["summary_lang"] == "en"


def test_delete_done_md_with_files_removes_summary_keeps_source(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "del.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_del.md"
    assert summary.is_file()
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["deleted"] == 1
    assert not summary.exists()
    assert Path(job["path"]).is_file()  # the uploaded .md is left alone (like the audio source)
    assert job["id"] not in ws.JOBS


def test_delete_done_md_without_files_keeps_summary(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "keep.md")
    assert ev.wait(10) and job["status"] == "done"
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}")
    assert r["status"] == 200 and r["json"]["deleted"] == 0
    assert (local_env.tmp / "summary_keep.md").is_file()


def test_delete_queued_md_with_files_removes_nothing(ws, local_env, parked):
    _idle_worker(ws)
    p = md_file(local_env.tmp, "qdel.md")
    job, _ = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["was"] == "queued" and r["json"]["deleted"] == 0
    assert p.is_file() and job["id"] not in ws.JOBS


def test_delete_running_md_with_files_removes_old_summary_after_stop(ws, local_env, wait_for):
    """Rerun of a finished job, ✕ with files during the run: the previous summary is removed after the stop."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "rdel.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_rdel.md"
    assert summary.is_file()
    entered, release = hold_chat(local_env.llm)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    assert entered.wait(10)
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["pending"] is True
    release.set()
    local_env.llm.before_stream = None
    wait_for(lambda: job["id"] not in ws.JOBS, timeout=10, msg="removed after stop")
    assert not summary.exists()
    assert Path(job["path"]).is_file()


def test_stop_all_with_running_and_queued_md(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    j1, e1 = enqueue_md(local_env, "sa1.md")
    assert entered.wait(10)
    # the second is queued behind the first (the worker is busy with the first)
    j2, _ = md_summary.enqueue_md_summary(md_file(local_env.tmp, "sa2.md"), local_env.tmp, "ru", deferred=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopping"] == [j1["id"]] and r["json"]["stopped"] == [j2["id"]]
    assert local_env.mgr.unloads == 0 and local_env.unloads == []  # the worker unloads when it stops the running one
    release.set()
    local_env.llm.before_stream = None
    assert e1.wait(10) and j1["status"] == "stopped"
    wait_for(lambda: local_env.unloads == [1], timeout=10, msg="single LLM unload")
    assert local_env.mgr.unloads == 1
    assert not (local_env.tmp / "summary_sa1.md").exists() and not (local_env.tmp / "summary_sa2.md").exists()


def test_stop_all_queued_md_batch_unloads_once(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    fm = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", fm)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    jobs = [
        md_summary.enqueue_md_summary(md_file(tmp_path, n), tmp_path, "ru", deferred=True)[0]
        for n in ("b1.md", "b2.md", "b3.md")
    ]
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert sorted(r["json"]["stopped"]) == sorted(j["id"] for j in jobs)
    assert unloads == [1] and fm.unloads == 1


def test_stop_last_deferred_md_unloads_llm_only_when_last(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    a = md_summary.enqueue_md_summary(md_file(tmp_path, "s1.md"), tmp_path, "ru", deferred=True)[0]
    b = md_summary.enqueue_md_summary(md_file(tmp_path, "s2.md"), tmp_path, "ru", deferred=True)[0]
    assert asgi_call(ws, "POST", f"/v1/jobs/{a['id']}/stop")["status"] == 200
    assert unloads == []  # b still waits for the batch summary
    assert asgi_call(ws, "POST", f"/v1/jobs/{b['id']}/stop")["status"] == 200
    assert unloads == [1]  # the last deferred one is removed — the model is unloaded


def test_rerun_clears_summary_error(ws):
    put_job(ws, id="rr1", status="stopped", summary=True, summary_error="старая ошибка")
    r = asgi_call(ws, "POST", "/v1/jobs/rr1/rerun")
    assert r["status"] == 200
    assert "summary_error" not in ws.JOBS["rr1"]


def test_stop_all_without_running_job_unloads_llm(ws, monkeypatch):
    _wait_worker_idle(ws)
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sq1", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopped"] == ["sq1"] and r["json"]["stopping"] == []
    assert calls == [1]
    assert mgr.unloads == 1


def test_stop_all_with_running_job_defers_unload_to_worker(ws, monkeypatch):
    mgr = FakeManager_summary()
    monkeypatch.setattr(models_mod, "manager", mgr)
    calls = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: calls.append(1))
    put_job(ws, id="sr1", status="running", summary=True, stage="делаю саммари: x")
    put_job(ws, id="sq2", status="queued", summary=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["json"]["stopping"] == ["sr1"] and r["json"]["stopped"] == ["sq2"]
    assert ws.JOBS["sr1"]["stop_requested"] is True
    assert calls == [] and mgr.unloads == 0  # the worker unloads when it stops the summary
