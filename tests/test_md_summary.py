"""Summary from a ready .md: file checks, upload (POST /v1/summary/md), a kind="md" job in the queue,
a batch of several .md files (Whisper unloaded, the model fully on GPU), errors and rerun."""
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
from app import config
from app.files import uploads
from app.jobs import md_summary, worker as worker_mod

from test_summary import (  # fixtures and helpers of the same tests
    _idle_worker, asgi_call, llm_srv, local_env, multipart, real_runners)

MD = "# Лекция\n\nПро агентов и RAG.\n".encode("utf-8")


# ------------------------------------------------------------ read_md

def test_read_md_ok_and_bom(tmp_path):
    p = tmp_path / "a.md"
    p.write_bytes(b"\xef\xbb\xbf" + MD)
    assert md_summary.read_md(p).startswith("# Лекция")


@pytest.mark.parametrize("data,msg", [(b"", "пустой"), (b"  \n\t", "пустой"), (b"\xff\xfe\x00bad", "UTF-8")])
def test_read_md_rejects_bad_files(tmp_path, data, msg):
    p = tmp_path / "a.md"
    p.write_bytes(data)
    with pytest.raises(md_summary.MdError, match=msg):
        md_summary.read_md(p)


def test_read_md_missing_and_too_big(tmp_path, monkeypatch):
    with pytest.raises(md_summary.MdError, match="не найден"):
        md_summary.read_md(tmp_path / "nope.md")
    p = tmp_path / "big.md"
    p.write_bytes(b"x" * 2000)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 1000)
    with pytest.raises(md_summary.MdError, match="больше"):
        md_summary.read_md(p)


# ------------------------------------------------------------ uploads.save_upload

def test_save_upload_unique_name_and_size_limit(tmp_path):
    uf = SimpleNamespace(filename="../x/Лекция.md", file=io.BytesIO(MD))
    a = uploads.save_upload(uf, tmp_path)
    assert a.parent == tmp_path and a.read_bytes() == MD          # the path in the name is dropped
    b = uploads.save_upload(SimpleNamespace(filename="Лекция.md", file=io.BytesIO(MD)), tmp_path)
    assert b != a and b.is_file()                                 # a same-named one gets a time suffix
    with pytest.raises(uploads.UploadTooLarge):
        uploads.save_upload(SimpleNamespace(filename="big.md", file=io.BytesIO(b"x" * 50)), tmp_path, max_bytes=10)
    assert not (tmp_path / "big.md").exists()                     # the partially uploaded file is deleted


# ------------------------------------------------------------ endpoint

def post_md(ws, files, **fields):
    body, ctype = multipart(fields, files=[("files", n, d) for n, d in files])
    return asgi_call(ws, "POST", "/v1/summary/md", multipart=(body, ctype))


def test_endpoint_one_md_queues_summary_job(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    r = post_md(ws, [("Лекция 1.md", MD)], summary_lang="ru")
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert job["kind"] == "md" and job["summary"] is True and job["task"] == "summary"
    assert "summary_deferred" not in job                          # one file — not a batch
    assert Path(job["path"]).name == "Лекция 1.md" and Path(job["path"]).read_bytes() == MD


def test_endpoint_several_md_are_a_batch(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    r = post_md(ws, [("a.md", MD), ("b.md", MD)])
    assert r["status"] == 200
    assert [j.get("summary_deferred") for j in r["json"]["jobs"]] == [True, True]


@pytest.mark.parametrize("files,msg", [([("a.mp3", b"ID3")], "Только файлы .md"),
                                       ([("a.md", MD), ("b.md", b"")], "пустой")])
def test_endpoint_rejects_and_keeps_nothing(ws, monkeypatch, tmp_path, files, msg):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    r = post_md(ws, files)
    assert r["status"] == 400 and msg in r["body"].decode("utf-8")
    assert not list((tmp_path / "inbox").rglob("*.md"))           # files saved by the request are deleted
    assert not ws.JOBS


def test_endpoint_requires_api_key(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(config, "API_KEY", "k")
    assert post_md(ws, [("a.md", MD)])["status"] == 401


# ------------------------------------------------------------ execution by the worker

def enqueue_md(env, name, data=MD, deferred=False):
    p = env.tmp / name
    p.write_bytes(data)
    return md_summary.enqueue_md_summary(p, env.tmp, "ru", deferred=deferred)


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


def test_upload_endpoint_same_names_in_one_request_all_kept(ws, monkeypatch, tmp_path):
    """Shared save_upload: /v1/upload with three same-named files — three different files and three jobs."""
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    body, ctype = multipart({"formats": "md"}, files=[("files", "a.wav", b"one"), ("files", "a.wav", b"two"),
                                                      ("files", "a.wav", b"three")])
    r = asgi_call(ws, "POST", "/v1/upload", multipart=(body, ctype))
    assert r["status"] == 200
    paths = [Path(j["path"]) for j in r["json"]["jobs"]]
    assert len(set(paths)) == 3 and sorted(p.read_bytes() for p in paths) == [b"one", b"three", b"two"]
    assert paths[0].name == "a.wav" and all(p.suffix == ".wav" for p in paths)


def test_md_batch_job_prepares_gpu_and_clears_flag_when_done(ws, local_env):
    """The batch flag is cleared only when done: after a restart in the middle of the job the GPU is prepared again."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "a.md", deferred=True)
    assert ev.wait(10) and job["status"] == "done"
    assert "summary_deferred" not in job and local_env.mgr.unloads >= 1
