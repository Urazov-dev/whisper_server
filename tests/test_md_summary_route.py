"""app/jobs/md_summary_route.py: POST /v1/summary/md — names, size limits, batches, auth."""
import threading
from datetime import datetime
from pathlib import Path

import pytest

from app import config
from app.files import uploads
from app.jobs import md_summary
from helpers import MD, asgi_call, multipart


def post_md(ws, files, **fields):
    body, ctype = multipart(fields, files=[("files", n, d) for n, d in files])
    return asgi_call(ws, "POST", "/v1/summary/md", multipart=(body, ctype))


def fixed_clock(monkeypatch):
    """The time suffix is deterministic: 10:00:00 for all requests of the test."""
    class FixedDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 9, 10, 0, 0)
    monkeypatch.setattr(uploads, "datetime", FixedDT)


def set_inbox(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return tmp_path / "inbox"


def no_files(folder):
    """Day folders may remain (day_dir creates them); what matters is that no file is saved."""
    return not folder.exists() or not any(p.is_file() for p in folder.rglob("*"))


def post_raw(ws, files, fields=None):
    body, ctype = multipart(fields or {}, files=files)
    return asgi_call(ws, "POST", "/v1/summary/md", multipart=(body, ctype))


# ---------------------------------------------------------------- summary from a ready .md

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


# ---------------------------------------------------------------- summary from a ready .md

def test_upper_case_extension_accepted(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("LEC.MD", MD)])
    assert r["status"] == 200, r["body"]
    assert Path(r["json"]["jobs"][0]["path"]).name == "LEC.MD"


def test_cyrillic_and_spaces_in_name_kept_as_is(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    name = "Лекция 1 (черновик) №2.md"
    r = post_md(ws, [(name, MD)])
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert Path(job["path"]).name == name and Path(job["path"]).read_bytes() == MD


def test_windows_path_in_filename_is_cut_to_name(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("..\\..\\evil\\lec.md", MD)])
    assert r["status"] == 200, r["body"]
    p = Path(r["json"]["jobs"][0]["path"])
    assert p.name == "lec.md" and p.parent.parent == inbox   # inside the day folder, not above INBOX


@pytest.mark.parametrize("name", ["notes.md.mp3", "lec.mdx", "lec.md.", "lec.md/evil.mp3", "lec.md "])
def test_names_that_only_look_like_md_rejected(ws, monkeypatch, tmp_path, name):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("ok.md", MD), (name, MD)])
    assert r["status"] == 400, name
    assert no_files(inbox) and not ws.JOBS


def test_bare_dot_md_name_keeps_md_suffix(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [(".md", MD)])
    assert r["status"] == 200, r["body"]
    assert Path(r["json"]["jobs"][0]["path"]).suffix == ".md"


def test_same_name_in_two_requests_no_overwrite(ws, monkeypatch, tmp_path):
    """The same file again in a separate request: the second does not overwrite the first, it gets a time suffix."""
    set_inbox(monkeypatch, tmp_path)
    fixed_clock(monkeypatch)
    a = post_md(ws, [("lec.md", b"# first\n")])["json"]["jobs"][0]
    b = post_md(ws, [("lec.md", b"# second\n")])["json"]["jobs"][0]
    assert a["path"] != b["path"]
    assert Path(a["path"]).read_bytes() == b"# first\n"
    assert Path(b["path"]).read_bytes() == b"# second\n"
    assert Path(b["path"]).name == "lec_100000.md"


def test_three_same_name_files_in_one_request_none_overwritten(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    fixed_clock(monkeypatch)
    r = post_md(ws, [("a.md", b"# one\n"), ("a.md", b"# two\n"), ("a.md", b"# three\n")])
    assert r["status"] == 200, r["body"]
    contents = [Path(j["path"]).read_bytes() for j in r["json"]["jobs"]]
    assert contents == [b"# one\n", b"# two\n", b"# three\n"]


def test_second_file_too_large_keeps_nothing(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 2 * uploads.CHUNK)  # 2 MB limit
    r = post_md(ws, [("a.md", MD), ("b.md", b"x" * (2 * uploads.CHUNK + 1))])
    assert r["status"] == 400 and "больше" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS                         # both the first and the partial one are deleted


def test_size_limit_boundary_exact_ok_plus_one_rejected(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 40)
    assert post_md(ws, [("ok.md", b"#" * 40)])["status"] == 200
    bad = post_md(ws, [("big.md", b"#" * 41)])
    assert bad["status"] == 400 and "больше" in bad["body"].decode("utf-8")
    assert not list(inbox.rglob("big.md"))


def test_non_utf8_second_file_removes_first(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("a.md", MD), ("b.md", b"\xff\xfe\x00")])
    assert r["status"] == 400 and "UTF-8" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS


def test_valid_md_then_audio_in_batch_keeps_nothing(ws, monkeypatch, tmp_path):
    """Extensions are checked before saving: no file of the batch stays on disk."""
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("a.md", MD), ("b.mp3", b"ID3")])
    assert r["status"] == 400 and "b.mp3" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS


def test_no_file_part_is_422_not_500(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    assert post_raw(ws, [], {"summary_lang": "ru"})["status"] == 422


@pytest.mark.parametrize("sent,expect", [(None, "en"), ("ru", "ru"), ("xx", "en"), ("", "en")])
def test_summary_lang_default_and_unknown_fall_back_to_en(ws, monkeypatch, tmp_path, sent, expect):
    set_inbox(monkeypatch, tmp_path)
    fields = {} if sent is None else {"summary_lang": sent}
    r = post_raw(ws, [("files", "a.md", MD)], fields)
    assert r["status"] == 200, r["body"]
    assert r["json"]["jobs"][0]["summary_lang"] == expect


def test_api_key_missing_keeps_nothing(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "API_KEY", "secret")
    r = post_raw(ws, [("files", "a.md", MD)])  # no Authorization header
    assert r["status"] == 401
    assert no_files(inbox) and not ws.JOBS


def test_parallel_uploads_with_distinct_names_all_kept(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    results, lock = [], threading.Lock()

    def go(i):
        r = post_md(ws, [(f"lec {i}.md", MD + str(i).encode())])
        with lock:
            results.append(r)
    threads = [threading.Thread(target=go, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert [r["status"] for r in results] == [200] * 5
    assert len({j["id"] for r in results for j in r["json"]["jobs"]}) == 5
    assert len(list(inbox.rglob("lec *.md"))) == 5
