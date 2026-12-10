"""Offline edge cases of the state file adapter (app.jobs.state_file) and of its use in app.jobs.store.

Everything works on tmp_path. The replace and the retry pause are faked inside state_file only
(a fake module object): the global time.sleep and os.replace are never patched, because background
threads of the test session use them too (see PROJECT_CONTEXT.md §14)."""
import ast
import json
import logging
import os
import queue
from datetime import datetime
from pathlib import Path

import pytest

from app import config
from app.jobs import state_file, store


class FakeTime:
    """Stands in for the time module inside state_file: records the pauses instead of sleeping."""

    def __init__(self):
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)


class FlakyReplace:
    """Fails the first `failures` calls with the error from `make_exc`, then does the real os.replace."""

    def __init__(self, failures, make_exc):
        self.failures = failures
        self.make_exc = make_exc
        self.calls = 0

    def __call__(self, src, dst):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.make_exc()
        os.replace(src, dst)  # the real function: os.replace itself is not patched


@pytest.fixture
def fake_time(monkeypatch):
    """Replaces the time module as seen by state_file only."""
    ft = FakeTime()
    monkeypatch.setattr(state_file, "time", ft)
    return ft


@pytest.fixture
def store_state(monkeypatch, tmp_path):
    """store.py pointed at its own state file and an empty queue; JOBS is restored afterwards."""
    path = tmp_path / "jobs_state.json"
    monkeypatch.setattr(config, "STATE_FILE", str(path))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(store, "_state_unread", False)
    monkeypatch.setattr(store, "_state_held_logged", False)
    with store.JOBS_LOCK:
        before = dict(store.JOBS)
        store.JOBS.clear()
    yield path
    with store.JOBS_LOCK:
        store.JOBS.clear()
        store.JOBS.update(before)


def make_job(jid, status="queued", **kw):
    job = {"id": jid, "status": status, "path": f"C:\\media\\{jid}.mp3", "created": "2026-12-01T10:00:00"}
    job.update(kw)
    return job


def permission_error():
    return PermissionError(13, "Access is denied", None, 5)


# ---------------------------------------------------------------- round trip and reading

def test_round_trip_keeps_cyrillic_as_text(tmp_path):
    path = str(tmp_path / "jobs_state.json")
    jobs = [make_job("a1", path="C:\\Записи\\интервью.mp3", error="ошибка: файл занят")]
    state_file.write_jobs(path, jobs, "2026-12-01T10:00:00")
    raw = Path(path).read_text(encoding="utf-8")
    # ensure_ascii=False: the Cyrillic is written as is, not as \u escapes
    assert "интервью" in raw
    assert "\\u" not in raw
    assert state_file.read_jobs(path) == jobs


def test_round_trip_emoji_and_long_text(tmp_path):
    path = str(tmp_path / "jobs_state.json")
    long_name = "я" * 20000 + "🎙️" * 50
    jobs = [make_job("e1", error=long_name)]
    state_file.write_jobs(path, jobs, "2026-12-01T10:00:00")
    assert state_file.read_jobs(path) == jobs


def test_write_stores_version_and_saved_time(tmp_path):
    path = str(tmp_path / "jobs_state.json")
    state_file.write_jobs(path, [], "2026-12-01T10:00:00")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data == {"version": 1, "saved": "2026-12-01T10:00:00", "jobs": []}


def test_read_jobs_missing_file_returns_none(tmp_path):
    assert state_file.read_jobs(str(tmp_path / "no_such.json")) is None


def test_read_jobs_missing_jobs_key_returns_empty_list(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text('{"version": 1}', encoding="utf-8")
    assert state_file.read_jobs(str(path)) == []


@pytest.mark.parametrize("content", [
    "{not json",
    "",
    "   ",
    '{"version": 1, "jobs": [',
])
def test_read_jobs_broken_json_raises(tmp_path, content):
    path = tmp_path / "jobs_state.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):  # json.JSONDecodeError is a ValueError
        state_file.read_jobs(str(path))


@pytest.mark.parametrize("jobs_value", ['"abc"', "{}", "null", "42"])
def test_read_jobs_jobs_not_a_list_raises(tmp_path, jobs_value):
    path = tmp_path / "jobs_state.json"
    path.write_text('{"version": 1, "jobs": ' + jobs_value + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="not a list"):
        state_file.read_jobs(str(path))


def test_read_jobs_top_level_list_raises(tmp_path):
    # a JSON list has no .get(): the file is broken for this adapter and must raise (not return jobs)
    path = tmp_path / "jobs_state.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(Exception):
        state_file.read_jobs(str(path))


def test_read_jobs_top_level_null_raises(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text("null", encoding="utf-8")
    with pytest.raises(Exception):
        state_file.read_jobs(str(path))


def test_read_jobs_crlf_file(tmp_path):
    # a file edited by hand on Windows has CRLF line endings: still valid JSON
    path = tmp_path / "jobs_state.json"
    text = json.dumps({"version": 1, "jobs": [make_job("c1")]}, ensure_ascii=False, indent=2)
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert state_file.read_jobs(str(path)) == [make_job("c1")]


def test_path_with_spaces_and_cyrillic_folder(tmp_path):
    folder = tmp_path / "мои записи 2026"
    folder.mkdir()
    path = str(folder / "jobs state.json")
    state_file.write_jobs(path, [make_job("s1")], "2026-12-01T10:00:00")
    assert state_file.read_jobs(path) == [make_job("s1")]
    assert not Path(path + ".tmp").exists()


def test_write_overwrites_previous_state(tmp_path):
    path = str(tmp_path / "jobs_state.json")
    state_file.write_jobs(path, [make_job("old")], "t1")
    state_file.write_jobs(path, [make_job("new")], "t2")
    assert [j["id"] for j in state_file.read_jobs(path)] == ["new"]


def test_write_leaves_no_tmp_after_success(tmp_path):
    path = str(tmp_path / "jobs_state.json")
    state_file.write_jobs(path, [make_job("t1")], "t")
    assert not Path(path + ".tmp").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jobs_state.json"]


def test_write_into_missing_folder_raises_and_creates_nothing(tmp_path):
    path = str(tmp_path / "no_folder" / "jobs_state.json")
    with pytest.raises(FileNotFoundError):
        state_file.write_jobs(path, [], "t")
    assert not Path(path).exists()


def test_write_unserializable_job_raises_before_touching_disk(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text('{"version": 1, "jobs": []}', encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        state_file.write_jobs(str(path), [{"id": "x", "bad": {1, 2}}], "t")
    # the previous file is intact and no tmp file was created
    assert path.read_text(encoding="utf-8") == before
    assert not Path(str(path) + ".tmp").exists()


# ---------------------------------------------------------------- quarantine

def test_quarantine_renames_broken_file_to_bad(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text("{broken", encoding="utf-8")
    state_file.quarantine(str(path))
    assert not path.exists()
    assert (tmp_path / "jobs_state.json.bad").read_text(encoding="utf-8") == "{broken"


def test_quarantine_missing_file_is_ignored(tmp_path):
    path = tmp_path / "jobs_state.json"
    state_file.quarantine(str(path))  # must not raise
    assert not (tmp_path / "jobs_state.json.bad").exists()


def test_quarantine_replaces_older_bad_file(tmp_path):
    path = tmp_path / "jobs_state.json"
    (tmp_path / "jobs_state.json.bad").write_text("old bad", encoding="utf-8")
    path.write_text("new broken", encoding="utf-8")
    state_file.quarantine(str(path))
    assert (tmp_path / "jobs_state.json.bad").read_text(encoding="utf-8") == "new broken"


def test_quarantine_failure_is_ignored(monkeypatch, tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text("{broken", encoding="utf-8")

    def denied(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(state_file, "_replace", denied)  # the global os.replace is not touched
    state_file.quarantine(str(path))  # swallowed, the file stays where it is
    assert path.exists()


# ---------------------------------------------------------------- replace retries

def test_transient_permission_error_is_retried(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    flaky = FlakyReplace(2, permission_error)
    monkeypatch.setattr(state_file, "_replace", flaky)
    state_file.write_jobs(path, [make_job("r1")], "t")
    assert flaky.calls == 3
    assert fake_time.sleeps == [0.08, 0.08]
    assert [j["id"] for j in state_file.read_jobs(path)] == ["r1"]


def test_transient_winerror_on_plain_oserror_is_retried(monkeypatch, fake_time, tmp_path):
    # WinError 32 (sharing violation) may come as a plain OSError with winerror set
    path = str(tmp_path / "jobs_state.json")
    flaky = FlakyReplace(1, lambda: OSError(16, "sharing violation", None, 32))
    monkeypatch.setattr(state_file, "_replace", flaky)
    state_file.write_jobs(path, [], "t")
    assert flaky.calls == 2
    assert fake_time.sleeps == [0.08]


def test_gives_up_after_five_attempts_and_raises(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    flaky = FlakyReplace(10**6, permission_error)
    monkeypatch.setattr(state_file, "_replace", flaky)
    with pytest.raises(PermissionError):
        state_file.write_jobs(path, [], "t")
    assert flaky.calls == 5
    assert len(fake_time.sleeps) == 4  # no pause after the last attempt


def test_non_transient_oserror_is_not_retried(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    flaky = FlakyReplace(10**6, lambda: OSError(28, "No space left on device"))
    monkeypatch.setattr(state_file, "_replace", flaky)
    with pytest.raises(OSError, match="No space"):
        state_file.write_jobs(path, [], "t")
    assert flaky.calls == 1
    assert fake_time.sleeps == []


def test_file_not_found_on_replace_is_not_retried(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    flaky = FlakyReplace(10**6, lambda: FileNotFoundError(2, "No such file", None, 2))
    monkeypatch.setattr(state_file, "_replace", flaky)
    with pytest.raises(FileNotFoundError):
        state_file.write_jobs(path, [], "t")
    assert flaky.calls == 1


def test_write_failure_keeps_previous_file(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    state_file.write_jobs(path, [make_job("keep")], "t1")
    before = Path(path).read_text(encoding="utf-8")
    monkeypatch.setattr(state_file, "_replace", FlakyReplace(10**6, lambda: OSError(28, "full")))
    with pytest.raises(OSError):
        state_file.write_jobs(path, [make_job("new")], "t2")
    assert Path(path).read_text(encoding="utf-8") == before


# ---------------------------------------------------------------- store uses the adapter

def test_store_has_no_file_writing_code_left():
    # the retry helper and the json import moved to state_file; store must not keep its own copies
    assert not hasattr(store, "_replace_with_retry")
    assert not hasattr(store, "json")
    tree = ast.parse(Path(store.__file__).read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "dumps" not in names
    assert "replace" not in names
    assert "fsync" not in names


def test_save_jobs_goes_through_state_file(monkeypatch, store_state):
    calls = []
    monkeypatch.setattr(state_file, "write_jobs", lambda path, jobs, saved: calls.append((path, jobs, saved)))
    with store.JOBS_LOCK:
        store.JOBS["q1"] = make_job("q1", status="done")
        store.JOBS["r1"] = make_job("r1", status="removed")  # not persisted
    store.save_jobs()
    assert len(calls) == 1
    path, jobs, saved = calls[0]
    assert path == str(store_state)
    assert [j["id"] for j in jobs] == ["q1"]
    assert isinstance(saved, str) and saved


def test_save_then_restore_round_trip(store_state):
    with store.JOBS_LOCK:
        store.JOBS["d1"] = make_job("d1", status="done", outputs=["C:\\out\\ж.md"])
    store.save_jobs()
    with store.JOBS_LOCK:
        store.JOBS.clear()
    assert store.restore_jobs() == 0  # done job comes back, nothing to resume
    with store.JOBS_LOCK:
        assert store.JOBS["d1"]["outputs"] == ["C:\\out\\ж.md"]


def test_save_jobs_logs_and_does_not_raise_when_folder_missing(store_state, caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "missing_dir" / "jobs_state.json"))
    with store.JOBS_LOCK:
        store.JOBS["q1"] = make_job("q1")
    with caplog.at_level(logging.ERROR, logger="whisper"):
        store.save_jobs()  # must not raise outward
    assert "Cannot save job state" in caplog.text


def test_restore_missing_file_returns_zero_without_bad(store_state):
    assert not store_state.exists()
    assert store.restore_jobs() == 0
    assert not Path(str(store_state) + ".bad").exists()


def test_restore_empty_jobs_list_returns_zero_and_keeps_file(store_state):
    store_state.write_text('{"version": 1, "jobs": []}', encoding="utf-8")
    assert store.restore_jobs() == 0
    assert store_state.exists()
    assert not Path(str(store_state) + ".bad").exists()


@pytest.mark.parametrize("content", [
    "{broken json",
    '{"version": 1, "jobs": "not a list"}',
    "[1, 2]",
])
def test_restore_broken_file_is_quarantined(store_state, caplog, content):
    store_state.write_text(content, encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert not store_state.exists()
    bad = Path(str(store_state) + ".bad")
    assert bad.read_text(encoding="utf-8") == content
    assert "renaming it to .bad" in caplog.text


def test_restore_skips_non_dict_and_bad_ids_but_resumes_queued(store_state):
    saved = [
        "junk",
        {"id": 5, "status": "queued"},          # id is not a string
        make_job("ok1", status="queued"),
        make_job("ok2", status="running"),       # interrupted: resumed
    ]
    store_state.write_text(json.dumps({"version": 1, "jobs": saved}, ensure_ascii=False), encoding="utf-8")
    assert store.restore_jobs() == 2
    with store.JOBS_LOCK:
        assert set(store.JOBS) == {"ok1", "ok2"}
        assert store.JOBS["ok2"]["resumed"] == 1
    assert store.JOB_QUEUE.qsize() == 2


# ---------------------------------------------------------------- read retries (state_file._read_text patched)

class FlakyRead:
    """Stands in for state_file._read_text: raises `make_exc()` for the first `failures` calls, then returns text."""

    def __init__(self, failures, make_exc, text):
        self.failures = failures
        self.make_exc = make_exc
        self.text = text
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.make_exc()
        return self.text


def locked_error():
    return PermissionError(13, "The process cannot access the file", None, 32)


def saved_text(*jobs):
    return json.dumps({"version": 1, "saved": "t", "jobs": list(jobs)}, ensure_ascii=False)


def test_read_transient_errors_then_success_returns_jobs(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(3, locked_error, saved_text(make_job("r1")))
    monkeypatch.setattr(state_file, "_read_text", flaky)
    assert [j["id"] for j in state_file.read_jobs(path)] == ["r1"]
    assert flaky.calls == 4
    assert fake_time.sleeps == [0.2, 0.2, 0.2]


def test_read_succeeds_on_last_attempt(monkeypatch, fake_time, tmp_path):
    # 9 failures out of 10 attempts: the 10th attempt is still used
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(9, locked_error, saved_text(make_job("last")))
    monkeypatch.setattr(state_file, "_read_text", flaky)
    assert [j["id"] for j in state_file.read_jobs(path)] == ["last"]
    assert flaky.calls == 10
    assert len(fake_time.sleeps) == 9


def test_read_gives_up_after_ten_attempts_and_raises_oserror(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(10**6, locked_error, "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with pytest.raises(PermissionError):
        state_file.read_jobs(path)
    assert flaky.calls == 10
    assert len(fake_time.sleeps) == 9  # no pause after the last attempt


def test_read_winerror_sharing_violation_is_retried(monkeypatch, fake_time, tmp_path):
    # WinError 32 may come as a plain OSError with winerror set, not as PermissionError
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(1, lambda: OSError(16, "sharing violation", None, 32), saved_text())
    monkeypatch.setattr(state_file, "_read_text", flaky)
    assert state_file.read_jobs(path) == []
    assert flaky.calls == 2


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_read_all_transient_winerrors_are_retried(monkeypatch, fake_time, tmp_path, winerror):
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(1, lambda: OSError(13, "locked", None, winerror), saved_text())
    monkeypatch.setattr(state_file, "_read_text", flaky)
    state_file.read_jobs(path)
    assert flaky.calls == 2


def test_read_non_transient_oserror_is_not_retried(monkeypatch, fake_time, tmp_path):
    # EIO (errno 5) without winerror is not the sharing case: raised at once
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(10**6, lambda: OSError(5, "Input/output error"), "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with pytest.raises(OSError) as exc:
        state_file.read_jobs(path)
    assert not isinstance(exc.value, ValueError)
    assert flaky.calls == 1
    assert fake_time.sleeps == []


def test_read_file_vanished_during_read_is_not_retried(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")
    flaky = FlakyRead(10**6, lambda: FileNotFoundError(2, "No such file", None, 2), "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with pytest.raises(FileNotFoundError):
        state_file.read_jobs(path)
    assert flaky.calls == 1


def test_read_decode_error_is_value_error_and_not_retried(monkeypatch, fake_time, tmp_path):
    path = str(tmp_path / "jobs_state.json")
    (tmp_path / "jobs_state.json").write_text("placeholder", encoding="utf-8")

    def bad_bytes():
        return UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    flaky = FlakyRead(10**6, bad_bytes, "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with pytest.raises(ValueError):
        state_file.read_jobs(path)
    assert flaky.calls == 1
    assert fake_time.sleeps == []


# ---------------------------------------------------------------- read: invalid bytes and top-level shapes

@pytest.mark.parametrize("raw", [
    b"\xff\xfe{\x00",                                       # UTF-16 LE start, not UTF-8
    b'{"version": 1, "jobs": [{"id": "\xd0"}]}',            # truncated multi-byte sequence inside a value
    b'{"version": 1, "jobs": [], "note": "\x80\x81"}',      # stray continuation bytes
])
def test_read_invalid_utf8_raises_value_error(tmp_path, raw):
    path = tmp_path / "jobs_state.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        state_file.read_jobs(str(path))


@pytest.mark.parametrize("content", ["[]", "[1, 2]", '"text"', "42", "true", "null"])
def test_read_top_level_not_object_raises_value_error(tmp_path, content):
    path = tmp_path / "jobs_state.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        state_file.read_jobs(str(path))


def test_read_unicode_escapes_and_emoji_in_values(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_text('{"version": 1, "jobs": [{"id": "e1", "error": "\\u0416 \\ud83c\\udf99"}]}', encoding="utf-8")
    assert state_file.read_jobs(str(path)) == [{"id": "e1", "error": "Ж 🎙"}]


def test_read_utf8_bom_state_file_is_accepted(tmp_path):
    path = tmp_path / "jobs_state.json"
    path.write_bytes(b"\xef\xbb\xbf" + saved_text(make_job("bom1")).encode("utf-8"))
    assert [j["id"] for j in state_file.read_jobs(str(path))] == ["bom1"]


# ---------------------------------------------------------------- restore_jobs: unreadable state file

def test_restore_keeps_file_on_persistent_permission_error(monkeypatch, fake_time, store_state, caplog):
    store_state.write_text(saved_text(make_job("keep1", status="queued")), encoding="utf-8")
    before = store_state.read_bytes()
    flaky = FlakyRead(10**6, locked_error, "")
    monkeypatch.setattr(state_file, "_read_text", flaky)
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert flaky.calls == 10
    assert store_state.read_bytes() == before  # untouched
    assert not Path(str(store_state) + ".bad").exists()
    assert store.JOB_QUEUE.qsize() == 0
    with store.JOBS_LOCK:
        assert store.JOBS == {}
    assert "keeping the file" in caplog.text


def test_restore_transient_lock_then_success_resumes_jobs(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("w1", status="queued"), make_job("w2", status="running")),
                           encoding="utf-8")
    real = state_file._read_text  # real read after the faked lock is released
    calls = {"n": 0}

    def locked_then_real(path):
        calls["n"] += 1
        if calls["n"] <= 4:
            raise locked_error()
        return real(path)

    monkeypatch.setattr(state_file, "_read_text", locked_then_real)
    assert store.restore_jobs() == 2
    assert calls["n"] == 5
    assert fake_time.sleeps == [0.2] * 4
    with store.JOBS_LOCK:
        assert set(store.JOBS) == {"w1", "w2"}


def test_restore_oserror_does_not_quarantine(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("n1")), encoding="utf-8")
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, lambda: OSError(5, "EIO"), ""))
    assert store.restore_jobs() == 0
    assert store_state.exists()
    assert not Path(str(store_state) + ".bad").exists()


def test_restore_invalid_utf8_is_quarantined(store_state, caplog):
    store_state.write_bytes(b'{"version": 1, "jobs": [{"id": "\xff"}]}')
    with caplog.at_level(logging.ERROR, logger="whisper"):
        assert store.restore_jobs() == 0
    assert not store_state.exists()
    assert Path(str(store_state) + ".bad").read_bytes() == b'{"version": 1, "jobs": [{"id": "\xff"}]}'
    assert "renaming it to .bad" in caplog.text


def test_restore_top_level_list_is_quarantined(store_state):
    store_state.write_text('[{"id": "x", "status": "queued"}]', encoding="utf-8")
    assert store.restore_jobs() == 0
    assert not store_state.exists()
    assert Path(str(store_state) + ".bad").exists()


def test_locked_state_is_set_aside_before_next_save(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    real = state_file._read_text
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0
    assert store_state.exists()  # not quarantined, not touched
    # the lock is released (the real reader is back); a new job is submitted before the old one was read
    monkeypatch.setattr(state_file, "_read_text", real)
    store.add_job(make_job("new1", status="queued"))
    store.save_jobs()
    kept = list(store_state.parent.glob("jobs_state.json.locked-*"))
    assert len(kept) == 1
    assert [j["id"] for j in state_file.read_jobs(str(kept[0]))] == ["old1"]
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["new1"]
    assert store._state_unread is False


def test_still_locked_state_is_not_overwritten(monkeypatch, fake_time, store_state):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    real_read, real_replace = state_file._read_text, state_file._replace
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0
    calls = []

    def held(src, dst):
        calls.append((src, dst))
        raise permission_error()

    monkeypatch.setattr(state_file, "_replace", held)
    store.add_job(make_job("new1", status="queued"))
    store.save_jobs()
    assert calls and all(src == str(store_state) and ".locked-" in dst for src, dst in calls)
    monkeypatch.setattr(state_file, "_read_text", real_read)
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["old1"]  # the save was skipped
    assert store._state_unread is True
    # the lock goes away: the next save sets the file aside and writes
    monkeypatch.setattr(state_file, "_replace", real_replace)
    store.save_jobs()
    assert len(list(store_state.parent.glob("jobs_state.json.locked-*"))) == 1
    assert [j["id"] for j in state_file.read_jobs(str(store_state))] == ["new1"]


def test_set_aside_missing_file_returns_none(tmp_path):
    assert state_file.set_aside(str(tmp_path / "jobs_state.json")) is None


def test_set_aside_picks_a_free_name_in_the_same_second(tmp_path, monkeypatch):
    class Fixed:
        @staticmethod
        def now():
            return datetime(2026, 12, 10, 3, 4, 5)

    monkeypatch.setattr(state_file, "datetime", Fixed)
    path = tmp_path / "jobs_state.json"
    names = []
    for text in ("first", "second", "third"):
        path.write_text(text, encoding="utf-8")
        names.append(Path(state_file.set_aside(str(path))).name)
    assert names == ["jobs_state.json.locked-20261210-030405", "jobs_state.json.locked-20261210-030405_2",
                     "jobs_state.json.locked-20261210-030405_3"]
    assert (tmp_path / names[0]).read_text(encoding="utf-8") == "first"
    assert not path.exists()


def test_still_locked_state_is_logged_once(monkeypatch, fake_time, store_state, caplog):
    store_state.write_text(saved_text(make_job("old1", status="queued")), encoding="utf-8")
    monkeypatch.setattr(state_file, "_read_text", FlakyRead(10**6, locked_error, ""))
    assert store.restore_jobs() == 0

    def held(src, dst):
        raise permission_error()

    monkeypatch.setattr(state_file, "_replace", held)
    caplog.clear()
    with caplog.at_level("ERROR", logger="whisper"):
        for _ in range(3):
            store.save_jobs()
    assert sum("still unreadable" in r.getMessage() for r in caplog.records) == 1
