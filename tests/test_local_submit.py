"""Edge cases of the moved local-file logic: app.files.local_files (adapter) and app.jobs.local_submit (service),
plus the 404 texts of POST /v1/local/transcribe.

Offline: worker.enqueue_job is replaced with a recorder (no queue, no model), store.prune_jobs is a spy.
Real temp folders are used for every file-system check. The endpoint is called as a function
(httpx is not installed, so TestClient is unavailable)."""
import threading
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import api as api_mod, config
from app.files import local_files
from app.jobs import local_submit, store, worker

FORMATS = ["md"]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Recorder for worker.enqueue_job and store.prune_jobs. ALLOWED_ROOTS is off (no 403 in endpoint tests)."""
    calls, prunes = [], []

    def enqueue(f, out_dir, model, formats, language, task, prompt, prompt_src, hotwords, hot_src,
                vad_filter=True, overwrite=False, source="local", batched=False, summary=False,
                summary_lang="en"):
        job = {"id": uuid.uuid4().hex[:8], "path": str(f), "output_dir": str(out_dir), "status": "queued",
               "prompt": prompt, "prompt_source": prompt_src, "hotwords": hotwords,
               "hotwords_source": hot_src, "overwrite": overwrite, "formats": formats, "source": source}
        calls.append(job)
        return job, threading.Event()

    monkeypatch.setattr(worker, "enqueue_job", enqueue)
    monkeypatch.setattr(store, "prune_jobs", lambda: prunes.append(1))
    monkeypatch.setattr(config, "ALLOWED_ROOTS", [])
    return SimpleNamespace(calls=calls, prunes=prunes)


def submit(src, **kw):
    args = dict(output_dir=None, recursive=False, skip_existing=None, overwrite=False, formats=FORMATS,
                model="m", language=None, task="transcribe", prompt=None, hotwords=None, vad_filter=True,
                batched=False, summary=False, summary_lang="en")
    args.update(kw)
    return local_submit.submit_local(src, **args)


def touch(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# ---------- path_kind ----------

def test_path_kind_dir_file_missing(tmp_path):
    f = touch(tmp_path / "a.mp3")
    assert local_files.path_kind(tmp_path) == "dir"
    assert local_files.path_kind(f) == "file"
    assert local_files.path_kind(tmp_path / "nope.mp3") is None
    assert local_files.path_kind(tmp_path / "missing dir" / "x") is None


def test_path_kind_unicode_and_spaces(tmp_path):
    d = tmp_path / "папка с пробелами"
    f = touch(d / "лекция 1.mp3")
    assert local_files.path_kind(d) == "dir"
    assert local_files.path_kind(f) == "file"


# ---------- audio_files ----------

def test_audio_files_non_recursive_skips_subfolders(tmp_path):
    top = touch(tmp_path / "top.mp3")
    touch(tmp_path / "sub" / "deep.mp3")
    assert local_files.audio_files(tmp_path, False, config.AUDIO_EXTS) == [top]


def test_audio_files_recursive_includes_subfolders(tmp_path):
    touch(tmp_path / "top.mp3")
    deep = touch(tmp_path / "sub" / "deep.wav")
    found = local_files.audio_files(tmp_path, True, config.AUDIO_EXTS)
    assert deep in found and len(found) == 2


def test_audio_files_suffix_case_and_non_audio_skipped(tmp_path):
    upper = touch(tmp_path / "A.MP3")
    mixed = touch(tmp_path / "b.Wav")
    touch(tmp_path / "notes.txt")
    touch(tmp_path / "clip.mp3.part")          # suffix is ".part", not audio
    touch(tmp_path / "other.md")
    (tmp_path / "folder.mp3").mkdir()          # a directory named like audio is not a file
    assert local_files.audio_files(tmp_path, False, config.AUDIO_EXTS) == sorted([upper, mixed])


def test_audio_files_sorted_and_unicode_names(tmp_path):
    z = touch(tmp_path / "z.mp3")
    a = touch(tmp_path / "Папка" / "а.ogg")
    m = touch(tmp_path / "m.flac")
    assert local_files.audio_files(tmp_path, True, config.AUDIO_EXTS) == sorted([z, a, m])


def test_audio_files_empty_folder(tmp_path):
    assert local_files.audio_files(tmp_path, True, config.AUDIO_EXTS) == []


# ---------- submit_local: skipping ----------

def test_folder_skips_files_with_existing_results(tmp_path, fake):
    done = touch(tmp_path / "done.mp3")
    todo = touch(tmp_path / "todo.mp3")
    touch(tmp_path / "done.md", b"result")
    jobs, events, skipped = submit(tmp_path)
    assert skipped == [str(done.resolve())]
    assert [j["path"] for j in jobs] == [str(todo.resolve())]
    assert len(events) == 1


def test_existing_result_of_unrequested_format_does_not_skip(tmp_path, fake):
    f = touch(tmp_path / "a.mp3")
    touch(tmp_path / "a.txt")                  # result exists, but only "md" is requested
    _, _, skipped = submit(tmp_path)
    assert skipped == [] and len(fake.calls) == 1
    assert fake.calls[0]["path"] == str(f.resolve())


def test_single_file_is_not_skipped_by_default(tmp_path, fake):
    f = touch(tmp_path / "a.mp3")
    touch(tmp_path / "a.md", b"result")
    _, _, skipped = submit(f)
    assert skipped == [] and len(fake.calls) == 1


def test_single_file_skip_existing_true_skips(tmp_path, fake):
    f = touch(tmp_path / "a.mp3")
    touch(tmp_path / "a.md", b"result")
    jobs, _, skipped = submit(f, skip_existing=True)
    assert jobs == [] and skipped == [str(f.resolve())]


def test_folder_skip_existing_false_disables_skipping(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    touch(tmp_path / "a.md", b"result")
    _, _, skipped = submit(tmp_path, skip_existing=False)
    assert skipped == [] and len(fake.calls) == 1


def test_overwrite_wins_over_skip_existing_true(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    touch(tmp_path / "a.md", b"result")
    _, _, skipped = submit(tmp_path, skip_existing=True, overwrite=True)
    assert skipped == [] and len(fake.calls) == 1
    assert fake.calls[0]["overwrite"] is True


# ---------- submit_local: output_dir and errors ----------

def test_output_dir_mirrors_subfolders_below_src(tmp_path, fake):
    src, out = tmp_path / "src", tmp_path / "out"
    touch(src / "top.mp3")
    touch(src / "a" / "b" / "deep.mp3")
    submit(src, recursive=True, output_dir=str(out))
    dirs = {c["path"]: c["output_dir"] for c in fake.calls}
    assert dirs[str((src / "top.mp3").resolve())] == str(out)
    assert dirs[str((src / "a" / "b" / "deep.mp3").resolve())] == str(out / "a" / "b")


def test_output_dir_skip_checks_mirrored_location(tmp_path, fake):
    src, out = tmp_path / "src", tmp_path / "out"
    touch(src / "a" / "x.mp3")
    touch(src / "a" / "x.md")                  # result next to the source: must NOT count
    touch(out / "a" / "x.md", b"result")       # result in the mirrored output folder: counts
    touch(src / "a" / "y.mp3")
    _, _, skipped = submit(src, recursive=True, output_dir=str(out))
    assert skipped == [str((src / "a" / "x.mp3").resolve())]
    assert len(fake.calls) == 1


def test_empty_folder_raises_no_audio_files(tmp_path, fake):
    touch(tmp_path / "readme.txt")
    with pytest.raises(local_submit.NoAudioFiles) as exc:
        submit(tmp_path)
    assert str(exc.value) == f"No audio/video files in folder: {tmp_path}"
    assert fake.calls == [] and fake.prunes == []


def test_non_recursive_folder_with_audio_only_in_subfolder_raises(tmp_path, fake):
    touch(tmp_path / "sub" / "a.mp3")
    with pytest.raises(local_submit.NoAudioFiles):
        submit(tmp_path, recursive=False)
    assert fake.calls == []


def test_prune_jobs_called_after_successful_submit(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    submit(tmp_path)
    assert fake.prunes == [1]


# ---------- submit_local: hints ----------

def test_request_prompt_and_hotwords_win_over_hint_files(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("file prompt", encoding="utf-8")
    (tmp_path / config.HOTWORDS_FILE).write_text("file words", encoding="utf-8")
    submit(tmp_path, prompt="req prompt", hotwords="req words")
    job = fake.calls[0]
    assert (job["prompt"], job["prompt_source"]) == ("req prompt", "request")
    assert (job["hotwords"], job["hotwords_source"]) == ("req words", "request")


def test_request_prompt_only_keeps_hotwords_from_file(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    hot = tmp_path / config.HOTWORDS_FILE
    hot.write_text("alpha beta", encoding="utf-8")
    submit(tmp_path, prompt="req prompt")
    job = fake.calls[0]
    assert job["prompt_source"] == "request"
    assert (job["hotwords"], job["hotwords_source"]) == ("alpha beta", str(hot))


def test_hint_found_in_parent_inside_request_folder(tmp_path, fake):
    root = tmp_path / "root"
    touch(root / "sub" / "deep" / "a.mp3")
    hint = root / config.PROMPT_FILE
    hint.write_text("lecture terms", encoding="utf-8")
    submit(root, recursive=True)
    assert fake.calls[0]["prompt"] == "lecture terms"
    assert fake.calls[0]["prompt_source"] == str(hint)


def test_hint_above_request_folder_is_not_used(tmp_path, fake):
    root = tmp_path / "root"
    touch(root / "sub" / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("outside", encoding="utf-8")
    (root / config.HOTWORDS_FILE).write_text("outside hot", encoding="utf-8")
    submit(root / "sub")                       # request folder is "sub": root and above are out of reach
    job = fake.calls[0]
    assert job["prompt"] is None and job["prompt_source"] is None
    assert job["hotwords"] is None


def test_single_file_takes_hint_only_from_its_own_folder(tmp_path, fake):
    touch(tmp_path / "sub" / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("parent hint", encoding="utf-8")
    submit(tmp_path / "sub" / "a.mp3")         # no request folder: search stops at the file's folder
    assert fake.calls[0]["prompt"] is None


def test_hint_with_bom_and_extra_whitespace_is_collapsed(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_bytes(
        "﻿  Иван   Петров\r\n\tDeepSeek \r\n\r\n  Qwen  ".encode("utf-8"))
    submit(tmp_path)
    assert fake.calls[0]["prompt"] == "Иван Петров DeepSeek Qwen"


def test_empty_hint_file_gives_no_prompt(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("  \r\n \t ", encoding="utf-8")
    submit(tmp_path)
    assert fake.calls[0]["prompt"] is None


# ---------- endpoint POST /v1/local/transcribe: error texts ----------

def call_endpoint(path, **kw):
    return api_mod.local_transcribe(api_mod.LocalRequest(path=path, formats="md", **kw), authorization=None)


def test_endpoint_missing_path_returns_404_with_text(tmp_path, fake):
    missing = str(tmp_path / "нет такой папки" / "file.mp3")
    with pytest.raises(HTTPException) as exc:
        call_endpoint(missing)
    assert exc.value.status_code == 404
    assert exc.value.detail == f"Path not found on server: {missing}"
    assert fake.calls == []


def test_endpoint_empty_folder_returns_404_with_text(tmp_path, fake):
    folder = tmp_path / "empty folder"
    folder.mkdir()
    with pytest.raises(HTTPException) as exc:
        call_endpoint(str(folder))
    assert exc.value.status_code == 404
    assert exc.value.detail == f"No audio/video files in folder: {folder}"
    assert fake.calls == [] and fake.prunes == []


def test_endpoint_file_returns_jobs_and_skipped(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    touch(tmp_path / "b.mp3")
    touch(tmp_path / "b.md", b"result")
    r = call_endpoint(str(tmp_path), recursive=False)
    assert len(r["jobs"]) == 1 and r["jobs"][0]["path"].endswith("a.mp3")
    assert len(r["skipped"]) == 1 and r["skipped"][0].endswith("b.mp3")


@pytest.mark.parametrize("blank", ["", "   "])
def test_endpoint_empty_path_is_not_scanned_as_cwd(tmp_path, fake, monkeypatch, blank):
    # Path("") is "." — an empty path used to scan the server's working folder
    monkeypatch.chdir(tmp_path)                # empty folder as cwd: expected 404 "Path not found"
    with pytest.raises(HTTPException) as exc:
        call_endpoint(blank)
    assert exc.value.status_code == 404
    assert exc.value.detail.startswith("Path not found on server")


@pytest.mark.parametrize("blank", ["", "   "])
def test_endpoint_blank_output_dir_means_next_to_the_audio(tmp_path, fake, monkeypatch, blank):
    # "   " used to pass `if req.output_dir` and write results into a folder named "   " in the server's cwd
    monkeypatch.chdir(tmp_path)
    audio = tmp_path / "rec" / "a.mp3"
    touch(audio)
    r = call_endpoint(str(audio), output_dir=blank)
    assert len(r["jobs"]) == 1
    assert fake.calls[0]["output_dir"] == str(audio.parent.resolve())
