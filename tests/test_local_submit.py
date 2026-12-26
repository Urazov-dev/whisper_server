"""app/jobs/local_submit.py: folder scan, skip of done files, output_dir, prompt and hotwords hints."""

import pytest

from app import config
from app.jobs import local_submit
from helpers import fake, touch

FORMATS = ["md"]


def submit(src, **kw):
    args = dict(
        output_dir=None,
        recursive=False,
        skip_existing=None,
        overwrite=False,
        formats=FORMATS,
        model="m",
        language=None,
        task="transcribe",
        prompt=None,
        hotwords=None,
        vad_filter=True,
        batched=False,
        summary=False,
        summary_lang="en",
    )
    args.update(kw)
    return local_submit.submit_local(src, **args)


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
    touch(tmp_path / "a.txt")  # result exists, but only "md" is requested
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
    touch(src / "a" / "x.md")  # result next to the source: must NOT count
    touch(out / "a" / "x.md", b"result")  # result in the mirrored output folder: counts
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
    submit(root / "sub")  # request folder is "sub": root and above are out of reach
    job = fake.calls[0]
    assert job["prompt"] is None and job["prompt_source"] is None
    assert job["hotwords"] is None


def test_single_file_takes_hint_only_from_its_own_folder(tmp_path, fake):
    touch(tmp_path / "sub" / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("parent hint", encoding="utf-8")
    submit(tmp_path / "sub" / "a.mp3")  # no request folder: search stops at the file's folder
    assert fake.calls[0]["prompt"] is None


def test_hint_with_bom_and_extra_whitespace_is_collapsed(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_bytes("﻿  Иван   Петров\r\n\tDeepSeek \r\n\r\n  Qwen  ".encode("utf-8"))
    submit(tmp_path)
    assert fake.calls[0]["prompt"] == "Иван Петров DeepSeek Qwen"


def test_empty_hint_file_gives_no_prompt(tmp_path, fake):
    touch(tmp_path / "a.mp3")
    (tmp_path / config.PROMPT_FILE).write_text("  \r\n \t ", encoding="utf-8")
    submit(tmp_path)
    assert fake.calls[0]["prompt"] is None
