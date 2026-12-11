"""app/files/local_files.py: path kinds and audio file listing on disk."""
from app import config
from app.files import local_files
from helpers import touch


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
