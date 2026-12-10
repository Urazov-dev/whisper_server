"""Edge cases of app/results/result_files.py (the result-file adapter) and of its callers: UTF-8 / Cyrillic round trip
without a BOM, written_since / all_files / remove_file on missing, empty and directory inputs, unique_path
suffix, write_zip entry names and extra entries, prune_empty_dirs boundaries (storage, day folder, folder
outside the storage, nested empty folders, folder with a file, traversal), wiring checks (the job modules do
no file I/O themselves; AST) and the error paths of read_md. Offline: only tmp_path is used; no thread or
network is touched. Application bugs are marked xfail(strict=True) with the BUG prefix."""
import ast
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from app.results import result_files
from app.jobs import md_summary

REPO = Path(__file__).resolve().parent.parent
CYRILLIC = "Привет, мир — лекция Ивана Петрова 😀\nвторая строка\n"


class _FixedDatetime:
    """Stands in for datetime inside result_files only: unique_path gets a fixed time (03:04:05)."""

    @staticmethod
    def now():
        return datetime(2026, 1, 2, 3, 4, 5)


@pytest.fixture
def fixed_clock(monkeypatch):
    monkeypatch.setattr(result_files, "datetime", _FixedDatetime)


# ------------------------------------------------------------ text, bytes, size

def test_utf8_round_trip_cyrillic_and_emoji(tmp_path):
    p = tmp_path / "Лекция_№1.md"
    result_files.write_text(p, CYRILLIC)
    assert result_files.read_text(p) == CYRILLIC
    assert result_files.size(p) == len(CYRILLIC.replace("\n", "\r\n" if os.name == "nt" else "\n").encode("utf-8"))


def test_write_text_writes_no_bom(tmp_path):
    p = tmp_path / "a.md"
    result_files.write_text(p, "текст")
    raw = result_files.read_bytes(p)
    assert raw == "текст".encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf")


def test_write_text_accepts_str_path_and_overwrites(tmp_path):
    p = tmp_path / "a.txt"
    result_files.write_text(str(p), "one")
    result_files.write_text(str(p), "two")
    assert result_files.read_text(str(p)) == "two"


def test_read_text_normalises_crlf_to_lf(tmp_path):
    p = tmp_path / "crlf.md"
    p.write_bytes(b"a\r\nb\r\n")
    assert result_files.read_text(p) == "a\nb\n"


def test_read_text_keeps_bom_as_character(tmp_path):
    # read_text uses plain utf-8; the BOM is stripped only by md_summary.read_md (utf-8-sig)
    p = tmp_path / "bom.md"
    p.write_bytes(b"\xef\xbb\xbf# Title\n")
    assert result_files.read_text(p) == "﻿# Title\n"


def test_read_text_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        result_files.read_text(tmp_path / "нет.md")


def test_read_text_invalid_utf8_raises(tmp_path):
    p = tmp_path / "bad.md"
    p.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(UnicodeDecodeError):
        result_files.read_text(p)


def test_write_text_long_cyrillic_body(tmp_path):
    body = "слово " * 200_000  # about 1.2 MB of two-byte characters
    p = tmp_path / "long.md"
    result_files.write_text(p, body)
    assert result_files.read_text(p) == body


# ------------------------------------------------------------ dirs, exists, is_file

def test_ensure_dir_creates_nested_and_is_idempotent(tmp_path):
    d = tmp_path / "2026-12-10" / "Лекция раз"
    result_files.ensure_dir(d)
    result_files.ensure_dir(d)
    assert d.is_dir()


def test_ensure_dir_on_existing_file_raises(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        result_files.ensure_dir(f)


def test_exists_and_is_file_differ_for_directory(tmp_path):
    d = tmp_path / "folder"
    d.mkdir()
    assert result_files.exists(d) is True
    assert result_files.is_file(d) is False
    assert result_files.exists(tmp_path / "none") is False
    assert result_files.is_file(tmp_path / "none") is False


# ------------------------------------------------------------ written_since

def test_written_since_empty_list_is_false(tmp_path):
    assert result_files.written_since([], 0) is False


def test_written_since_missing_file_is_false(tmp_path):
    assert result_files.written_since([tmp_path / "nope.md"], 0) is False


def test_written_since_old_mtime_is_false(tmp_path):
    p = tmp_path / "old.md"
    p.write_text("x", encoding="utf-8")
    os.utime(p, (1_000_000_000, 1_000_000_000))
    assert result_files.written_since([p], 1_000_000_001) is False


def test_written_since_mtime_equal_to_timestamp_is_true(tmp_path):
    p = tmp_path / "edge.md"
    p.write_text("x", encoding="utf-8")
    os.utime(p, (1_000_000_000, 1_000_000_000))
    since = p.stat().st_mtime  # the exact float the file reports (>= comparison)
    assert result_files.written_since([p], since) is True


def test_written_since_directory_is_not_a_file(tmp_path):
    d = tmp_path / "folder"
    d.mkdir()
    assert result_files.written_since([d], 0) is False


def test_written_since_one_old_file_makes_all_false(tmp_path):
    new = tmp_path / "new.md"
    old = tmp_path / "old.md"
    new.write_text("x", encoding="utf-8")
    old.write_text("x", encoding="utf-8")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    assert result_files.written_since([new, old], 1_500_000_000) is False


def test_written_since_accepts_str_paths(tmp_path):
    p = tmp_path / "s.md"
    p.write_text("x", encoding="utf-8")
    since = p.stat().st_mtime - 10
    assert result_files.written_since([str(p)], since) is True


# ------------------------------------------------------------ all_files, remove_file

def test_all_files_empty_list_is_true():
    assert result_files.all_files([]) is True


def test_all_files_true_when_every_file_exists(tmp_path):
    a = tmp_path / "a.md"
    b = tmp_path / "b.srt"
    a.write_text("x", encoding="utf-8")
    b.write_text("y", encoding="utf-8")
    assert result_files.all_files([a, str(b)]) is True


def test_all_files_false_for_missing_or_directory(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("x", encoding="utf-8")
    assert result_files.all_files([a, tmp_path / "gone.srt"]) is False
    assert result_files.all_files([a, tmp_path]) is False


def test_remove_file_missing_returns_false(tmp_path):
    assert result_files.remove_file(tmp_path / "нет.md") is False


def test_remove_file_directory_returns_false_and_keeps_it(tmp_path):
    d = tmp_path / "folder"
    (d / "inner").mkdir(parents=True)
    assert result_files.remove_file(d) is False
    assert d.is_dir()


def test_remove_file_existing_then_again(tmp_path):
    p = tmp_path / "Файл с пробелом.md"
    p.write_text("x", encoding="utf-8")
    assert result_files.remove_file(p) is True
    assert not p.exists()
    assert result_files.remove_file(p) is False


@pytest.mark.skipif(os.name != "nt", reason="read-only attribute blocks unlink on Windows only")
def test_remove_file_read_only_raises_oserror(tmp_path):
    p = tmp_path / "ro.md"
    p.write_text("x", encoding="utf-8")
    os.chmod(p, 0o444)
    try:
        with pytest.raises(OSError):
            result_files.remove_file(p)
    finally:
        os.chmod(p, 0o666)


# ------------------------------------------------------------ unique_path

def test_unique_path_free_returns_same_path(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    assert result_files.unique_path(p) == p


def test_unique_path_taken_gets_hhmmss_suffix(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    p.write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "a_030405.md"


def test_unique_path_dotted_stem_keeps_last_suffix_only(tmp_path, fixed_clock):
    p = tmp_path / "lecture.v2.md"
    p.write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "lecture.v2_030405.md"


def test_unique_path_folder_without_suffix_and_cyrillic(tmp_path, fixed_clock):
    d = tmp_path / "Лекция по физике"
    d.mkdir()
    assert result_files.unique_path(d) == tmp_path / "Лекция по физике_030405"


def test_unique_path_directory_counts_as_taken(tmp_path, fixed_clock):
    # a zip path can be taken by a folder of the same name
    z = tmp_path / "pack.zip"
    z.mkdir()
    assert result_files.unique_path(z).name == "pack_030405.zip"


def test_unique_path_suffix_format_is_hhmmss(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("x", encoding="utf-8")
    m = re.fullmatch(r"a_(\d{6})\.md", result_files.unique_path(p).name)
    assert m, "suffix must be _HHMMSS"
    datetime.strptime(m.group(1), "%H%M%S")  # real time of day


def test_unique_path_second_collision_in_same_second(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    p.write_text("x", encoding="utf-8")
    (tmp_path / "a_030405.md").write_text("y", encoding="utf-8")
    assert not result_files.unique_path(p).exists()


# ------------------------------------------------------------ write_zip

def test_write_zip_names_relative_with_forward_slashes(tmp_path):
    root = tmp_path / "2026-12-10" / "Курс"
    f1 = root / "Урок 1" / "лекция один.md"
    f2 = root / "Урок 1" / "лекция один.srt"
    f3 = root / "корень.md"
    for f in (f1, f2, f3):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("текст", encoding="utf-8")
    zpath = tmp_path / "Курс.zip"
    result_files.write_zip(zpath, root, [f1, f2, f3])
    with zipfile.ZipFile(zpath) as z:
        names = sorted(z.namelist())
        assert names == sorted(["Урок 1/лекция один.md", "Урок 1/лекция один.srt", "корень.md"])
        assert all("\\" not in n for n in names)
        assert z.read("корень.md").decode("utf-8") == "текст"
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist())


def test_write_zip_extra_entries_utf8(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    f = root / "a.md"
    f.write_text("x", encoding="utf-8")
    zpath = tmp_path / "d.zip"
    result_files.write_zip(zpath, root, [f], {"_errors.txt": "ошибка: сеть\nошибка 2\n"})
    with zipfile.ZipFile(zpath) as z:
        assert sorted(z.namelist()) == ["_errors.txt", "a.md"]
        assert z.read("_errors.txt").decode("utf-8") == "ошибка: сеть\nошибка 2\n"


@pytest.mark.parametrize("extra", [None, {}])
def test_write_zip_no_extra_entries_when_none_or_empty(tmp_path, extra):
    root = tmp_path / "d"
    root.mkdir()
    f = root / "a.md"
    f.write_text("x", encoding="utf-8")
    zpath = tmp_path / "d.zip"
    result_files.write_zip(zpath, root, [f], extra)
    with zipfile.ZipFile(zpath) as z:
        assert z.namelist() == ["a.md"]


def test_write_zip_without_files_is_valid_empty_zip(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    zpath = tmp_path / "empty.zip"
    result_files.write_zip(zpath, root, [], {"_errors.txt": "all failed\n"})
    assert zipfile.is_zipfile(zpath)
    with zipfile.ZipFile(zpath) as z:
        assert z.namelist() == ["_errors.txt"]


def test_write_zip_file_outside_root_raises(tmp_path):
    # a file outside the root cannot get a relative name: the caller must pass only files inside it
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "elsewhere.md"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        result_files.write_zip(tmp_path / "bad.zip", root, [outside])


# ------------------------------------------------------------ prune_empty_dirs

@pytest.fixture
def inbox(tmp_path):
    """Storage folder with one day folder inside it (the layout of INBOX_DIR/<date>)."""
    inbox_dir = tmp_path / "inbox"
    (inbox_dir / "2026-12-10").mkdir(parents=True)
    return inbox_dir


def test_prune_never_removes_storage_folder(inbox):
    assert result_files.prune_empty_dirs(inbox, inbox) is False
    assert inbox.is_dir()


def test_prune_never_removes_empty_day_folder(inbox):
    day = inbox / "2026-12-10"
    assert result_files.prune_empty_dirs(day, inbox) is False
    assert day.is_dir()


def test_prune_never_removes_folder_outside_storage(inbox, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    assert result_files.prune_empty_dirs(outside, inbox) is False
    assert outside.is_dir()


def test_prune_sibling_with_storage_name_prefix_is_outside(inbox, tmp_path):
    # "inbox_other" starts with the storage name but is a different folder
    other = tmp_path / "inbox_other" / "Лекция"
    other.mkdir(parents=True)
    assert result_files.prune_empty_dirs(other, inbox) is False
    assert other.is_dir()


def test_prune_removes_nested_empty_folders(inbox):
    res = inbox / "2026-12-10" / "Лекция"
    (res / "sub" / "deeper").mkdir(parents=True)
    assert result_files.prune_empty_dirs(res, inbox) is True
    assert not res.exists()
    assert (inbox / "2026-12-10").is_dir()


def test_prune_keeps_folder_with_file(inbox):
    res = inbox / "2026-12-10" / "Лекция"
    res.mkdir()
    (res / "a.md").write_text("x", encoding="utf-8")
    assert result_files.prune_empty_dirs(res, inbox) is False
    assert (res / "a.md").is_file()


def test_prune_keeps_folder_with_deep_file_and_drops_empty_branches(inbox):
    res = inbox / "2026-12-10" / "Лекция"
    (res / "empty").mkdir(parents=True)
    (res / "sub").mkdir()
    (res / "sub" / "f.md").write_text("x", encoding="utf-8")
    assert result_files.prune_empty_dirs(res, inbox) is False
    assert not (res / "empty").exists()
    assert (res / "sub" / "f.md").is_file()


def test_prune_missing_folder_returns_false(inbox):
    assert result_files.prune_empty_dirs(inbox / "2026-12-10" / "нет", inbox) is False


def test_prune_file_path_returns_false_and_keeps_file(inbox):
    f = inbox / "2026-12-10" / "a.md"
    f.write_text("x", encoding="utf-8")
    assert result_files.prune_empty_dirs(f, inbox) is False
    assert f.is_file()


def test_prune_accepts_str_and_trailing_separator(inbox):
    res = inbox / "2026-12-10" / "Курс"
    res.mkdir()
    assert result_files.prune_empty_dirs(str(res) + os.sep, str(inbox)) is True
    assert not res.exists()


def test_prune_dotdot_cannot_reach_day_folder(inbox):
    # Лекция/.. resolves to the day folder, which must stay
    res = inbox / "2026-12-10" / "Лекция"
    res.mkdir()
    assert result_files.prune_empty_dirs(res / "..", inbox) is False
    assert (inbox / "2026-12-10").is_dir()


# ------------------------------------------------------------ wiring (AST): no file I/O in the callers

CALLERS = [
    "app/jobs/runners.py",
    "app/jobs/url_job.py",
    "app/jobs/worker.py",
    "app/jobs/md_summary.py",
    "app/jobs/store.py",
    "app/summary/summarize.py",
]
# Path / file methods that must go through app.results.result_files (exists / is_file / is_dir are allowed)
FORBIDDEN_ATTRS = {"write_text", "read_text", "read_bytes", "write_bytes", "unlink", "mkdir", "stat",
                   "lstat", "rmdir", "touch"}


def _io_problems(tree):
    """Names of forbidden calls found in a parsed module: Path methods, zipfile use, builtin open."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            via_adapter = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "result_files"
            if isinstance(f, ast.Attribute) and f.attr in FORBIDDEN_ATTRS and not via_adapter:
                found.append(f".{f.attr}() at line {node.lineno}")
            if isinstance(f, ast.Name) and f.id == "open":
                found.append(f"open() at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id == "zipfile":
            found.append(f"zipfile at line {node.lineno}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(n.split(".")[0] == "zipfile" for n in names):
                found.append(f"import zipfile at line {node.lineno}")
    return found


def test_wiring_checker_detects_direct_io():
    tree = ast.parse("from pathlib import Path\nPath('a').write_text('x')\nzipfile.ZipFile('z')\nopen('f')\n")
    problems = _io_problems(tree)
    assert any("write_text" in p for p in problems)
    assert any("zipfile" in p for p in problems)
    assert any("open()" in p for p in problems)


def test_wiring_checker_allows_exists_and_is_file():
    tree = ast.parse("p.exists(); p.is_file(); p.is_dir(); s.replace('a', 'b')")
    assert _io_problems(tree) == []


@pytest.mark.parametrize("rel", CALLERS)
def test_callers_do_no_direct_file_io(rel):
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)
    assert _io_problems(tree) == [], f"{rel} must use app.results.result_files for file I/O"


def _top_level_names(rel):
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def test_store_no_longer_defines_prune_empty_dirs():
    assert "prune_empty_dirs" not in _top_level_names("app/jobs/store.py")


def test_url_job_no_longer_defines_unique_path():
    names = _top_level_names("app/jobs/url_job.py")
    assert "_unique_path" not in names
    assert "unique_path" not in names  # the adapter's function is used, not a local copy


def test_result_files_exposes_the_adapter_api():
    for name in ("read_text", "read_bytes", "size", "write_text", "ensure_dir", "exists", "is_file",
                 "all_files", "written_since", "remove_file", "unique_path", "write_zip", "prune_empty_dirs"):
        assert callable(getattr(result_files, name)), name


# ------------------------------------------------------------ read_md error paths

MD_OK = "# Лекция\n\n[00:00:00] текст\n".encode("utf-8")


def test_read_md_missing_file_is_md_error(tmp_path):
    with pytest.raises(md_summary.MdError, match="не найден"):
        md_summary.read_md(tmp_path / "нет такого.md")


def test_read_md_size_exactly_at_limit_is_accepted(tmp_path, monkeypatch):
    p = tmp_path / "edge.md"
    p.write_bytes(MD_OK)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", len(MD_OK))
    assert md_summary.read_md(p).startswith("# Лекция")


def test_read_md_one_byte_over_limit_is_md_error(tmp_path, monkeypatch):
    p = tmp_path / "over.md"
    p.write_bytes(MD_OK)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", len(MD_OK) - 1)
    with pytest.raises(md_summary.MdError, match="больше"):
        md_summary.read_md(p)


def test_read_md_strips_bom_and_keeps_cyrillic(tmp_path):
    p = tmp_path / "bom.md"
    p.write_bytes(b"\xef\xbb\xbf" + MD_OK)
    text = md_summary.read_md(p)
    assert text.startswith("# Лекция")
    assert "﻿" not in text


@pytest.mark.parametrize("data", [b"\xff\xfe\x00\x00", b"\x80\x81\x82", "# ok".encode("utf-16")])
def test_read_md_not_utf8_is_md_error(tmp_path, data):
    p = tmp_path / "bad.md"
    p.write_bytes(data)
    with pytest.raises(md_summary.MdError, match="UTF-8"):
        md_summary.read_md(p)


@pytest.mark.parametrize("data", [b"", b"   \r\n\t ", b"\xef\xbb\xbf"])
def test_read_md_empty_or_blank_is_md_error(tmp_path, data):
    p = tmp_path / "empty.md"
    p.write_bytes(data)
    with pytest.raises(md_summary.MdError, match="пустой"):
        md_summary.read_md(p)


def test_read_md_directory_is_md_error(tmp_path):
    d = tmp_path / "папка.md"
    d.mkdir()
    with pytest.raises(md_summary.MdError):
        md_summary.read_md(d)


# ------------------------------------------------------------ unique_path: several collisions in one second

def test_unique_path_many_collisions_same_second_returns_next_counter(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    for name in ("a.md", "a_030405.md", "a_030405_2.md", "a_030405_3.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "a_030405_4.md"


def test_unique_path_takes_first_free_counter_not_last(tmp_path, fixed_clock):
    # a gap in the counters: _2 is free, so it is used even though _3 exists
    p = tmp_path / "a.md"
    for name in ("a.md", "a_030405.md", "a_030405_3.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "a_030405_2.md"


def test_unique_path_counter_reaches_two_digits(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    names = ["a.md", "a_030405.md"] + [f"a_030405_{n}.md" for n in range(2, 11)]
    for name in names:
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "a_030405_11.md"


def test_unique_path_repeated_saves_never_overwrite(tmp_path, fixed_clock):
    # the real use: one title saved six times in the same second, each save writes to unique_path
    target = tmp_path / "лекция.md"
    written = []
    for i in range(6):
        dst = result_files.unique_path(target)
        result_files.write_text(dst, f"версия {i}")
        written.append(dst)
    assert len(set(written)) == 6
    assert [result_files.read_text(p) for p in written] == [f"версия {i}" for i in range(6)]


def test_unique_path_counter_keeps_zip_suffix_and_cyrillic_folder(tmp_path, fixed_clock):
    z = tmp_path / "Пакет 2026.zip"
    z.write_text("x", encoding="utf-8")
    (tmp_path / "Пакет 2026_030405.zip").mkdir()  # a folder of the same name also counts as taken
    assert result_files.unique_path(z) == tmp_path / "Пакет 2026_030405_2.zip"


def test_unique_path_counter_for_folder_without_suffix(tmp_path, fixed_clock):
    d = tmp_path / "Курс"
    d.mkdir()
    (tmp_path / "Курс_030405").mkdir()
    assert result_files.unique_path(d) == tmp_path / "Курс_030405_2"


def test_unique_path_counter_applies_to_dotted_stem_only_last_suffix(tmp_path, fixed_clock):
    p = tmp_path / "lecture.v2.md"
    p.write_text("x", encoding="utf-8")
    (tmp_path / "lecture.v2_030405.md").write_text("x", encoding="utf-8")
    assert result_files.unique_path(p) == tmp_path / "lecture.v2_030405_2.md"


def test_unique_path_result_is_free_and_in_same_folder(tmp_path, fixed_clock):
    p = tmp_path / "a.md"
    p.write_text("x", encoding="utf-8")
    (tmp_path / "a_030405.md").write_text("x", encoding="utf-8")
    got = result_files.unique_path(p)
    assert not got.exists()
    assert got.parent == tmp_path


# ------------------------------------------------------------ read_md: folder, unreadable file, OSError

def test_read_md_directory_message_names_the_folder(tmp_path):
    d = tmp_path / "папка с записями.md"
    d.mkdir()
    with pytest.raises(md_summary.MdError, match="это не файл") as exc:
        md_summary.read_md(d)
    assert "папка с записями.md" in str(exc.value)


def test_read_md_permission_error_becomes_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# текст", encoding="utf-8")

    def denied(path):
        raise PermissionError(13, "Access is denied", str(path))

    monkeypatch.setattr(result_files, "read_bytes", denied)
    with pytest.raises(md_summary.MdError, match="не удалось прочитать") as exc:
        md_summary.read_md(p)
    assert isinstance(exc.value, ValueError)
    assert "Access is denied" in str(exc.value)


def test_read_md_generic_oserror_without_strerror_still_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("text", encoding="utf-8")

    def broken(path):
        raise OSError("disk on fire")

    monkeypatch.setattr(result_files, "read_bytes", broken)
    with pytest.raises(md_summary.MdError, match="disk on fire"):
        md_summary.read_md(p)


def test_read_md_size_oserror_becomes_md_error(monkeypatch, tmp_path):
    p = tmp_path / "a.md"
    p.write_text("text", encoding="utf-8")

    def broken(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(result_files, "size", broken)
    with pytest.raises(md_summary.MdError, match="не удалось прочитать"):
        md_summary.read_md(p)


def test_read_md_file_removed_before_read_is_not_found(tmp_path):
    p = tmp_path / "исчезнувший.md"
    with pytest.raises(md_summary.MdError, match="не найден"):
        md_summary.read_md(p)


def test_read_md_bom_only_file_is_empty(tmp_path):
    p = tmp_path / "bom.md"
    p.write_bytes(b"\xef\xbb\xbf")
    with pytest.raises(md_summary.MdError, match="пустой"):
        md_summary.read_md(p)


def test_read_md_utf8_bom_text_is_read_without_bom(tmp_path):
    p = tmp_path / "bom_text.md"
    p.write_bytes(b"\xef\xbb\xbf# \xd0\x9b\xd0\xb5\xd0\xba\xd1\x86\xd0\xb8\xd1\x8f")
    assert md_summary.read_md(p) == "# Лекция"
