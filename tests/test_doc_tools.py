"""Offline tests for the repo-root helper scripts: verify_quotes.py, check_doc_refs.py, update_manual_index.py.

Everything runs on temporary folders (tmp_path); the real MANUAL.md is never modified.
Scripts are imported as modules (repo root is on sys.path via conftest) or run as subprocesses for CLI checks.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import check_doc_refs
import update_manual_index
import verify_quotes

REPO = Path(__file__).resolve().parent.parent
START, END = "<!-- INDEX:START -->", "<!-- INDEX:END -->"


def write(path, text):
    """Write UTF-8 text, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_script(script, args, cwd):
    """Run a root-level script as a subprocess; return (exit code, stdout decoded as UTF-8)."""
    proc = subprocess.run([sys.executable, str(REPO / script), *args], cwd=str(cwd),
                          capture_output=True, timeout=60)
    return proc.returncode, proc.stdout.decode("utf-8"), proc.stderr.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# verify_quotes.py
# ---------------------------------------------------------------------------

@pytest.fixture
def qrepo(tmp_path):
    """A small fake repo with one Python file, one nested file and a Cyrillic line."""
    root = tmp_path / "repo"
    write(root / "src" / "a.py",
          "def load(path):\n    return open(path)\nx = a | b\n    total = 1  \nприветствие = 'мир'\n")
    write(root / "sub" / "b.py", "y = 2\n")
    return root


def review(tmp_path, text, name="REVIEW.md"):
    return write(tmp_path / name, text)


def test_vq_quote_found_is_ok(tmp_path, qrepo):
    rev = review(tmp_path, "1. [critical] bad\n   Quote: src/a.py | def load(path):\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is True
    assert res["checked"] == 1
    assert res["failed"] == [] and res["unquoted"] == []
    assert "expected" not in res


def test_vq_quote_text_is_stripped_before_matching(tmp_path, qrepo):
    """Leading and trailing spaces around the quoted code are ignored."""
    rev = review(tmp_path, "1. [minor] x\n   Quote: src/a.py |     return open(path)     \n")
    assert verify_quotes.check(rev, qrepo)["ok"] is True


def test_vq_text_not_in_file_gives_closest_line_hint(tmp_path, qrepo):
    rev = review(tmp_path, "1. [major] typo\n   Quote: src/a.py | def load(paht):\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is False
    assert len(res["failed"]) == 1
    item = res["failed"][0]
    assert item["reason"] == "text not found in file"
    assert item["hint"] == "closest line: def load(path):"
    assert item["finding"] == 1 and item["review_line"] == 2


def test_vq_text_with_no_similar_line_gets_generic_hint(tmp_path, qrepo):
    rev = review(tmp_path, "1. [major] x\n   Quote: src/a.py | zzzzqqqqxxxxwwww\n")
    item = verify_quotes.check(rev, qrepo)["failed"][0]
    assert item["reason"] == "text not found in file"
    assert item["hint"].startswith("no similar line")


def test_vq_missing_file_reported(tmp_path, qrepo):
    rev = review(tmp_path, "1. [major] x\n   Quote: src/none.py | x = 1\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is False
    assert res["failed"][0]["reason"] == "file not found"
    assert "repo root" in res["failed"][0]["hint"]


def test_vq_directory_instead_of_file_is_not_found(tmp_path, qrepo):
    """A quote that names a folder is reported as a missing file, not as a crash."""
    rev = review(tmp_path, "1. [major] x\n   Quote: sub | y = 2\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["failed"][0]["reason"] == "file not found"


@pytest.mark.parametrize("rel", ["../outside.txt", "src/../../outside.txt"])
def test_vq_relative_path_escaping_repo_is_rejected(tmp_path, qrepo, rel):
    write(tmp_path / "outside.txt", "secret line")
    rev = review(tmp_path, f"1. [critical] x\n   Quote: {rel} | secret line\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is False
    assert res["failed"][0]["reason"] == "path outside the repo"


def test_vq_absolute_path_outside_repo_is_rejected(tmp_path, qrepo):
    outside = write(tmp_path / "outside.txt", "secret line")
    rev = review(tmp_path, f"1. [critical] x\n   Quote: {outside.as_posix()} | secret line\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["failed"][0]["reason"] == "path outside the repo"


def test_vq_windows_backslash_path_is_accepted(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: sub\\b.py | y = 2\n")
    assert verify_quotes.check(rev, qrepo)["ok"] is True


def test_vq_empty_quote_reported(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: src/a.py |\n2. [minor] y\n   Quote: src/a.py |    \n")
    res = verify_quotes.check(rev, qrepo)
    assert [f["reason"] for f in res["failed"]] == ["empty quote", "empty quote"]
    assert res["ok"] is False


def test_vq_finding_without_quote_is_unquoted(tmp_path, qrepo):
    rev = review(tmp_path,
                 "1. [critical] a\n   Quote: src/a.py | def load(path):\n"
                 "2. [major] b\n   no quote for this one\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is False
    assert res["unquoted"] == [2]
    assert res["failed"] == []
    assert "expected" in res  # hint for the reviewer is added when something is unquoted


def test_vq_quote_line_without_pipe_is_not_a_quote(tmp_path, qrepo):
    """'Quote:' without the '|' separator is not parsed, so the finding ends up unquoted."""
    rev = review(tmp_path, "1. [major] x\n   Quote: src/a.py def load\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["checked"] == 0
    assert res["unquoted"] == [1]


def test_vq_quote_before_any_finding_is_still_checked(tmp_path, qrepo):
    rev = review(tmp_path,
                 "Quote: sub/b.py | y = 2\n1. [minor] x\n   Quote: src/a.py | def load(path):\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is True
    assert res["checked"] == 2


def test_vq_broken_quote_before_any_finding_has_no_finding_number(tmp_path, qrepo):
    rev = review(tmp_path, "Quote: sub/b.py | not here\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is False
    assert res["failed"][0]["finding"] is None


def test_vq_heading_ends_the_findings_list(tmp_path, qrepo):
    """A quote under a '#' heading after a finding belongs to no finding, so the finding is unquoted."""
    rev = review(tmp_path, "1. [critical] a\n## Notes\nQuote: sub/b.py | y = 2\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["checked"] == 1 and res["failed"] == []
    assert res["unquoted"] == [1]
    assert res["ok"] is False


def test_vq_cyrillic_in_quote_and_file_name(tmp_path, qrepo):
    write(qrepo / "заметки.py", "итог = 1\n")
    rev = review(tmp_path, "1. [minor] x\n   Quote: заметки.py | итог = 1\n"
                           "2. [minor] y\n   Quote: src/a.py | приветствие = 'мир'\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is True, res


def test_vq_cyrillic_mismatch_hint_is_cyrillic(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: src/a.py | приветствие = 'мирр'\n")
    item = verify_quotes.check(rev, qrepo)["failed"][0]
    assert item["hint"] == "closest line: приветствие = 'мир'"


def test_vq_pipe_inside_quote_text_is_kept(tmp_path, qrepo):
    """Only the first '|' after the path separates it; the rest of the code line is the quote."""
    rev = review(tmp_path, "1. [minor] x\n   Quote: src/a.py | x = a | b\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is True
    assert verify_quotes.parse(rev.read_text(encoding="utf-8"))[0][0][3] == "x = a | b"


@pytest.mark.parametrize("prefix", ["- ", "* ", "  - ", ""])
def test_vq_bullet_prefix_variants_are_parsed(tmp_path, qrepo, prefix):
    rev = review(tmp_path, f"1. [minor] x\n{prefix}Quote: sub/b.py | y = 2\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["checked"] == 1
    assert res["ok"] is True


def test_vq_crlf_review_file(tmp_path, qrepo):
    rev = tmp_path / "REVIEW.md"
    rev.write_bytes("1. [minor] x\r\n   Quote: sub/b.py | y = 2\r\n".encode("utf-8"))
    assert verify_quotes.check(rev, qrepo)["ok"] is True


def test_vq_two_digit_finding_number(tmp_path, qrepo):
    rev = review(tmp_path, "10. [critical] x\n   Quote: sub/b.py | y = 2\n11. [minor] no quote\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["unquoted"] == [11]


def test_vq_same_quote_twice_counts_twice(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: sub/b.py | y = 2\n"
                           "2. [minor] y\n   Quote: sub/b.py | y = 2\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["checked"] == 2 and res["ok"] is True


def test_vq_path_with_space_is_checked(tmp_path, qrepo):
    write(qrepo / "my dir" / "c.py", "v = 3\n")
    rev = review(tmp_path, "1. [minor] x\n   Quote: my dir/c.py | v = 3\n")
    res = verify_quotes.check(rev, qrepo)
    assert res["ok"] is True, res


def _vq_cli(args, cwd):
    return run_script("verify_quotes.py", args, cwd)


def test_vq_main_exit_0_and_json_on_success(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: sub/b.py | y = 2\n")
    code, out, _ = _vq_cli([str(rev), "--root", str(qrepo)], tmp_path)
    assert code == 0
    data = json.loads(out)
    assert data["ok"] is True and data["checked"] == 1


def test_vq_main_exit_1_and_json_on_failure(tmp_path, qrepo):
    rev = review(tmp_path, "1. [minor] x\n   Quote: sub/b.py | nope\n")
    code, out, _ = _vq_cli([str(rev), "--root", str(qrepo)], tmp_path)
    assert code == 1
    data = json.loads(out)
    assert data["ok"] is False
    assert data["failed"][0]["reason"] == "text not found in file"


def test_vq_main_missing_review_file_exit_1(tmp_path, qrepo):
    code, out, _ = _vq_cli([str(tmp_path / "NOPE.md"), "--root", str(qrepo)], tmp_path)
    assert code == 1
    data = json.loads(out)
    assert data["ok"] is False
    assert "review file not found" in data["error"]


def test_vq_main_default_review_and_root_are_cwd(tmp_path, qrepo):
    """Without arguments the script reads ./REVIEW.md and uses ./ as the repo root."""
    write(qrepo / "REVIEW.md", "1. [minor] x\n   Quote: sub/b.py | y = 2\n")
    code, out, _ = _vq_cli([], qrepo)
    assert code == 0
    assert json.loads(out)["ok"] is True


def test_vq_main_json_keeps_cyrillic_unescaped(tmp_path, qrepo):
    """Output is UTF-8 even when the parent process decodes stdout with a legacy code page."""
    # A failing quote, so the output contains the Cyrillic quote text and the closest-line hint.
    rev = review(tmp_path, "1. [minor] x\n   Quote: src/a.py | приветствие = 'мирр'\n")
    proc = subprocess.run([sys.executable, str(REPO / "verify_quotes.py"), str(rev), "--root", str(qrepo)],
                          cwd=str(tmp_path), capture_output=True, timeout=60,
                          env={**__import__("os").environ, "PYTHONIOENCODING": "cp1252"})
    assert proc.returncode == 1
    out = proc.stdout.decode("utf-8")
    assert "приветствие = 'мирр'" in out
    assert "closest line: приветствие = 'мир'" in out


# ---------------------------------------------------------------------------
# check_doc_refs.py
# ---------------------------------------------------------------------------

def git_repo(tmp_path, files, ignore=None):
    """Create a git repo with the given files staged (tracked). Returns its root."""
    root = tmp_path / "repo"
    for rel, text in files.items():
        write(root / rel, text)
    if ignore is not None:
        write(root / ".docrefs-ignore", ignore)
    subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(root), check=True)
    return root


def doc(root, text, name="DOC.md"):
    write(root / name, text)
    return name


BASE_FILES = {
    "app/worker.py": "def run_job():\n    pass\nclass ModelManager:\n    pass\nMAX_RETRY = 3\n",
    "app/jobs/worker.py": "STATE = 'jobs_state.json'\n",
    "README.md": "# readme\n",
}


def test_dr_tracked_file_path_passes(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "See `app/worker.py` and `README.md`.\n")
    res = check_doc_refs.check([d], root)
    assert res["ok"] is True
    assert res["checked"] == 2


def test_dr_missing_file_path_reported_with_line(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "intro\n\nOld: `app/gone.py`\n")
    res = check_doc_refs.check([d], root)
    assert res["ok"] is False
    assert res["missing"] == [{"doc": d, "line": 3, "ref": "app/gone.py", "kind": "file"}]
    assert "hint" in res


def test_dr_bare_file_name_matches_tracked_file_in_subfolder(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Logic lives in `worker.py`.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_untracked_file_on_disk_passes(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    write(root / "notes" / "draft.md", "x\n")  # on disk, not staged
    d = doc(root, "See `notes/draft.md`.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_gitignored_file_on_disk_passes(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    write(root / "whisper.env", "X=1\n")  # exists locally, not tracked
    d = doc(root, "Settings in `whisper.env`.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_file_named_in_code_text_passes(tmp_path):
    """A runtime file that the code creates (not on disk) is found by its name in tracked code."""
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Queue state is kept in `jobs_state.json`.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_config_example_extension_is_checked(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Copy `whisper.env.example` to start.\n")
    res = check_doc_refs.check([d], root)
    assert res["missing"][0]["kind"] == "file"


def test_dr_missing_snake_case_identifier_reported(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Call `do_magic_thing` now.\n")
    res = check_doc_refs.check([d], root)
    assert res["missing"][0]["kind"] == "ident"
    assert res["missing"][0]["ref"] == "do_magic_thing"


def test_dr_identifier_present_in_code_passes(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Entry point `run_job`, limit `MAX_RETRY`, class `ModelManager`.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_identifier_must_match_whole_word(tmp_path):
    """'load_model' must not pass because 'load_model_fast' is in the code."""
    root = git_repo(tmp_path, {**BASE_FILES, "app/m.py": "def load_model_fast():\n    pass\n"})
    d = doc(root, "Use `load_model`.\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["load_model"]


def test_dr_camel_case_and_upper_case_missing(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Class `TextLLM` and setting `MAX_TIMEOUT`.\n")
    kinds = {m["ref"]: m["kind"] for m in check_doc_refs.check([d], root)["missing"]}
    assert kinds == {"TextLLM": "ident", "MAX_TIMEOUT": "ident"}


def test_dr_name_with_parens_checked_without_parens(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Gone: `refresh_cache()`. Present: `run_job()`.\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["refresh_cache"]


def test_dr_plain_words_and_short_snake_are_not_checked(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Words `json` `run` `Foo` `a_b` `x_y` and text `hello world`.\n")
    res = check_doc_refs.check([d], root)
    assert res == {"ok": True, "checked": 0, "missing": []}


@pytest.mark.parametrize("span", [
    "C:\\Users\\x\\app.py", "C:/x/y.py", "https://example.com/a.py", "/etc/hosts",
    "~/notes.txt", "../x.py", "--root", "-rf", "a b_c.py", "key=value_x", "$HOME/x_y.py",
])
def test_dr_absolute_external_and_non_code_spans_are_skipped(tmp_path, span):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, f"Ref: `{span}`\n")
    assert check_doc_refs.check([d], root) == {"ok": True, "checked": 0, "missing": []}


def test_dr_fenced_block_is_skipped(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "```\n`ghost_thing_here`\n`ghost.py`\n```\nafter `ghost_after_fence`\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["ghost_after_fence"]


def test_dr_indented_fence_with_language_is_skipped(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "- item\n  ```python\n  `x_missing_y`\n  ```\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_tilde_fence_is_skipped(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "~~~\n`ghost_thing_here`\n~~~\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_docrefs_off_region_is_skipped(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "<!-- docrefs:off -->\n`old_gone.py`\n<!-- docrefs:on -->\n`new_gone.py`\n")
    res = check_doc_refs.check([d], root)
    assert [(m["ref"], m["line"]) for m in res["missing"]] == [("new_gone.py", 4)]


def test_dr_docrefs_off_without_on_skips_rest_of_file(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "`first_gone_one`\n<!-- docrefs:off -->\n`later_gone_two`\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["first_gone_one"]


def test_dr_ignore_file_entries_and_comments(tmp_path):
    ignore = "# header comment\n\nexternal_lib_fn   # yt-dlp extractor\nlegacy.py  # old name\n"
    root = git_repo(tmp_path, BASE_FILES, ignore=ignore)
    d = doc(root, "`external_lib_fn` `legacy.py` `other_gone_fn`\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["other_gone_fn"]


def test_dr_ignore_file_with_only_comments_ignores_nothing(tmp_path):
    root = git_repo(tmp_path, BASE_FILES, ignore="# nothing here\n\n")
    d = doc(root, "`other_gone_fn`\n")
    assert check_doc_refs.check([d], root)["ok"] is False


def test_dr_same_missing_name_on_two_lines_reported_twice(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "`gone_name_x`\n\n`gone_name_x`\n")
    res = check_doc_refs.check([d], root)
    assert [m["line"] for m in res["missing"]] == [1, 3]


def test_dr_missing_doc_argument_must_not_pass(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    assert check_doc_refs.check(["NOPE.md"], root)["ok"] is False


def test_dr_relative_windows_path_is_checked(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Old: `app\\gone.py`\n")
    assert check_doc_refs.check([d], root)["ok"] is False


def test_dr_non_git_fallback_uses_disk(tmp_path):
    """Outside a git repo the tracked list falls back to every file on disk."""
    root = tmp_path / "plain"
    for rel, text in BASE_FILES.items():
        write(root / rel, text)
    d = doc(root, "`app/worker.py`, `worker.py`, `jobs_state.json`, `run_job`, `ghost_thing_x`.\n")
    res = check_doc_refs.check([d], root)
    assert [m["ref"] for m in res["missing"]] == ["ghost_thing_x"]


def test_dr_non_git_fallback_missing_file_reported(tmp_path):
    root = tmp_path / "plain"
    write(root / "README.md", "x\n")
    d = doc(root, "`app/gone.py`\n")
    assert check_doc_refs.check([d], root)["ok"] is False


def test_dr_cyrillic_prose_and_identifiers(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    d = doc(root, "Запуск: `run_job()` — файл `app/worker.py`, описание без ссылок.\n")
    assert check_doc_refs.check([d], root)["ok"] is True


def test_dr_cli_exit_codes_and_json(tmp_path):
    root = git_repo(tmp_path, BASE_FILES)
    good = doc(root, "`app/worker.py`\n", name="GOOD.md")
    code, out, _ = run_script("check_doc_refs.py", [good, "--root", str(root)], tmp_path)
    assert code == 0
    assert json.loads(out)["ok"] is True
    bad = doc(root, "`ghost_thing_x`\n", name="BAD.md")
    code, out, _ = run_script("check_doc_refs.py", [bad, "--root", str(root)], tmp_path)
    assert code == 1
    data = json.loads(out)
    assert data["ok"] is False and data["missing"][0]["ref"] == "ghost_thing_x"
    assert "hint" in data


def test_dr_real_repo_docs_pass():
    """The project's own manual and readme must not contain stale references (PROJECT_CONTEXT.md excluded)."""
    code, out, err = run_script("check_doc_refs.py", ["MANUAL.md", "README.md"], REPO)
    assert code == 0, out + err
    assert json.loads(out)["ok"] is True


# ---------------------------------------------------------------------------
# update_manual_index.py
# ---------------------------------------------------------------------------

BASE_DOC = ("# Title\n\nintro text\n\n"
            "## Alpha\n> Alpha summary\nbody a\n\n"
            "## Beta\nbody b\n> Beta summary\n")

ROW = re.compile(r"^\| (\d+)–(\d+) \| (.*?) \| (.*) \|$")


def build_doc(tmp_path, text, name="MANUAL.md"):
    p = write(tmp_path / name, text)
    update_manual_index.build(p)
    return p


def rows_of(text):
    return [m.groups() for m in (ROW.match(l) for l in text.splitlines()) if m]


def test_mi_header_is_english_and_names_the_file(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    text = p.read_text(encoding="utf-8")
    assert "## Index" in text
    assert "| Lines | Section | About |" in text
    assert "Rebuild the index with `python update_manual_index.py MANUAL.md` after edits." in text
    assert "Индекс" not in text and "Строки" not in text


def test_mi_block_is_inserted_after_title(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Title"
    assert lines[2] == START
    assert lines[1] == ""


def test_mi_row_ranges_point_at_headings(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    lines = p.read_text(encoding="utf-8").splitlines()
    rows = rows_of("\n".join(lines))
    assert [r[2] for r in rows] == ["Alpha", "Beta"]
    for start, end, title, _ in rows:
        start, end = int(start), int(end)
        assert lines[start - 1] == f"## {title}"
        if title == "Beta":
            assert end == len(lines), "last section runs to the end of the file"
        else:
            assert lines[end].startswith("## "), "range ends on the line before the next heading"


def test_mi_summary_comes_from_first_quote_line(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert [r[3] for r in rows] == ["Alpha summary", "Beta summary"]


def test_mi_section_without_summary_has_empty_about(tmp_path):
    p = build_doc(tmp_path, "# T\n\n## Gamma\nno quote here\n")
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0][2] == "Gamma" and rows[0][3] == ""


def test_mi_summary_beyond_five_lines_is_ignored(tmp_path):
    doc = "# T\n\n## Delta\na\nb\nc\nd\ne\n> too late\n"
    p = build_doc(tmp_path, doc)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert rows[0][3] == ""


def test_mi_summary_within_five_lines_is_used(tmp_path):
    doc = "# T\n\n## Delta\na\nb\nc\nd\n> just in time\n"
    p = build_doc(tmp_path, doc)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert rows[0][3] == "just in time"


def test_mi_headings_inside_code_fence_are_not_sections(tmp_path):
    doc = "# T\n\n## Real\n```\n## not a section\n```\n> r\n"
    p = build_doc(tmp_path, doc)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert [r[2] for r in rows] == ["Real"]


def test_mi_cyrillic_headings_and_summaries(tmp_path):
    doc = "# Транскрипция\n\n## 1. Обзор и файлы\n> Что это и где лежит.\n"
    p = build_doc(tmp_path, doc)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert rows[0][2] == "1. Обзор и файлы"
    assert rows[0][3] == "Что это и где лежит."


def test_mi_idempotent_running_twice_and_thrice(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    first = p.read_text(encoding="utf-8")
    update_manual_index.build(p)
    second = p.read_text(encoding="utf-8")
    update_manual_index.build(p)
    third = p.read_text(encoding="utf-8")
    assert first == second == third
    assert second.count(START) == 1 and second.count(END) == 1


def test_mi_old_russian_block_is_replaced_not_duplicated(tmp_path):
    old = ("# Whisper Server — мануал\n\n"
           f"{START}\n## Индекс\n\nДля нейросетей и людей: не читай весь файл.\n\n"
           "| Строки | Раздел | О чём |\n|---|---|---|\n"
           "| 1–5 | 1. Старый раздел | устарело |\n"
           f"{END}\n\n## Alpha\n> Alpha summary\n")
    p = build_doc(tmp_path, old)
    text = p.read_text(encoding="utf-8")
    assert text.count(START) == 1 and text.count(END) == 1
    assert text.count("## Index") == 1
    assert "## Индекс" not in text and "Строки" not in text and "устарело" not in text
    rows = rows_of(text)
    assert [r[2] for r in rows] == ["Alpha"]


def test_mi_existing_english_block_keeps_single_copy(tmp_path):
    p = build_doc(tmp_path, BASE_DOC)
    update_manual_index.build(p)
    text = p.read_text(encoding="utf-8")
    assert text.count("## Index") == 1
    assert len(rows_of(text)) == 2


def test_mi_rows_stay_correct_after_block_grows(tmp_path):
    """Rebuild after a new section is added: all ranges are recomputed and still point at headings."""
    p = build_doc(tmp_path, BASE_DOC)
    p.write_text(p.read_text(encoding="utf-8") + "\n## Gamma\n> g\nbody g\n", encoding="utf-8")
    update_manual_index.build(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    rows = rows_of("\n".join(lines))
    assert [r[2] for r in rows] == ["Alpha", "Beta", "Gamma"]
    for start, _, title, _ in rows:
        assert lines[int(start) - 1] == f"## {title}"


def test_mi_start_marker_without_end_leaves_file_untouched(tmp_path):
    original = f"# T\n\n{START}\n## Index\n\n## Alpha\n"
    p = write(tmp_path / "MANUAL.md", original)
    with pytest.raises(ValueError):
        update_manual_index.build(p)
    assert p.read_text(encoding="utf-8") == original


def test_mi_cli_reports_section_count(tmp_path):
    p = write(tmp_path / "MANUAL.md", BASE_DOC)
    code, out, err = run_script("update_manual_index.py", [str(p)], tmp_path)
    assert code == 0, err
    assert "Index updated: 2 sections" in out


def test_mi_file_without_title_gets_correct_ranges(tmp_path):
    p = build_doc(tmp_path, "## Alpha\n> a\nbody\n\n## Beta\nb\n")
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert [r[2] for r in rows] == ["Alpha", "Beta"]


def test_mi_heading_with_trailing_spaces_is_accepted(tmp_path):
    p = build_doc(tmp_path, "# T\n\n## Alpha   \n> a\nbody\n")
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert [r[2] for r in rows] == ["Alpha"]


def test_mi_section_before_existing_index_block(tmp_path):
    doc = (f"# T\n\n## Early\ntext\n\n{START}\n## Index\nold\n{END}\n\n## Later\nbody\n")
    p = build_doc(tmp_path, doc)
    rows = rows_of(p.read_text(encoding="utf-8"))
    assert [r[2] for r in rows] == ["Early", "Later"]


def test_mi_pipe_in_summary_does_not_break_table(tmp_path):
    p = build_doc(tmp_path, "# T\n\n## Alpha\n> a | b\nbody\n")
    row = [l for l in p.read_text(encoding="utf-8").splitlines() if "Alpha" in l and l.startswith("| ")][0]
    assert len(row.split(" | ")) == 3


# ---------------------------------------------------------------- review fixes


@pytest.mark.parametrize("text", [
    "# T\n<!-- INDEX:END -->\n## Alpha\n<!-- INDEX:START -->\n",        # END before START
    "# T\n<!-- INDEX:START -->\n<!-- INDEX:START -->\n<!-- INDEX:END -->\n## A\n",  # two STARTs
    "# T\n<!-- INDEX:END -->\n## A\n",                                    # END without START
])
def test_mi_broken_markers_raise_and_leave_file(tmp_path, text):
    p = tmp_path / "doc.md"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        update_manual_index.build(p)
    assert p.read_text(encoding="utf-8") == text


def test_dr_file_name_in_code_matches_whole_name_only(tmp_path):
    (tmp_path / "code.py").write_text('OUT = "tax.py"\nERR = "_errors.txt"\n', encoding="utf-8")
    (tmp_path / "doc.md").write_text("`x.py` and `_errors.txt`\n", encoding="utf-8")
    res = check_doc_refs.check(["doc.md"], tmp_path)
    assert [m["ref"] for m in res["missing"]] == ["x.py"]


def test_mi_example_index_inside_code_fence_is_not_ours(tmp_path):
    """MANUAL §14 shows a transcript example with INDEX markers inside a ``` block: only the real block counts."""
    text = ("# T\n<!-- INDEX:START -->\nold\n<!-- INDEX:END -->\n\n## A\n> about a\n\n```markdown\n"
            "<!-- INDEX:START -->\n## Example\n<!-- INDEX:END -->\n```\n\n## B\n> about b\n")
    p = tmp_path / "doc.md"
    p.write_text(text, encoding="utf-8")
    update_manual_index.build(p)
    out = p.read_text(encoding="utf-8")
    assert "old" not in out and "## Example" in out
    assert out.count("| A | about a |") == 1 and out.count("| B | about b |") == 1
    update_manual_index.build(p)
    assert p.read_text(encoding="utf-8") == out
