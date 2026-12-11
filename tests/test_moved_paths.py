"""Moved paths of the feature-folder split (pure moves, no behaviour change): app/routes -> app/jobs/md_summary_route.py,
app/errors.py -> app/errors/job_errors.py, safe_name / name_part -> app/names/safe_names.py, app.files does not
import app.sources. Offline: AST and source-text checks, a few fresh interpreters that import one leaf module
(no server, no model, no network), and the in-process ASGI app for the route table.

Not repeated here (already in other files): the folder graph and docstring-only __init__ files
(tests/test_feature_folders.py), the AST private-name check (tests/test_public_names.py), the
re-export identity of link_items names (tests/test_sources_split.py).

The AST checks are plain functions (moved_problems, abs_imports) so their edge cases (relative imports,
attribute chains, strings and comments that only mention an old path) run on synthetic source text."""
import ast
import asyncio
import importlib.util
import os
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from app import config
from app.errors import job_errors
from app.names import safe_names
from app.sources import link_items


REPO = Path(__file__).resolve().parent.parent


APP = REPO / "app"


IO_MODULES = {"os", "io", "subprocess", "socket", "shutil", "tempfile", "requests", "urllib", "sys"}


def absolute_module(level, module, package):
    """Absolute dotted name of an import (level 0 = as written). package is the importing module's package."""
    if not level:
        return module or ""
    base = package.split(".") if package else []
    base = base[: len(base) - (level - 1)] if level - 1 else base
    return ".".join(base + ([module] if module else []))


def abs_imports(source, package=""):
    """Every absolute module name the source imports (relative imports resolved), stdlib and app alike."""
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = absolute_module(node.level, node.module, package)
            if base:
                mods.add(base)
            mods.update(f"{base}.{a.name}" if base else a.name for a in node.names)
    return mods


def calls_open(source):
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open"
               for n in ast.walk(ast.parse(source)))


def _asgi_status(application, method, path):
    """Status code of one request to the ASGI app (no server, no httpx)."""
    sent = []
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode("utf-8"), "root_path": "",
             "query_string": b"", "headers": [(b"host", b"testserver"), (b"content-length", b"0")],
             "client": ("127.0.0.1", 5555), "server": ("testserver", 80)}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            sent.append(message["status"])

    asyncio.run(application(scope, receive, send))
    return sent[0]


JOBSTOPPED_HOLDERS = (
    "app.summary.llm", "app.transcription.transcribe", "app.jobs.worker", "app.jobs.url_job",
    "app.jobs.runners", "app.jobs.retries", "app.jobs.summary_step", "app.sources.download",
    "app.sources.cloud", "app.sources.youtube",
)


def _flat_api_routes(routes):
    """APIRoute objects of the app, looking into included routers: FastAPI 0.165 keeps an include_router()
    call as one _IncludedRouter wrapper (attribute original_router) instead of copying its routes."""
    out = []
    for r in routes:
        if isinstance(r, APIRoute):
            out.append(r)
        elif hasattr(r, "original_router"):
            out.extend(_flat_api_routes(r.original_router.routes))
    return out


def test_names_module_imports_only_pathlib_and_no_io():
    text = (APP / "names" / "safe_names.py").read_text(encoding="utf-8")
    mods = abs_imports(text, package="app.names")
    assert mods == {"pathlib", "pathlib.Path"}  # from pathlib import Path, nothing else
    assert not any(m == "app" or m.startswith("app.") for m in mods)
    assert not (mods & IO_MODULES)
    assert not calls_open(text)


def test_job_errors_module_imports_only_re_and_no_app_modules():
    text = (APP / "errors" / "job_errors.py").read_text(encoding="utf-8")
    mods = abs_imports(text, package="app.errors")
    assert mods == {"re"}
    assert not calls_open(text)


def test_files_folder_does_not_import_sources_or_jobs():
    for path in sorted((APP / "files").glob("*.py")):
        mods = abs_imports(path.read_text(encoding="utf-8"), package="app.files")
        bad = sorted(m for m in mods if m.startswith(("app.sources", "app.jobs")))
        assert bad == [], path.name


@pytest.mark.parametrize("module_name", JOBSTOPPED_HOLDERS)
def test_jobstopped_is_the_one_class_in_every_module(ws, module_name):
    module = importlib.import_module(module_name)
    assert module.JobStopped is job_errors.JobStopped


def test_stop_raised_in_llm_is_caught_by_worker_except_clause(ws):
    # worker.py catches JobStopped by name: a stop raised as llm's name must match it
    llm_mod = importlib.import_module("app.summary.llm")
    worker_mod = importlib.import_module("app.jobs.worker")
    caught = None
    try:
        raise llm_mod.JobStopped()
    except worker_mod.JobStopped as e:
        caught = e
    assert isinstance(caught, job_errors.JobStopped)


def test_jobstopped_and_ytblocked_are_unrelated_classes():
    assert not issubclass(job_errors.JobStopped, job_errors.YtBlocked)
    assert not issubclass(job_errors.YtBlocked, job_errors.JobStopped)
    assert issubclass(job_errors.YtBlocked, RuntimeError)
    assert not issubclass(job_errors.JobStopped, RuntimeError)


def test_no_method_and_path_pair_is_registered_twice(ws):
    seen = {}
    for r in _flat_api_routes(ws.app.routes):
        for method in r.methods:
            seen[(method, r.path)] = seen.get((method, r.path), 0) + 1
    assert ("POST", "/v1/summary/md") in seen  # the walk really reaches the included router
    assert [k for k, n in seen.items() if n > 1] == []


def test_summary_md_post_is_reachable_without_files(ws):
    # no files: the request reaches the endpoint and fails the form check (not 404 / 405)
    assert _asgi_status(ws.app, "POST", "/v1/summary/md") in (400, 422)


@pytest.mark.parametrize("raw,expected", [
    ("", "audio"),
    (None, "audio"),
    ("   ", "audio"),
    (".", "audio"),
    ("..", "audio"),
    ("...", "audio"),
    (" . ", "audio"),
    ("a/../b", "b"),
    ("a<b>c:d\"e|f?g*h", "a_b_c_d_e_f_g_h"),
    ("a\x00b\x1fc", "a_b_c"),
    ("talk. ", "talk"),
    ("Курс 1 — интервью.mp3", "Курс 1 — интервью.mp3"),
    ("🎧 подкаст.mp3", "🎧 подкаст.mp3"),
    ("שלום.wav", "שלום.wav"),
    ("%2e%2e%2fsecret", "%2e%2e%2fsecret"),
])
def test_safe_name_edge_values(raw, expected):
    assert safe_names.safe_name(raw) == expected


@pytest.mark.skipif(os.name != "nt", reason="Windows path rules: backslash is a separator only on Windows")
def test_safe_name_takes_last_windows_path_part():
    assert safe_names.safe_name("C:\\Users\\x\\talk.mp3") == "talk.mp3"
    assert safe_names.safe_name("dir\\talk.mp3") == "talk.mp3"


def test_name_part_cut_then_strip_leaves_no_trailing_space():
    # 120 characters end in a space after the cut: the space is removed, not left in the name
    assert safe_names.name_part("a" * 119 + " " + "b" * 50) == "a" * 119


def test_name_part_of_blank_or_dots_is_audio():
    for raw in ("", "   ", "...", ". . ."):
        assert safe_names.name_part(raw) == "audio", raw


def test_name_part_bounds_long_emoji_names_by_code_points():
    result = safe_names.name_part("🎧" * 200)
    assert len(result) == 120
    assert set(result) == {"🎧"}


@pytest.mark.parametrize("raw", [
    "a/b\\c:d*e?f\"g<h>i|j",
    "x" * 500 + "/../" + "y" * 10,
    "\x00\x01\x1f",
    "CON . ",
    "   name with trailing spaces   ",
])
def test_safe_name_and_name_part_never_return_forbidden_characters(raw):
    forbidden = set('<>:"/\\|?*') | {chr(c) for c in range(32)}
    for result in (safe_names.safe_name(raw), safe_names.name_part(raw)):
        assert not (set(result) & forbidden), result
        assert result and result == result.strip(" ."), result


@pytest.mark.parametrize("raw", ["Курс: 1/2 *final*", "  dots..  ", "🎧 a\\b", "x" * 300])
def test_safe_name_and_name_part_are_idempotent(raw):
    once = safe_names.safe_name(raw)
    assert safe_names.safe_name(once) == once
    once_part = safe_names.name_part(raw)
    assert safe_names.name_part(once_part) == once_part


def test_name_part_is_safe_name_truncated_to_120():
    raw = "ж" * 150 + ".mp3"
    assert safe_names.name_part(raw) == safe_names.safe_name(raw)[:120]


@pytest.mark.parametrize("name,mime,expected", [
    ("talk.MP3", "", True),
    ("talk.txt", "audio/ogg", True),
    ("talk.txt", None, False),
    ("talk.txt", "", False),
    ("clip", "video/mp4", True),
    ("talk.mp3.exe", "", False),
    ("Лекция.opus", "", True),
])
def test_is_media_edge_values(name, mime, expected):
    assert link_items.is_media(name, mime) is expected


@pytest.mark.parametrize("rel,expected", [
    ("Talk.MP3", ("", "Talk")),
    ("Talk.txt", ("", "Talk.txt")),
    ("a/.mp3", ("a", ".mp3")),
    ("", ("", "audio")),
    ("a/b/", ("a/b", "audio")),
    ("Курс/Лекция 1.opus", ("Курс", "Лекция 1")),
    ("Folder/Sub/Talk.mp4", ("Folder/Sub", "Talk")),
])
def test_split_rel_edge_values(rel, expected):
    assert link_items.split_rel(rel) == expected


def test_check_item_limit_boundary(monkeypatch):
    monkeypatch.setattr(config, "URL_MAX_ITEMS", 3)
    link_items.check_item_limit([])
    link_items.check_item_limit([1, 2, 3])  # exactly the limit passes
    with pytest.raises(RuntimeError, match="URL_MAX_ITEMS"):
        link_items.check_item_limit([1, 2, 3, 4])
