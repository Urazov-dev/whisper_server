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
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from app import config
from app.errors import job_errors
from app.jobs import md_summary_route
from app.names import safe_names
from app.sources import link_items

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "app"
THIS_FILE = Path(__file__).resolve()

MOVED_TO_NAMES = ("safe_name", "name_part")          # moved out of app.sources.link_items
KEPT_IN_LINK_ITEMS = ("is_media", "split_rel", "check_item_limit")
IO_MODULES = {"os", "io", "subprocess", "socket", "shutil", "tempfile", "requests", "urllib", "sys"}


# ---------------------------------------------------------------- helpers (pure, tested below)

def dotted_name(node):
    """'app.errors.JobStopped' for an Attribute chain rooted at a Name; None for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = dotted_name(node.value)
        return f"{head}.{node.attr}" if head else None
    return None


def absolute_module(level, module, package):
    """Absolute dotted name of an import (level 0 = as written). package is the importing module's package."""
    if not level:
        return module or ""
    base = package.split(".") if package else []
    base = base[: len(base) - (level - 1)] if level - 1 else base
    return ".".join(base + ([module] if module else []))


def moved_problems(source, package="app"):
    """Problems with references to the old step-10 paths: app.routes, app.errors (except job_errors) and
    the moved names imported from app.sources.link_items. Works on the AST, so comments and strings that
    only mention an old path are not reported."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            mod = absolute_module(node.level, node.module, package)
            names = [a.name for a in node.names]
            if mod == "app.routes" or mod.startswith("app.routes."):
                problems.append(f"from {mod} import ...")
            elif mod == "app.errors" and any(n != "job_errors" for n in names):
                problems.append(f"from app.errors import {', '.join(names)}")
            elif mod == "app" and any(n in ("routes", "errors") for n in names):
                problems.append(f"from app import {', '.join(n for n in names if n in ('routes', 'errors'))}")
            elif mod == "app.sources.link_items" and any(n in MOVED_TO_NAMES for n in names):
                problems.append(f"from app.sources.link_items import {', '.join(names)}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app.routes" or alias.name.startswith("app.routes."):
                    problems.append(f"import {alias.name}")
        elif isinstance(node, ast.Attribute):
            dotted = dotted_name(node)
            if dotted and (dotted == "app.routes" or dotted.startswith("app.routes.")):
                problems.append(dotted)
            elif dotted and dotted.startswith("app.errors.") and not dotted.startswith("app.errors.job_errors"):
                problems.append(dotted)
    return problems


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


def repo_python_sources():
    """(relative path, package, source) for app/, whisper_server.py and tests/ (this file excluded)."""
    out = []
    for path in sorted(APP.rglob("*.py")):
        rel = path.relative_to(REPO)
        out.append((rel.as_posix(), ".".join(rel.with_suffix("").parts[:-1]), path.read_text(encoding="utf-8")))
    entry = REPO / "whisper_server.py"
    out.append(("whisper_server.py", "", entry.read_text(encoding="utf-8")))
    for path in sorted((REPO / "tests").glob("*.py")):
        if path.resolve() != THIS_FILE:
            out.append((path.relative_to(REPO).as_posix(), "tests", path.read_text(encoding="utf-8")))
    return out


def _fresh_modules(code, tmp_path):
    """Run code in a new interpreter with the settings conftest uses; return the JSON it prints."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "SUMMARY_", "WHISPER_"))}
    env.update(WHISPER_ENV_FILE=str(tmp_path / "no-such.env"), INBOX_DIR=str(tmp_path / "inbox"),
               LOG_FILE=str(tmp_path / "t.log"), STATE_FILE=str(tmp_path / "s.json"), API_KEY="",
               DEVICE="cpu", COMPUTE_TYPE="int8")
    probe = ("import sys, json; sys.path.insert(0, sys.argv[1])\n" + code +
             "\nprint(json.dumps(sorted(m for m in sys.modules if m == 'app' or m.startswith('app.'))))\n")
    r = subprocess.run([sys.executable, "-c", probe, str(REPO)], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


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


# ---------------------------------------------------------------- old paths are gone

def test_app_routes_package_is_gone():
    assert not (APP / "routes").exists()
    assert importlib.util.find_spec("app.routes") is None


def test_app_errors_flat_module_is_gone_and_package_exists():
    assert not (APP / "errors.py").exists()
    assert (APP / "errors" / "job_errors.py").is_file()


def test_from_app_errors_import_jobstopped_fails_now():
    # the package __init__ is docstring-only: the names live in app.errors.job_errors
    with pytest.raises(ImportError):
        exec("from app.errors import JobStopped", {})


def test_app_errors_package_holds_no_exception_attributes():
    import app.errors as errors_pkg
    for name in ("JobStopped", "YtBlocked", "err_text"):
        assert not hasattr(errors_pkg, name), name


def test_app_names_package_holds_no_helpers():
    import app.names as names_pkg
    for name in MOVED_TO_NAMES:
        assert not hasattr(names_pkg, name), name


def test_link_items_no_longer_has_moved_names_but_keeps_its_own():
    for name in MOVED_TO_NAMES:
        assert not hasattr(link_items, name), name
    for name in KEPT_IN_LINK_ITEMS:
        assert callable(getattr(link_items, name)), name


def test_md_summary_route_module_has_router_and_no_old_module_name():
    assert md_summary_route.router is not None
    assert importlib.util.find_spec("app.jobs.md_summary_route") is not None


# ---------------------------------------------------------------- stale references (AST)

@pytest.mark.parametrize("source", [
    "from app.errors import JobStopped",
    "from app.errors import JobStopped, job_errors",
    "from app import errors",
    "from app import routes",
    "from app.routes import md_summary",
    "from app.routes.md_summary import router",
    "import app.routes.md_summary",
    "x = app.errors.JobStopped",
    "app.routes.md_summary.router",
    "from app.sources.link_items import safe_name",
    "from app.sources.link_items import is_media, name_part",
    "from ..errors import YtBlocked",
])
def test_moved_problems_flags_old_references(source):
    assert moved_problems(source, package="app.jobs")


@pytest.mark.parametrize("source", [
    "from app.errors.job_errors import JobStopped",
    "from app.errors import job_errors",
    "x = app.errors.job_errors.JobStopped",
    "from app.names.safe_names import safe_name, name_part",
    "from app.sources.link_items import is_media, split_rel, check_item_limit",
    "from app.jobs.md_summary_route import router",
    "# from app.errors import JobStopped  (a comment, not an import)",
    "doc = 'from app.routes import md_summary'",
    "from app import config, api",
])
def test_moved_problems_allows_new_references(source):
    assert moved_problems(source, package="app.jobs") == []


def test_moved_problems_resolves_relative_errors_import_inside_jobs():
    # from ..errors.job_errors inside app/jobs/x.py is app.errors.job_errors: allowed
    assert moved_problems("from ..errors.job_errors import JobStopped", package="app.jobs") == []
    assert moved_problems("from ..errors import JobStopped", package="app.jobs")


def test_no_source_refers_to_old_moved_paths():
    problems = {}
    for rel, package, source in repo_python_sources():
        found = moved_problems(source, package=package)
        if found:
            problems[rel] = found
    assert problems == {}


# ---------------------------------------------------------------- leaf modules: isolation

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


def test_fresh_interpreter_importing_names_loads_no_app_module_but_its_own(tmp_path):
    loaded = _fresh_modules("import app.names.safe_names", tmp_path)
    assert loaded == ["app", "app.names", "app.names.safe_names"]


def test_fresh_interpreter_importing_job_errors_loads_no_config(tmp_path):
    loaded = _fresh_modules("import app.errors.job_errors", tmp_path)
    assert loaded == ["app", "app.errors", "app.errors.job_errors"]


def test_fresh_interpreter_importing_files_uploads_does_not_load_sources(tmp_path):
    loaded = _fresh_modules("import app.files.uploads", tmp_path)
    assert not any(m.startswith(("app.sources", "app.jobs")) for m in loaded), loaded
    assert "app.names.safe_names" in loaded


# ---------------------------------------------------------------- JobStopped identity

JOBSTOPPED_HOLDERS = (
    "app.summary.llm", "app.transcription.transcribe", "app.jobs.worker", "app.jobs.url_job",
    "app.jobs.runners", "app.jobs.retries", "app.jobs.summary_step", "app.sources.download",
    "app.sources.cloud", "app.sources.youtube",
)


@pytest.mark.parametrize("module_name", JOBSTOPPED_HOLDERS)
def test_jobstopped_is_the_one_class_in_every_module(ws, module_name):
    module = importlib.import_module(module_name)
    assert module.JobStopped is job_errors.JobStopped


def test_jobstopped_is_the_one_class_in_the_facade(ws):
    assert ws.JobStopped is job_errors.JobStopped


@pytest.mark.parametrize("module_name", ("app.jobs.retries", "app.jobs.worker", "app.jobs.url_job",
                                         "app.sources.youtube"))
def test_ytblocked_is_the_one_class_in_every_module(ws, module_name):
    assert importlib.import_module(module_name).YtBlocked is job_errors.YtBlocked


@pytest.mark.parametrize("module_name", ("app.jobs.worker", "app.jobs.url_job", "app.sources.youtube"))
def test_err_text_is_the_one_function_in_every_module(ws, module_name):
    assert importlib.import_module(module_name).err_text is job_errors.err_text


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


def test_jobstopped_defined_in_job_errors_module_only():
    assert job_errors.JobStopped.__module__ == "app.errors.job_errors"
    assert job_errors.YtBlocked.__module__ == "app.errors.job_errors"


# ---------------------------------------------------------------- POST /v1/summary/md after the move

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


def _post_summary_routes(application):
    return [r for r in _flat_api_routes(application.routes) if r.path == "/v1/summary/md"]


def test_summary_md_route_is_registered_exactly_once(ws):
    routes = _post_summary_routes(ws.app)
    assert len(routes) == 1
    assert routes[0].methods == {"POST"}


def test_summary_md_route_endpoint_comes_from_the_new_module(ws):
    (route,) = _post_summary_routes(ws.app)
    assert route.endpoint is md_summary_route.summarize_md_files
    assert route.endpoint.__module__ == "app.jobs.md_summary_route"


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


def test_summary_md_get_is_405_not_404(ws):
    assert _asgi_status(ws.app, "GET", "/v1/summary/md") == 405


@pytest.mark.parametrize("path", ["/v1/summary%2Fmd", "/V1/summary/md", "/v1/summary/md/x"])
def test_summary_md_wrong_spellings_are_not_routed(ws, path):
    assert _asgi_status(ws.app, "POST", path) == 404


# ---------------------------------------------------------------- safe_name / name_part (plain data)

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


# ---------------------------------------------------------------- link_items: what stayed (plain data)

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
