"""Folder and import rules of app/: every package __init__ is a docstring-only file, the folder import graph has
no cycle (sources never import jobs), pure modules import no I/O, store imports no service module. Offline: reads source files with ast, imports nothing from the app.

The checks are plain functions so the edge cases (a cycle of three folders, a __init__ with code, an empty
docstring, a stale import written as text) run on synthetic input."""

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


APP = REPO / "app"


FEATURE_FOLDERS = (
    "jobs",
    "results",
    "sources",
    "summary",
    "transcription",
    "files",
    "clock",
    "startup",
    "errors",
    "names",
)


def find_cycle(graph):
    """Return one cycle as a list of nodes (first == last), or None. graph: node -> set of nodes."""
    state, stack = {}, []

    def visit(node):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return stack[stack.index(nxt) :] + [nxt]
            if nxt not in state:
                cycle = visit(nxt)
                if cycle:
                    return cycle
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if node not in state:
            cycle = visit(node)
            if cycle:
                return cycle
    return None


def app_import_refs(app_dir=APP):
    """(source folder or None, first name after app, path) for every import of an app module.
    Source is None for top-level modules (api.py, config.py ...). Relative imports are resolved."""
    refs = []
    for path in sorted(app_dir.rglob("*.py")):
        rel = path.relative_to(app_dir).parts
        src = rel[0] if len(rel) > 1 else None
        package = list(path.relative_to(app_dir.parent).with_suffix("").parts[:-1])  # ['app', 'jobs']
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            pairs = []  # (dotted module, imported name or None)
            if isinstance(node, ast.Import):
                pairs = [(a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package[: len(package) - (node.level - 1)]
                    mod = ".".join(base + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                pairs = [(mod, a.name) for a in node.names]
            for mod, name in pairs:
                parts = mod.split(".")
                if parts[0] != "app":
                    continue
                if len(parts) > 1:
                    refs.append((src, parts[1], path))
                elif name:  # from app import jobs
                    refs.append((src, name, path))
    return refs


def folder_graph(app_dir=APP):
    """folder -> set of other folders it imports (top-level modules and self-imports are left out)."""
    folders = {p.parent.name for p in app_dir.glob("*/__init__.py")}
    graph = {f: set() for f in folders}
    for src, dst, _path in app_import_refs(app_dir):
        if src and dst in folders and dst != src:
            graph[src].add(dst)
    return graph


def package_problem(path):
    """None when the file is a docstring-only package marker, otherwise the reason it is not."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return "empty file"
    tree = ast.parse(text, filename=str(path))
    if not tree.body:
        return "no statements (comments only)"
    first = tree.body[0]
    is_doc = (
        isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    )
    if not is_doc:
        return "no docstring"
    if not (ast.get_docstring(tree) or "").strip():
        return "empty docstring"
    if len(tree.body) > 1:
        return "code after the docstring"
    return None


PACKAGE_INITS = sorted(p.relative_to(REPO).as_posix() for p in APP.glob("**/__init__.py"))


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
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open"
        for n in ast.walk(ast.parse(source))
    )


JOBS_DIR = REPO / "app" / "jobs"


def _imports(path):
    """(module names, (module, name) pairs) from every import statement in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods, pairs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            pairs.update((node.module or "", a.name) for a in node.names)
    return mods, pairs


SOURCES = REPO / "app" / "sources"


FORBIDDEN_IN_SERVICE = {
    "subprocess",
    "os",
    "threading",
    "requests",
    "urllib",
    "socket",
    "http",
    "shutil",
    "tempfile",
    "time",
    "yt_dlp",
    "faster_whisper",
    "numpy",
}


STORE_FORBIDDEN_PREFIXES = ("app.summary", "app.errors", "app.results.render")


STORE_ALLOWED_JOBS = ("app.jobs.state_file",)


def parse_text(text, name="<synthetic>"):
    return ast.parse(text, filename=name)


def parse_file(path):
    return ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))


def resolved_imports(tree):
    """Full dotted names brought in by the module: `import a.b` -> 'a.b'; `from a import b` -> 'a.b'.
    Relative imports are skipped (the app uses absolute imports only)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            base = node.module or ""
            out += [f"{base}.{a.name}" if base else a.name for a in node.names]
    return out


def defines(tree, name):
    return any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name for n in ast.walk(tree)
    )


def loads(tree, name):
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in ast.walk(tree))


SUMMARY_FUNCS = ("summarize_md", "write_summary")


def summarize_violations(tree):
    """Use of summarize_md / write_summary outside summary_step: a from-import, or an attribute of any module."""
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "app.summary.summarize":
            bad += [f"from-import {a.name}" for a in node.names if a.name in SUMMARY_FUNCS]
        if isinstance(node, ast.Attribute) and node.attr in SUMMARY_FUNCS:
            bad.append(f"attribute {node.attr}")
    return bad


def store_violations(tree):
    """What the shared-state module must not hold: a service import, or a summary name (def, use, import)."""
    bad = []
    for full in resolved_imports(tree):
        if full.startswith(STORE_FORBIDDEN_PREFIXES):
            bad.append(f"imports {full}")
        if full.startswith("app.jobs.") and full not in STORE_ALLOWED_JOBS:
            bad.append(f"imports {full}")
    for name in ("job_summary", "summary_lang_for", "summarize_md", "write_summary", "md_language"):
        if defines(tree, name) or loads(tree, name):
            bad.append(f"names {name}")
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == name:
                bad.append(f"attribute {name}")
            if isinstance(n, ast.alias) and n.name == name:
                bad.append(f"imports name {name}")
    return bad


# ---------------------------------------------------------------- feature folders


def test_feature_folders_exist_with_init():
    for folder in FEATURE_FOLDERS:
        assert (APP / folder / "__init__.py").is_file(), folder


def test_every_app_folder_with_code_is_a_package():
    folders = [p for p in APP.iterdir() if p.is_dir() and p.name != "__pycache__" and any(p.rglob("*.py"))]
    assert len(folders) >= len(FEATURE_FOLDERS)  # the real tree, not an empty glob
    assert [p.name for p in folders if not (p / "__init__.py").is_file()] == []


@pytest.mark.parametrize("rel", PACKAGE_INITS)
def test_package_init_is_docstring_only(rel):
    assert package_problem(REPO / rel) is None


@pytest.mark.parametrize(
    "source,reason",
    [
        ("", "empty file"),
        ("   \n\n", "empty file"),
        ("# just a comment\n", "no statements (comments only)"),
        ("x = 1\n", "no docstring"),
        ('"""   """\n', "empty docstring"),
        ('"""Doc."""\nx = 1\n', "code after the docstring"),
        ('"""Doc."""\nimport os\n', "code after the docstring"),
    ],
)
def test_package_problem_flags_bad_markers(tmp_path, source, reason):
    path = tmp_path / "__init__.py"
    path.write_text(source, encoding="utf-8")
    assert package_problem(path) == reason


@pytest.mark.parametrize(
    "source",
    [
        '"""Один абзац.\n\nLayer: none."""\n',
        '"""Doc with CRLF."""\r\n',
        '"""Emoji ✓ and Hebrew שלום."""\n',
    ],
)
def test_package_problem_accepts_docstring_only(tmp_path, source):
    path = tmp_path / "__init__.py"
    path.write_bytes(source.encode("utf-8"))
    assert package_problem(path) is None


def test_folder_import_graph_has_no_cycle():
    graph = folder_graph()
    assert set(FEATURE_FOLDERS) <= set(graph)
    assert find_cycle(graph) is None


def test_sources_and_lower_folders_do_not_import_jobs():
    graph = folder_graph()
    for folder in ("sources", "transcription", "summary", "results", "files"):
        assert "jobs" not in graph[folder], folder


def test_download_module_does_not_import_jobs_package():
    text = (APP / "sources" / "download.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import) app\.jobs\b", text, re.MULTILINE)
    assert not re.search(r"^\s*from app import .*\bjobs\b", text, re.MULTILINE)


def test_no_folder_imports_transport_layer():
    # api.py and the entry point are transport: folders must not import them
    bad = [(src, dst, path) for src, dst, path in app_import_refs() if src and dst in ("api", "whisper_server")]
    assert bad == []


@pytest.mark.parametrize(
    "graph,expected",
    [
        ({"a": {"b"}, "b": {"c"}, "c": {"a"}}, ["a", "b", "c", "a"]),
        ({"a": {"a"}}, ["a", "a"]),
        ({"a": {"b"}, "b": set()}, None),
        ({}, None),
        ({"a": {"b", "c"}, "b": {"c"}, "c": set()}, None),
    ],
)
def test_find_cycle_on_synthetic_graphs(graph, expected):
    assert find_cycle(graph) == expected


def test_app_import_refs_resolves_relative_and_bare_app_imports(tmp_path):
    pkg = tmp_path / "app"
    (pkg / "jobs").mkdir(parents=True)
    (pkg / "sources").mkdir()
    (pkg / "jobs" / "__init__.py").write_text('"""Doc."""\n', encoding="utf-8")
    (pkg / "sources" / "__init__.py").write_text('"""Doc."""\n', encoding="utf-8")
    (pkg / "jobs" / "a.py").write_text("from ..sources import download\nfrom app import sources\n", encoding="utf-8")
    (pkg / "sources" / "b.py").write_text("import app.jobs.store\n", encoding="utf-8")
    graph = folder_graph(pkg)
    assert graph == {"jobs": {"sources"}, "sources": {"jobs"}}
    assert find_cycle(graph) is not None


# ---------------------------------------------------------------- pure modules import no I/O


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


# ---------------------------------------------------------------- jobs modules import direction


def test_runners_does_not_import_url_job_or_retries():
    mods, _ = _imports(JOBS_DIR / "runners.py")
    assert "app.jobs.url_job" not in mods
    assert "app.jobs.retries" not in mods


def test_retries_imports_nothing_from_app_jobs():
    mods, _ = _imports(JOBS_DIR / "retries.py")
    assert not [m for m in mods if m.startswith("app.jobs")]


# ---------------------------------------------------------------- sources import direction


def test_link_items_has_no_io_or_adapter_imports():
    mods, _ = _imports(SOURCES / "link_items.py")
    bad = sorted(m for m in mods if m.split(".")[0] in FORBIDDEN_IN_SERVICE)
    assert bad == []


def test_link_items_does_not_import_jobs_or_sources_adapters():
    mods, _ = _imports(SOURCES / "link_items.py")
    bad = sorted(
        m
        for m in mods
        if m.startswith(("app.jobs", "app.sources.download", "app.sources.cloud", "app.sources.youtube"))
    )
    assert bad == []


def test_download_does_not_import_cloud_or_youtube_no_cycle():
    mods, pairs = _imports(SOURCES / "download.py")
    assert not any(m.startswith(("app.sources.cloud", "app.sources.youtube")) for m in mods)
    assert ("app.sources", "cloud") not in pairs and ("app.sources", "youtube") not in pairs


# ---------------------------------------------------------------- store imports no service


def test_store_violations_flags_service_import_forms():
    for src in (
        "from app.summary.summarize import write_summary\n",
        "from app import errors\n",
        "from app.results import render\n",
        "import app.summary.summarize\n",
    ):
        assert store_violations(parse_text(src)), src


def test_store_violations_allows_state_file_and_result_files():
    src = "from app.jobs import state_file\nfrom app.results import result_files\nfrom app import config\n"
    assert store_violations(parse_text(src)) == []


def test_store_imports_no_service_module():
    assert store_violations(parse_file(APP / "jobs" / "store.py")) == []


def test_summarize_violations_flags_from_import_and_attribute():
    assert summarize_violations(parse_text("from app.summary.summarize import write_summary\n"))
    assert summarize_violations(parse_text("from app.summary import summarize\nsummarize.summarize_md('x')\n"))
    assert summarize_violations(parse_text("from app.summary.summarize import add_index\n")) == []


def test_no_other_jobs_module_calls_the_model_functions():
    """Only summary_step calls summarize_md / write_summary: every job kind gets the same language, progress and errors."""
    offenders = {}
    for path in sorted((APP / "jobs").glob("*.py")):
        if path.name == "summary_step.py":
            continue
        bad = summarize_violations(parse_file(path))
        if bad:
            offenders[path.name] = bad
    assert offenders == {}


# ---------------------------------------------------------------- the job list has two owners


JOB_LIST_OWNERS = (JOBS_DIR / "store.py", JOBS_DIR / "transitions.py")


def raw_job_list_uses(tree):
    """Lines that name JOBS or JOB_EVENTS, imported or as an attribute (store.JOBS)."""
    found = []
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else [getattr(node, "attr", "")]
        found += [node.lineno for name in names if name in ("JOBS", "JOB_EVENTS")]
    return found


def test_only_the_owners_touch_the_job_list():
    # Risk: a check of the status and its change in two steps outside the lock: a job is stopped and runs on.
    assert raw_job_list_uses(parse_text("from app.jobs.store import JOBS\n")) == [1]
    assert raw_job_list_uses(parse_text("from app.jobs import store\nstore.JOB_EVENTS.pop(1)\n")) == [2]
    offenders = {str(p): raw_job_list_uses(parse_file(p)) for p in APP.rglob("*.py") if p not in JOB_LIST_OWNERS}
    assert {name: lines for name, lines in offenders.items() if lines} == {}
