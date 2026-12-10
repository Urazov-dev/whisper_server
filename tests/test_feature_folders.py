"""Feature folders of app/: the moved modules live in their folder, no flat module is left at app/ top level,
every package __init__ is a docstring-only file, and the folder import graph has no cycle (in particular
sources must not import jobs any more). Offline: reads source files with ast, imports nothing from the app.

The checks are plain functions so the edge cases (a cycle of three folders, a __init__ with code, an empty
docstring, a stale import written as text) run on synthetic input."""
import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "app"
THIS_FILE = Path(__file__).resolve()

# folder -> modules moved into it without renames (dev-workflow 0.3.0 "Folders by feature")
MOVED = {
    "transcription": ("audio", "models", "transcribe"),
    "results": ("render", "formats", "result_files"),
    "files": ("local_files", "uploads", "web_page"),
}
OLD_FLAT_NAMES = tuple(name for names in MOVED.values() for name in names)
FEATURE_FOLDERS = ("jobs", "results", "sources", "summary", "transcription", "files", "clock", "startup",
                   "errors", "names")


# ---------------------------------------------------------------- helpers (pure, tested below)

def find_cycle(graph):
    """Return one cycle as a list of nodes (first == last), or None. graph: node -> set of nodes."""
    state, stack = {}, []

    def visit(node):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return stack[stack.index(nxt):] + [nxt]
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
    is_doc = (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
              and isinstance(first.value.value, str))
    if not is_doc:
        return "no docstring"
    if not (ast.get_docstring(tree) or "").strip():
        return "empty docstring"
    if len(tree.body) > 1:
        return "code after the docstring"
    return None


OLD_REF = re.compile(r"\bapp\.(" + "|".join(OLD_FLAT_NAMES) + r")\b")
FROM_APP = re.compile(r"^\s*from app import (.+)$", re.MULTILINE)


def stale_refs(text):
    """References to the old flat module paths (imports or dotted patch targets) found in a source text."""
    found = [m.group(0) for m in OLD_REF.finditer(text)]
    for m in FROM_APP.finditer(text):
        names = [n.split(" as ")[0].strip() for n in m.group(1).split(",")]
        found += [f"from app import {n}" for n in names if n in OLD_FLAT_NAMES]
    return found


def repo_python_files():
    files = [p for p in APP.rglob("*.py")]
    files += [p for p in (REPO / "tests").glob("*.py") if p.resolve() != THIS_FILE]
    files.append(REPO / "whisper_server.py")
    return files


# ---------------------------------------------------------------- moved modules, old paths

@pytest.mark.parametrize("folder,name", [(f, n) for f, names in MOVED.items() for n in names])
def test_moved_module_lives_in_its_folder(folder, name):
    assert (APP / folder / f"{name}.py").is_file()


@pytest.mark.parametrize("name", OLD_FLAT_NAMES)
def test_no_flat_module_left_at_app_top_level(name):
    assert not (APP / f"{name}.py").exists()


def test_no_source_refers_to_an_old_flat_module_path():
    problems = {}
    for path in repo_python_files():
        found = stale_refs(path.read_text(encoding="utf-8"))
        if found:
            problems[str(path.relative_to(REPO))] = found
    assert problems == {}


@pytest.mark.parametrize("text", [
    "from app.render import render",
    "import app.transcribe",
    "mock.patch('app.models.manager')",
    "from app import api, transcribe as t",
    "from app import web_page",
])
def test_stale_ref_detector_flags_old_paths(text):
    assert stale_refs(text)


@pytest.mark.parametrize("text", [
    "from app.transcription.transcribe import transcribe_audio",
    "import app.transcription.models",
    "monkeypatch.setattr('app.results.render.render', f)",
    "from app.results import render",
    "from app import config, api",
    "'app.transcription.transcribe.transcribe_audio' and 'whisper_app.render'",
])
def test_stale_ref_detector_allows_new_paths(text):
    assert stale_refs(text) == []


# ---------------------------------------------------------------- package markers

def test_feature_folders_exist_with_init():
    for folder in FEATURE_FOLDERS:
        assert (APP / folder / "__init__.py").is_file(), folder


def test_every_app_folder_with_code_is_a_package():
    folders = [p for p in APP.iterdir() if p.is_dir() and p.name != "__pycache__"
               and any(p.rglob("*.py"))]
    assert len(folders) >= len(FEATURE_FOLDERS)  # the real tree, not an empty glob
    assert [p.name for p in folders if not (p / "__init__.py").is_file()] == []


PACKAGE_INITS = sorted(p.relative_to(REPO).as_posix() for p in APP.glob("**/__init__.py"))


@pytest.mark.parametrize("rel", PACKAGE_INITS)
def test_package_init_is_docstring_only(rel):
    assert package_problem(REPO / rel) is None


@pytest.mark.parametrize("source,reason", [
    ("", "empty file"),
    ("   \n\n", "empty file"),
    ("# just a comment\n", "no statements (comments only)"),
    ("x = 1\n", "no docstring"),
    ('"""   """\n', "empty docstring"),
    ('"""Doc."""\nx = 1\n', "code after the docstring"),
    ('"""Doc."""\nimport os\n', "code after the docstring"),
])
def test_package_problem_flags_bad_markers(tmp_path, source, reason):
    path = tmp_path / "__init__.py"
    path.write_text(source, encoding="utf-8")
    assert package_problem(path) == reason


@pytest.mark.parametrize("source", [
    '"""Один абзац.\n\nLayer: none."""\n',
    '"""Doc with CRLF."""\r\n',
    '"""Emoji ✓ and Hebrew שלום."""\n',
])
def test_package_problem_accepts_docstring_only(tmp_path, source):
    path = tmp_path / "__init__.py"
    path.write_bytes(source.encode("utf-8"))
    assert package_problem(path) is None


# ---------------------------------------------------------------- import graph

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


@pytest.mark.parametrize("graph,expected", [
    ({"a": {"b"}, "b": {"c"}, "c": {"a"}}, ["a", "b", "c", "a"]),
    ({"a": {"a"}}, ["a", "a"]),
    ({"a": {"b"}, "b": set()}, None),
    ({}, None),
    ({"a": {"b", "c"}, "b": {"c"}, "c": set()}, None),
])
def test_find_cycle_on_synthetic_graphs(graph, expected):
    assert find_cycle(graph) == expected


def test_app_import_refs_resolves_relative_and_bare_app_imports(tmp_path):
    pkg = tmp_path / "app"
    (pkg / "jobs").mkdir(parents=True)
    (pkg / "sources").mkdir()
    (pkg / "jobs" / "__init__.py").write_text('"""Doc."""\n', encoding="utf-8")
    (pkg / "sources" / "__init__.py").write_text('"""Doc."""\n', encoding="utf-8")
    (pkg / "jobs" / "a.py").write_text("from ..sources import download\nfrom app import sources\n",
                                       encoding="utf-8")
    (pkg / "sources" / "b.py").write_text("import app.jobs.store\n", encoding="utf-8")
    graph = folder_graph(pkg)
    assert graph == {"jobs": {"sources"}, "sources": {"jobs"}}
    assert find_cycle(graph) is not None
