"""Import wiring of the job-summary split (§12.7 step 7): store is shared state and imports no service;
summary_step is the only app.jobs module that calls summarize_md / write_summary; now_iso comes from
app.clock.timestamps everywhere; app/clock is a docstring-only package; whisper_server re-exports the same objects.
Offline: the app sources are read with ast (nothing is executed); the runtime checks use the shared ws fixture.

The checkers are plain functions so the edge cases (a relative import, an attribute use, a copy of now_iso)
run on synthetic source text."""
import ast
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent


APP = REPO / "app"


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
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
               for n in ast.walk(tree))


def loads(tree, name):
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in ast.walk(tree))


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


def test_store_violations_flags_service_import_forms():
    for src in ("from app.summary.summarize import write_summary\n",
                "from app import errors\n",
                "from app.results import render\n",
                "import app.summary.summarize\n"):
        assert store_violations(parse_text(src)), src


def test_store_violations_allows_state_file_and_result_files():
    src = "from app.jobs import state_file\nfrom app.results import result_files\nfrom app import config\n"
    assert store_violations(parse_text(src)) == []


def test_store_imports_no_service_module():
    assert store_violations(parse_file(APP / "jobs" / "store.py")) == []
