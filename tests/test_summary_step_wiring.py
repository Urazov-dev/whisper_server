"""Import wiring of the job-summary split (§12.7 step 7): store is shared state and imports no service;
summary_step is the only app.jobs module that calls summarize_md / write_summary; now_iso comes from
app.clock.timestamps everywhere; app/clock is a docstring-only package; whisper_server re-exports the same objects.
Offline: the app sources are read with ast (nothing is executed); the runtime checks use the shared ws fixture.

The checkers are plain functions so the edge cases (a relative import, an attribute use, a copy of now_iso)
run on synthetic source text."""
import ast
from pathlib import Path

import pytest

from app.clock import timestamps
from app.jobs import md_summary, runners, store, summary_step, url_job, worker
from app.results import render

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "app"
ROOT_ENTRY = REPO / "tests" / "server_facade.py"  # the re-exports moved here from whisper_server.py

STORE_FORBIDDEN_PREFIXES = ("app.summary", "app.errors", "app.results.render")
STORE_ALLOWED_JOBS = ("app.jobs.state_file",)
SUMMARY_FUNCS = ("summarize_md", "write_summary")
CLOCK_USERS = ("app/results/render.py", "app/jobs/store.py", "app/jobs/worker.py", "app/jobs/runners.py",
               "app/jobs/url_job.py", "app/jobs/md_summary.py")


# ---------------------------------------------------------------- helpers (pure, tested below)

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


def from_import_origins(tree, name):
    """Modules that `from <module> import name` takes the name from (module level or inside a function)."""
    origins = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level:
            for a in node.names:
                if a.name == name and a.asname is None:
                    origins.add(node.module or "")
    return origins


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


def summarize_violations(tree):
    """Use of summarize_md / write_summary outside summary_step: a from-import, or an attribute of any module."""
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "app.summary.summarize":
            bad += [f"from-import {a.name}" for a in node.names if a.name in SUMMARY_FUNCS]
        if isinstance(node, ast.Attribute) and node.attr in SUMMARY_FUNCS:
            bad.append(f"attribute {node.attr}")
    return bad


def code_statements(tree):
    """Module statements other than a leading docstring (a package marker must have none)."""
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    return body


def app_files():
    return sorted(p for p in APP.rglob("*.py") if "__pycache__" not in p.parts)


def all_entry_files():
    return app_files() + [ROOT_ENTRY]


# ---------------------------------------------------------------- helper edge cases (synthetic text)

def test_resolved_imports_sees_plain_and_from_forms():
    tree = parse_text("import app.errors\nfrom app.results import render\nfrom app import summary\n")
    assert set(resolved_imports(tree)) == {"app.errors", "app.results.render", "app.summary"}


def test_resolved_imports_ignores_relative_form():
    tree = parse_text("from . import render\nfrom ..errors import JobStopped\n")
    assert resolved_imports(tree) == []


def test_store_violations_flags_service_import_forms():
    for src in ("from app.summary.summarize import write_summary\n",
                "from app import errors\n",
                "from app.results import render\n",
                "import app.summary.summarize\n"):
        assert store_violations(parse_text(src)), src


def test_store_violations_allows_state_file_and_result_files():
    src = "from app.jobs import state_file\nfrom app.results import result_files\nfrom app import config\n"
    assert store_violations(parse_text(src)) == []


def test_store_violations_flags_other_jobs_module():
    assert store_violations(parse_text("from app.jobs import summary_step\n"))


def test_store_violations_flags_summary_names_in_any_form():
    assert store_violations(parse_text("def job_summary(job):\n    pass\n"))
    assert store_violations(parse_text("x = store.summary_lang_for\n"))
    assert store_violations(parse_text("y = summarize_md\n"))


def test_summarize_violations_flags_from_import_and_attribute():
    assert summarize_violations(parse_text("from app.summary.summarize import summarize_md\n"))
    assert summarize_violations(parse_text("from app.summary import summarize as s\ns.write_summary(1)\n"))
    assert summarize_violations(parse_text("from app.summary.summarize import md_language\n")) == []


def test_from_import_origins_collects_every_source():
    tree = parse_text("from app.clock.timestamps import now_iso\ndef f():\n    from app.results.render import now_iso\n")
    assert from_import_origins(tree, "now_iso") == {"app.clock.timestamps", "app.results.render"}


def test_defines_and_loads_detect_only_their_kind():
    tree = parse_text("def now_iso():\n    return 1\nx = now_iso()\n")
    assert defines(tree, "now_iso") and loads(tree, "now_iso")
    assert not defines(parse_text("x = now_iso()\n"), "now_iso")


def test_code_statements_flags_code_after_docstring_only():
    assert code_statements(parse_text('"""doc"""\n')) == []
    assert code_statements(parse_text('"""doc"""\nVALUE = 1\n'))
    assert code_statements(parse_text("VALUE = 1\n"))
    assert code_statements(parse_text("# comment only\n")) == []


# ---------------------------------------------------------------- store: shared state, no services

def test_store_imports_no_service_module():
    assert store_violations(parse_file(APP / "jobs" / "store.py")) == []


def test_store_has_no_summary_entry_point_at_runtime():
    assert not hasattr(store, "job_summary")
    assert not hasattr(store, "summary_lang_for")


def test_store_takes_now_iso_from_clock():
    assert from_import_origins(parse_file(APP / "jobs" / "store.py"), "now_iso") == {"app.clock.timestamps"}


# ---------------------------------------------------------------- summary_step: the only summarize user in app/jobs

def test_summary_step_imports_the_model_functions_and_defines_the_entry_points():
    tree = parse_file(APP / "jobs" / "summary_step.py")
    names = {a for a in ("summarize_md", "write_summary")
             if from_import_origins(tree, a) == {"app.summary.summarize"}}
    assert names == {"summarize_md", "write_summary"}
    assert defines(tree, "job_summary") and defines(tree, "summary_lang_for")


def test_no_other_jobs_module_calls_the_model_functions():
    offenders = {}
    for path in sorted((APP / "jobs").glob("*.py")):
        if path.name == "summary_step.py":
            continue
        bad = summarize_violations(parse_file(path))
        if bad:
            offenders[path.name] = bad
    assert offenders == {}


def test_callers_reach_the_summary_through_summary_step():
    """Callers reach the summary through summary_step: runners, url_job and md_summary import the module."""
    for rel in ("runners", "url_job", "md_summary"):
        tree = parse_file(APP / "jobs" / f"{rel}.py")
        assert "app.jobs.summary_step" in resolved_imports(tree), rel


# ---------------------------------------------------------------- now_iso: one definition, one import origin

@pytest.mark.parametrize("rel", CLOCK_USERS)
def test_clock_users_import_now_iso_from_timestamps(rel):
    assert from_import_origins(parse_file(REPO / rel), "now_iso") == {"app.clock.timestamps"}


def test_now_iso_is_defined_only_in_timestamps():
    owners = [p.relative_to(REPO).as_posix() for p in all_entry_files() if defines(parse_file(p), "now_iso")]
    assert owners == ["app/clock/timestamps.py"]


def test_now_iso_is_used_only_where_imported_from_timestamps():
    for p in all_entry_files():
        if p.name == "timestamps.py" and p.parent.name == "clock":
            continue
        tree = parse_file(p)
        if loads(tree, "now_iso"):
            origins = from_import_origins(tree, "now_iso")
            assert origins == {"app.clock.timestamps"}, (p.name, origins)


def test_no_module_imports_now_iso_from_render_any_more():
    for p in all_entry_files():
        assert "app.results.render" not in from_import_origins(parse_file(p), "now_iso"), p.name


def test_runtime_now_iso_is_one_object_everywhere():
    for mod in (render, store, worker, runners, url_job, md_summary):
        assert mod.now_iso is timestamps.now_iso, mod.__name__


# ---------------------------------------------------------------- app/clock: a docstring-only package

def test_clock_package_has_only_marker_and_timestamps():
    names = sorted(p.name for p in (APP / "clock").iterdir() if p.name != "__pycache__")
    assert names == ["__init__.py", "timestamps.py"]


def test_clock_init_has_no_code():
    assert code_statements(parse_file(APP / "clock" / "__init__.py")) == []


def test_timestamps_depends_on_nothing_in_app():
    assert [n for n in resolved_imports(parse_file(APP / "clock" / "timestamps.py")) if n.startswith("app")] == []


# ---------------------------------------------------------------- test facade (tests/server_facade.py): re-exports are the same objects

def test_facade_imports_moved_names_from_new_places():
    tree = parse_file(ROOT_ENTRY)
    assert from_import_origins(tree, "summary_lang_for") == {"app.jobs.summary_step"}
    assert from_import_origins(tree, "now_iso") == {"app.clock.timestamps"}
    assert not defines(tree, "summary_lang_for") and not defines(tree, "now_iso")


def test_facade_reexports_are_the_same_objects(ws):
    assert ws.summary_lang_for is summary_step.summary_lang_for
    assert ws.now_iso is timestamps.now_iso


def test_facade_keeps_render_names_and_summary_model_names(ws):
    assert ws.render_md is render.render_md
    assert ws.main_language is render.main_language
    from app.summary import summarize
    assert ws.summarize_md is summarize.summarize_md
    assert ws.write_summary is summarize.write_summary


def test_moved_functions_report_their_new_module():
    assert summary_step.job_summary.__module__ == "app.jobs.summary_step"
    assert summary_step.summary_lang_for.__module__ == "app.jobs.summary_step"
    assert timestamps.now_iso.__module__ == "app.clock.timestamps"
