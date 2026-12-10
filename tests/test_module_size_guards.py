"""Size guards for the code split of step 11: no function in app/ longer than 60 lines, every module header
(the module docstring) 5-10 lines, job_worker keeps its try/finally, and the helpers of the four splits exist.
Offline: reads source files with ast only. The checkers are plain functions, so the edge cases (a 61-line
function, a 4-line header, a header of a module without a docstring, a function with a nested def) run on temp files."""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MAX_FUNCTION_LINES = 60
HEADER_MIN, HEADER_MAX = 5, 10


def app_modules(root=REPO):
    """Non-empty .py modules of the app package plus whisper_server.py (the entry point has a header too)."""
    mods = sorted((root / "app").rglob("*.py")) + [root / "whisper_server.py"]
    return [p for p in mods if p.read_bytes().strip()]


def long_functions(path, limit=MAX_FUNCTION_LINES):
    """(name, line count) of every def / async def in the file longer than limit lines (nested defs included)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n = node.end_lineno - node.lineno + 1
            if n > limit:
                out.append((node.name, n))
    return out


def header_lines(path):
    """Number of lines of the module docstring, or None when the module has no docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if not tree.body or not isinstance(tree.body[0], ast.Expr) or not isinstance(tree.body[0].value, ast.Constant) \
            or not isinstance(tree.body[0].value.value, str):
        return None
    node = tree.body[0]
    return node.end_lineno - node.lineno + 1


def header_problem(path, low=HEADER_MIN, high=HEADER_MAX):
    n = header_lines(path)
    if n is None:
        return "no module docstring"
    if not low <= n <= high:
        return f"header is {n} lines, expected {low}-{high}"
    return None


# --- checker edge cases on temp files ---------------------------------------------------------------

def _write(tmp_path, text, name="mod.py"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_function_of_exactly_limit_lines_passes(tmp_path):
    body = "\n".join(f"    x{i} = {i}" for i in range(MAX_FUNCTION_LINES - 1))
    p = _write(tmp_path, f"def f():\n{body}\n")
    assert len(f"def f():\n{body}".split("\n")) == MAX_FUNCTION_LINES
    assert long_functions(p) == []


def test_function_one_line_over_limit_is_reported(tmp_path):
    body = "\n".join(f"    x{i} = {i}" for i in range(MAX_FUNCTION_LINES))
    p = _write(tmp_path, f"def too_long():\n{body}\n")
    assert long_functions(p) == [("too_long", MAX_FUNCTION_LINES + 1)]


def test_nested_function_is_counted_on_its_own(tmp_path):
    body = "\n".join(f"        y{i} = {i}" for i in range(MAX_FUNCTION_LINES))
    p = _write(tmp_path, f"def outer():\n    def inner():\n{body}\n    return inner\n")
    # outer = def + inner (MAX+1 lines) + return: MAX+3 lines; both are over the limit
    assert sorted(long_functions(p)) == [("inner", MAX_FUNCTION_LINES + 1), ("outer", MAX_FUNCTION_LINES + 3)]


def test_async_function_is_checked_too(tmp_path):
    body = "\n".join(f"    x{i} = {i}" for i in range(MAX_FUNCTION_LINES))
    p = _write(tmp_path, f"async def slow():\n{body}\n")
    assert long_functions(p) == [("slow", MAX_FUNCTION_LINES + 1)]


def test_header_of_five_and_ten_lines_passes(tmp_path):
    five = _write(tmp_path, '"""one\ntwo\nthree\nfour\nfive"""\n', "five.py")
    ten = _write(tmp_path, '"""' + "\n".join(f"l{i}" for i in range(10)) + '"""\n', "ten.py")
    assert header_problem(five) is None and header_problem(ten) is None


@pytest.mark.parametrize("lines", [1, 4, 11, 20])
def test_header_outside_range_is_reported(tmp_path, lines):
    text = '"""' + "\n".join(f"l{i}" for i in range(lines)) + '"""\n'
    p = _write(tmp_path, text, f"h{lines}.py")
    assert header_problem(p) == f"header is {lines} lines, expected 5-10"


def test_module_without_docstring_is_reported(tmp_path):
    p = _write(tmp_path, "import os\n\nVALUE = 1\n", "nodoc.py")
    assert header_problem(p) == "no module docstring"


def test_string_that_is_not_first_statement_is_not_a_header(tmp_path):
    p = _write(tmp_path, "import os\n\"\"\"not a header\"\"\"\n", "late.py")
    assert header_problem(p) == "no module docstring"


# --- the real code --------------------------------------------------------------------------------

def test_real_app_package_has_modules_to_check():
    mods = app_modules()
    assert len(mods) >= 25  # the real tree, not an empty glob
    assert REPO / "whisper_server.py" in mods


def test_no_function_in_app_is_longer_than_60_lines():
    too_long = {}
    for p in app_modules():
        if p.name == "whisper_server.py":  # the rule is about the app package
            continue
        found = long_functions(p)
        if found:
            too_long[str(p.relative_to(REPO))] = found
    assert too_long == {}


# package __init__.py files carry a short package note; the header rule is for modules (as in test_layer_headers)
@pytest.mark.parametrize("path", [p for p in app_modules() if p.name != "__init__.py"],
                         ids=lambda p: str(p.relative_to(REPO)))
def test_module_header_is_5_to_10_lines(path):
    assert header_problem(path) is None


def test_job_worker_keeps_try_finally_around_the_steps():
    tree = ast.parse((REPO / "app" / "jobs" / "worker.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "job_worker")
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)]
    assert any(t.finalbody for t in tries), "job_worker must keep its try/finally"
    finally_calls = {c.func.id for t in tries for stmt in t.finalbody for c in ast.walk(stmt)
                     if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert "_finish_job" in finally_calls


@pytest.mark.parametrize("module, names", [
    ("app/jobs/runners.py", ["_summary_from_ready_md", "_finish_interrupted_run", "_transcribe_to_files", "_defer_summary"]),
    ("app/jobs/worker.py", ["_take_job", "_run_job", "_on_yt_block", "_finish_job"]),
    ("app/results/render.py", ["_md_paragraphs", "_md_body", "_md_head", "_md_index_rows"]),
    ("app/jobs/store.py", ["_read_saved_state", "_restored_kind", "_requeue_unfinished"]),
])
def test_split_helpers_exist_as_module_functions(module, names):
    tree = ast.parse((REPO / module).read_text(encoding="utf-8"))
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert set(names) <= defined
