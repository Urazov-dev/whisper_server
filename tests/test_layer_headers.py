"""Layer headers: every code module names its layer in the header (module docstring for .py), PowerShell files
stay ASCII with CRLF (PowerShell 5.1), and web/app.js keeps its /* */ header. Offline: reads source files only.

The checks are plain functions so the edge cases (empty __init__.py, a new module without a Layer line,
a Layer line outside the docstring, an unknown layer word) run on temp files."""

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


LAYERS = ("entry point", "config", "transport", "service", "shared state", "adapter", "mixed")


LAYER_LINE = re.compile(r"^Layer: (" + "|".join(LAYERS) + r")\b", re.MULTILINE)


def python_modules(root=REPO):
    """Non-empty .py modules that need a header: app/**/*.py without package __init__ files, and whisper_server.py."""
    mods = [p for p in (root / "app").rglob("*.py") if p.name != "__init__.py"]
    mods.append(root / "whisper_server.py")
    return [p for p in mods if p.read_bytes().strip()]


def layer_problem(path):
    """None when the module docstring has a 'Layer: <known layer>' line, otherwise the reason it fails."""
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    if not doc:
        return "no module docstring"
    if not LAYER_LINE.search(doc):
        return "no 'Layer: <known layer>' line inside the module docstring"
    return None


def powershell_problems(path):
    data = path.read_bytes()
    problems = []
    if any(b > 127 for b in data):
        problems.append("non-ASCII byte")
    if not data or data.count(b"\n") != data.count(b"\r\n"):
        problems.append("not CRLF on every line")
    return problems


OTHER_LAYERS = LAYERS + ("client", "operations script")


OTHER_LAYER_LINE = re.compile(r"^(?:#|//| \*) Layer: (" + "|".join(OTHER_LAYERS) + r")\b", re.MULTILINE)


def test_every_python_module_has_layer_header():
    mods = python_modules()
    assert len(mods) >= 20  # the real tree, not an empty glob
    failed = {str(p.relative_to(REPO)): layer_problem(p) for p in mods}
    assert {k: v for k, v in failed.items() if v} == {}


@pytest.mark.parametrize("name", sorted(p.name for p in REPO.glob("*.ps1")))
def test_powershell_file_is_ascii_crlf(name):
    assert powershell_problems(REPO / name) == []


def test_web_app_js_has_layer_block_header():
    head, end, _ = (REPO / "web" / "app.js").read_text(encoding="utf-8").partition("*/")
    assert end and head.startswith("/*") and OTHER_LAYER_LINE.search(head)


@pytest.mark.parametrize("rel", sorted([p.name for p in REPO.glob("*.ps1")] + ["chrome-extension/background.js"]))
def test_script_header_has_layer_line(rel):
    head = "\n".join((REPO / rel).read_text(encoding="utf-8").splitlines()[:15])
    assert OTHER_LAYER_LINE.search(head), rel


def test_new_module_without_layer_line_fails(tmp_path):
    mod = tmp_path / "new_module.py"
    mod.write_text('"""Does things, but names no layer."""\nX = 1\n', encoding="utf-8")
    assert layer_problem(mod) == "no 'Layer: <known layer>' line inside the module docstring"


def test_module_without_docstring_fails(tmp_path):
    mod = tmp_path / "bare.py"
    mod.write_text("X = 1\n", encoding="utf-8")
    assert layer_problem(mod) == "no module docstring"


@pytest.mark.parametrize(
    "body",
    [
        '"""Doc.\n\n# Layer: service\n"""\n',  # comment, not docstring text: docstring has no Layer line
        '"""Doc."""\n# Layer: service\n',  # Layer line only in a comment after the docstring
        '"""Layer: controller (not a known layer)."""\n',  # unknown layer word
        '"""Layer: servicer (prefix of a known word)."""\n',  # word boundary: "service" must not match "servicer"
        '"""Layer:service"""\n',  # no space after the colon
    ],
)
def test_bad_layer_line_fails(tmp_path, body):
    mod = tmp_path / "bad.py"
    mod.write_text(body, encoding="utf-8")
    assert layer_problem(mod) is not None


@pytest.mark.parametrize("line", ["Layer: entry point (loads settings)", "Layer: shared state", "Layer: mixed"])
def test_known_layer_with_suffix_passes(tmp_path, line):
    mod = tmp_path / "ok.py"
    mod.write_text(f'"""Header.\n{line}\n"""\nX = 1\n', encoding="utf-8")
    assert layer_problem(mod) is None


def test_crlf_module_header_is_detected(tmp_path):
    mod = tmp_path / "crlf.py"
    mod.write_bytes(b'"""Header.\r\nLayer: adapter (wraps ffmpeg).\r\n"""\r\nX = 1\r\n')
    assert layer_problem(mod) is None


def test_empty_and_whitespace_modules_are_exempt(tmp_path):
    (tmp_path / "app" / "sub").mkdir(parents=True)
    (tmp_path / "app" / "__init__.py").write_bytes(b"")
    (tmp_path / "app" / "sub" / "__init__.py").write_bytes(b"# package marker, no layer\n")
    (tmp_path / "app" / "blank.py").write_bytes(b"  \n\r\n")
    (tmp_path / "app" / "real.py").write_text('"""Layer: service."""\n', encoding="utf-8")
    (tmp_path / "whisper_server.py").write_text('"""Layer: entry point."""\n', encoding="utf-8")
    names = sorted(p.relative_to(tmp_path).as_posix() for p in python_modules(tmp_path))
    assert names == ["app/real.py", "whisper_server.py"]


def test_new_module_in_app_tree_is_picked_up_and_fails(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "whisper_server.py").write_text('"""Layer: entry point."""\n', encoding="utf-8")
    (tmp_path / "app" / "fresh.py").write_text("X = 1\n", encoding="utf-8")
    failing = [p.name for p in python_modules(tmp_path) if layer_problem(p)]
    assert failing == ["fresh.py"]


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"# caf\xc3\xa9\r\n", ["non-ASCII byte"]),
        (b"# plain\n", ["not CRLF on every line"]),
        (b"# mixed\r\nline\n", ["not CRLF on every line"]),
        (b"", ["not CRLF on every line"]),
        (b"# ok\r\n", []),
    ],
)
def test_powershell_rules_edge_cases(tmp_path, data, expected):
    ps1 = tmp_path / "x.ps1"
    ps1.write_bytes(data)
    assert powershell_problems(ps1) == expected
