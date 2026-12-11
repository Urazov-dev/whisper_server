"""Public cross-feature names (§12.7 step 9, pure rename): the names other app modules use have no underscore any
more, the old underscore names are gone from code and docs, and no app module reaches into a single-underscore name
of ANOTHER app module (dunder names excluded). Offline: reads app sources with ast, imports app modules only to
compare the identity of the renamed functions and to run them on plain data.

The AST check is a pure function (private_uses) so its edge cases (relative import, alias, dotted access, own
module, dunder, names not defined in the target) run on synthetic source text."""
import ast
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.jobs import store
from app.summary import summarize
from app.transcription import audio


REPO = Path(__file__).resolve().parent.parent


APP = REPO / "app"


def is_private(name):
    """Single-underscore name: '_x' yes, '__x__' (dunder) no, 'x' no."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def top_level_names(tree):
    """Names bound at module top level by def, class, assignment or annotated assignment (imports not included)."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def resolve_from(package, node):
    """Dotted module an ImportFrom refers to; relative imports are resolved against the package."""
    if not node.level:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def dotted_name(node):
    """'app.jobs.store' for a Name / Attribute chain, None for anything else (calls, subscripts)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = dotted_name(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


def private_uses(source, module, package, index):
    """Private (single-underscore) names of OTHER modules that source uses: imported with 'from X import _n' or
    reached as 'X._n' through an import alias or a full dotted path. index: dotted module -> its top-level names.
    Returns a list of (line, text)."""
    tree = ast.parse(source)
    aliases = {}  # local name -> dotted module it stands for (app modules and any other import)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]  # 'import app.x.y' binds 'app'
                    aliases[head] = head
        elif isinstance(node, ast.ImportFrom):
            mod = resolve_from(package, node)
            for alias in node.names:
                sub = f"{mod}.{alias.name}"
                if sub in index:  # 'from app.jobs import store' binds a module
                    aliases[alias.asname or alias.name] = sub
                elif mod in index and mod != module and is_private(alias.name) and alias.name in index[mod]:
                    found.append((node.lineno, f"from {mod} import {alias.name}"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or not is_private(node.attr):
            continue
        dotted = dotted_name(node.value)
        if dotted is None:
            continue
        head, _, rest = dotted.partition(".")
        target = aliases.get(head)
        if target is None:
            continue
        full = target + ("." + rest if rest else "")
        if full in index and full != module and node.attr in index[full]:
            found.append((node.lineno, f"{full}.{node.attr}"))
    return found


def module_name(path):
    """'app/jobs/store.py' -> 'app.jobs.store'; 'app/jobs/__init__.py' -> 'app.jobs'."""
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def app_index():
    """dotted app module -> top-level names, for every app/**/*.py (cached by the caller)."""
    index = {}
    for path in APP.rglob("*.py"):
        index[module_name(path)] = top_level_names(ast.parse(path.read_text(encoding="utf-8")))
    return index


def app_violations():
    """(file, line, text) for every private use of another app module found in app/."""
    index = app_index()
    out = []
    for path in sorted(APP.rglob("*.py")):
        name = module_name(path)
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        source = path.read_text(encoding="utf-8")
        for line, text in private_uses(source, name, package, index):
            out.append((path.relative_to(REPO).as_posix(), line, text))
    return out


INDEX = {
    "app.jobs.store": {"JOBS", "_state_lock", "stop_check", "_hidden"},
    "app.sources.link_items": {"safe_name", "_helper"},
    "app.sources.download": {"killable"},
    "app.jobs.url_job": {"run"},
}


def uses(source, module="app.jobs.url_job", package="app.jobs"):
    return private_uses(source, module, package, INDEX)


def test_no_app_module_uses_private_name_of_another_module():
    assert app_violations() == []


def test_from_import_of_private_name_of_other_module_is_flagged():
    assert uses("from app.jobs.store import _hidden\n") == [(1, "from app.jobs.store import _hidden")]


def test_aliased_from_import_of_private_name_is_flagged():
    assert len(uses("from app.jobs.store import _state_lock as lk\n")) == 1


def test_attribute_through_module_alias_is_flagged():
    src = "from app.jobs import store\nx = store._state_lock\n"
    assert uses(src) == [(2, "app.jobs.store._state_lock")]


def test_attribute_through_module_import_alias_is_flagged():
    src = "import app.jobs.store as st\nst._hidden.get()\n"
    assert uses(src) == [(2, "app.jobs.store._hidden")]


def test_full_dotted_access_without_alias_is_flagged():
    src = "import app.sources.link_items\nv = app.sources.link_items._helper('a')\n"
    assert uses(src) == [(2, "app.sources.link_items._helper")]


def test_relative_import_of_private_name_is_flagged():
    # from app/jobs/url_job.py: '..sources.link_items' is app.sources.link_items
    assert len(uses("from ..sources.link_items import _helper\n")) == 1


def test_relative_module_alias_is_flagged():
    # from app/jobs/url_job.py: '..jobs' is app.jobs, so 'store' is app.jobs.store
    assert len(uses("from ..jobs import store\nx = store._hidden\n")) == 1
    # app.sources.download is not in the synthetic index as a module of its own: no alias, no flag
    assert uses("from ..sources import download\nx = download._killable\n") == []


def test_public_names_of_other_modules_are_not_flagged():
    assert uses("from app.jobs.store import JOBS, stop_check\nx = store.stop_check\n") == []


def test_private_name_of_own_module_is_not_flagged():
    src = "from app.jobs import url_job\nx = url_job.run\n"
    assert uses(src, module="app.jobs.url_job") == []
    assert uses("class A:\n    def f(self):\n        return self._hidden\n") == []


def test_private_name_not_defined_in_target_is_not_flagged():
    assert uses("from app.jobs.store import _unknown\nfrom app.jobs import store\nstore._unknown\n") == []


def test_dunder_names_are_not_flagged():
    src = "from app.jobs.store import __name__ as n\nfrom app.jobs import store\nx = store.__dict__\n"
    assert uses(src) == []


def test_non_app_module_attribute_is_not_flagged():
    src = "import os\nfrom pathlib import Path\nos._exit(0)\nPath._flavour\n"
    assert uses(src) == []


def test_attribute_of_call_result_is_not_flagged():
    src = "from app.jobs import store\nstore.get_store()._hidden\n"
    assert uses(src) == []


def test_package_init_relative_import_resolves_inside_the_package():
    # in app/jobs/__init__.py the package itself is app.jobs: '. import store' is app.jobs.store
    assert len(private_uses("from . import store\nstore._hidden\n", "app.jobs", "app.jobs", INDEX)) == 1


def test_top_level_names_covers_def_class_assign_and_annotation():
    tree = ast.parse(
        "import os\n"
        "def f(): pass\n"
        "class C: pass\n"
        "A, _B = 1, 2\n"
        "_c: int = 3\n"
        "def outer():\n"
        "    def nested(): pass\n"
        "    _inner = 1\n"
    )
    assert top_level_names(tree) == {"f", "C", "A", "_B", "_c", "outer"}


def test_is_private_excludes_dunder_and_public():
    assert is_private("_x") and is_private("_")
    assert not is_private("__init__") and not is_private("x") and not is_private("__")


def test_positive_control_synthetic_violation_is_found():
    # the same index code must find a planted violation, otherwise the real-tree check would pass vacuously
    fake = {"app.jobs.store": {"_x"}, "app.jobs.url_job": set()}
    assert private_uses("from app.jobs import store\nstore._x\n", "app.jobs.url_job", "app.jobs", fake) != []


def test_ffmpeg_cmd_without_ffmpeg_raises(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "")
    with pytest.raises(RuntimeError):
        audio.ffmpeg_cmd("https://example.invalid/a.mp3")


def test_ffmpeg_cmd_puts_url_last_before_output_and_adds_headers(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    url = "https://example.invalid/%D0%A2%D0%B5%D1%81%D1%82.mp3?x=1&y=2"
    cmd = audio.ffmpeg_cmd(url, {"Referer": "https://example.invalid/"})
    assert cmd[cmd.index("-i") + 1] == url
    assert cmd[-1] == "-" and "f32le" in cmd
    assert "-headers" in cmd


def test_ffmpeg_cmd_local_path_has_no_reconnect_options(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    cmd = audio.ffmpeg_cmd(r"D:\Storage\Whisper\Дата\file name.wav", {"A": "b"})
    assert "-reconnect" not in cmd and "-headers" not in cmd


def test_pcm_audio_empty_and_short_input_raise():
    with pytest.raises(RuntimeError, match="Нет звука"):
        audio.pcm_audio(b"", "empty")
    with pytest.raises(RuntimeError):
        audio.pcm_audio(np.zeros(1599, dtype=np.float32).tobytes(), "short")


def test_pcm_audio_exact_threshold_returns_writable_float32_copy():
    raw = np.ones(1600, dtype=np.float32).tobytes()
    out = audio.pcm_audio(raw, "ok")
    assert out.dtype == np.float32 and out.size == 1600
    assert out.flags.writeable


def test_remove_job_marks_removed_and_is_safe_to_repeat():
    job_id = "public-names-test-job"
    job = {"status": "queued"}
    with store.JOBS_LOCK:
        store.JOBS[job_id] = job
    with store.JOBS_LOCK:
        store.remove_job(job_id, job)
        store.remove_job(job_id, job)  # second call must not raise
    assert job["status"] == "removed"
    assert job_id not in store.JOBS


@pytest.mark.parametrize("text, expected", [
    ("---\nlanguage: ru\n---\nbody", "ru"),
    ("---\r\nlanguage: en\r\n---\r\n", "en"),
    ("---\nlanguage: he-IL\n---", "he-IL"),
    ("no frontmatter at all", None),
    ("x" * 2500 + "\nlanguage: de\n", None),
    ("", None),
])
def test_md_language_reads_frontmatter(text, expected):
    assert summarize.md_language(text) == expected


@pytest.mark.parametrize("value, expected", [
    ("ru", "ru"),
    ("en", "en"),
    ("he", "en"),
    ("de", "en"),
    (None, "en"),
    ("", "en"),
])
def test_summary_prompt_lang_falls_back_to_english(value, expected):
    assert summarize.summary_prompt_lang(value) == expected
