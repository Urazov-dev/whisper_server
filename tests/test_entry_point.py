"""Entry point whisper_server.py: importing it does nothing; prepare() loads whisper.env and adds the CUDA
DLL folders (environment variables win); main() runs the steps in order and calls uvicorn.run last.

Offline: uvicorn.run, the worker, restore_jobs, clean_cookie_copies and setup_logging are stubs in-process;
the subprocess probes stop at uvicorn.run (os._exit), so no port is bound and no model is loaded.
Subprocess env points INBOX_DIR, LOG_FILE, STATE_FILE, COOKIES_FILE and WHISPER_ENV_FILE at temp paths."""
import ast
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app.startup import cuda_dlls, env_file

REPO = Path(__file__).resolve().parent.parent
ENTRY = REPO / "whisper_server.py"

# keys that the child process must not inherit from the developer's shell
_OWN_KEYS = ("HOST", "PORT", "LOG_FILE", "STATE_FILE", "INBOX_DIR", "COOKIES_FILE", "WHISPER_ENV_FILE",
             "DEVICE", "COMPUTE_TYPE", "API_KEY", "LLM_URL", "IDLE_TIMEOUT", "WHISPER_MODEL")


def _child_env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in _OWN_KEYS and not k.startswith(("LLM_", "SUMMARY_"))}
    env.update(INBOX_DIR=str(tmp_path / "inbox"), LOG_FILE=str(tmp_path / "t.log"),
               STATE_FILE=str(tmp_path / "state.json"), COOKIES_FILE="", DEVICE="cpu", COMPUTE_TYPE="int8",
               API_KEY="", LLM_URL="http://127.0.0.1:0", WHISPER_ENV_FILE=str(tmp_path / "none.env"))
    env.update(extra)
    return env


def _run_probe(code, tmp_path, env):
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], cwd=str(tmp_path), env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, r.stdout[-1000:]
    return json.loads(line[-1][len("RESULT "):])


@pytest.fixture
def clean_env():
    """Restore os.environ after tests that call prepare() (it writes into os.environ directly)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def entry():
    import whisper_server
    return whisper_server


# ---------------------------------------------------------------- import has no side effects (subprocess)

_IMPORT_PROBE = r'''
import json, logging, os, sys, threading
sys.path.insert(0, sys.argv[1])
before_env = dict(os.environ)
import whisper_server
print("RESULT " + json.dumps({
    "app_modules": sorted(m for m in sys.modules if m == "app" or m.startswith("app.")),
    "threads": sorted(t.name for t in threading.enumerate()),
    "env_changed": dict(os.environ) != before_env,
    "root_handlers": len(logging.getLogger().handlers),
    "has_main": callable(getattr(whisper_server, "main", None)),
    "has_prepare": callable(getattr(whisper_server, "prepare", None)),
}))
'''


def test_import_loads_no_app_module_starts_no_thread_and_reads_no_env_file(tmp_path):
    env_file = tmp_path / "w.env"
    env_file.write_text("WS_IMPORT_PROBE_KEY=1\n", encoding="utf-8")
    env = _child_env(tmp_path, WHISPER_ENV_FILE=str(env_file))
    res = _run_probe(_IMPORT_PROBE, tmp_path, env)
    assert res["app_modules"] == []
    assert res["threads"] == ["MainThread"]
    assert res["env_changed"] is False
    assert res["root_handlers"] == 0
    assert res["has_main"] and res["has_prepare"]


def test_import_does_not_read_whisper_env_in_process(tmp_path, monkeypatch, clean_env):
    env_file = tmp_path / "w.env"
    env_file.write_text("WS_IMPORT_INPROC_KEY=1\n", encoding="utf-8")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(env_file))
    monkeypatch.delenv("WS_IMPORT_INPROC_KEY", raising=False)
    import importlib
    monkeypatch.delitem(sys.modules, "whisper_server", raising=False)  # a fresh import, not the cached one
    mod = importlib.import_module("whisper_server")
    assert "WS_IMPORT_INPROC_KEY" not in os.environ
    assert callable(mod.main)


# ---------------------------------------------------------------- static check of the module body (AST)

def _module_tree():
    return ast.parse(ENTRY.read_text(encoding="utf-8"))


def test_no_module_level_app_import():
    for node in _module_tree().body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] != "app", f"module-level import of {name} in whisper_server.py"


def test_module_body_has_only_definitions_constants_and_main_guard():
    body = _module_tree().body
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):  # docstring
            continue
        if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["BASE_DIR"]:
            # the only call allowed at module level: Path(__file__).resolve().parent (no side effects)
            continue
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            assert [ast.unparse(s) for s in node.body] == ["main()"]
            continue
        raise AssertionError(f"unexpected module-level statement at line {node.lineno}: {ast.unparse(node)[:80]}")
    assert any(isinstance(n, ast.If) for n in body), "the __main__ guard is missing"


def test_module_level_calls_are_only_in_the_guard_and_base_dir():
    calls = []
    for node in _module_tree().body:
        if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.If):
            continue
        calls += [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    assert len(calls) == 2  # Path(__file__) and .resolve()


# ---------------------------------------------------------------- prepare(): whisper.env

def _write_env(tmp_path, text, name="w.env", bom=False):
    p = tmp_path / name
    data = text.encode("utf-8")
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    return p


@pytest.fixture
def no_dll(entry, monkeypatch):
    calls = []
    monkeypatch.setattr(cuda_dlls, "add_nvidia_dll_dirs", lambda: calls.append("dll"))
    return calls


def test_prepare_applies_values_from_whisper_env(entry, tmp_path, monkeypatch, clean_env, no_dll):
    f = _write_env(tmp_path, "WS_P_A=alpha\nWS_P_B=beta\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.delenv("WS_P_A", raising=False)
    monkeypatch.delenv("WS_P_B", raising=False)
    entry.prepare()
    assert os.environ["WS_P_A"] == "alpha" and os.environ["WS_P_B"] == "beta"
    assert no_dll == ["dll"]


def test_prepare_environment_variable_wins_over_file(entry, tmp_path, monkeypatch, clean_env, no_dll):
    f = _write_env(tmp_path, "WS_P_WIN=from-file\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.setenv("WS_P_WIN", "from-env")
    entry.prepare()
    assert os.environ["WS_P_WIN"] == "from-env"


def test_prepare_empty_environment_variable_still_wins(entry, tmp_path, monkeypatch, clean_env, no_dll):
    # setdefault: a variable that is set but empty counts as set (characterization of current behaviour)
    f = _write_env(tmp_path, "WS_P_EMPTY=from-file\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.setenv("WS_P_EMPTY", "")
    entry.prepare()
    assert os.environ["WS_P_EMPTY"] == ""


def test_prepare_missing_file_is_ignored(entry, tmp_path, monkeypatch, clean_env, no_dll):
    monkeypatch.setenv("WHISPER_ENV_FILE", str(tmp_path / "does-not-exist.env"))
    entry.prepare()  # must not raise
    assert no_dll == ["dll"]


def test_prepare_directory_instead_of_file_is_ignored(entry, tmp_path, monkeypatch, clean_env, no_dll):
    d = tmp_path / "w.env"
    d.mkdir()
    monkeypatch.setenv("WHISPER_ENV_FILE", str(d))
    entry.prepare()
    assert no_dll == ["dll"]


def test_prepare_handles_bom_comments_blank_and_bad_lines(entry, tmp_path, monkeypatch, clean_env, no_dll):
    text = ("# full-line comment\n"
            "\n"
            "   \n"
            "this line has no equals sign\n"
            "   WS_P_SP   =   spaced value   \n"
            "WS_P_Q=\"quoted\"\n"
            "  # indented comment\n"
            "WS_P_EQ=a=b=c\n"
            "WS_P_LAST=last")
    f = _write_env(tmp_path, text, bom=True)
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    for k in ("WS_P_SP", "WS_P_Q", "WS_P_EQ", "WS_P_LAST", "this line has no equals sign"):
        monkeypatch.delenv(k, raising=False)
    entry.prepare()
    assert os.environ["WS_P_SP"] == "spaced value"      # whitespace around key and value stripped
    assert os.environ["WS_P_Q"] == "quoted"             # double quotes removed
    assert os.environ["WS_P_EQ"] == "a=b=c"             # only the first '=' splits
    assert os.environ["WS_P_LAST"] == "last"            # no trailing newline is fine
    assert "this line has no equals sign" not in os.environ
    assert "# full-line comment" not in os.environ


def test_prepare_crlf_line_endings_leave_no_carriage_return(entry, tmp_path, monkeypatch, clean_env, no_dll):
    f = tmp_path / "crlf.env"
    f.write_bytes(b"WS_P_CR=first\r\nWS_P_CR2=second\r\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.delenv("WS_P_CR", raising=False)
    monkeypatch.delenv("WS_P_CR2", raising=False)
    entry.prepare()
    assert os.environ["WS_P_CR"] == "first"
    assert os.environ["WS_P_CR2"] == "second"


def test_prepare_unicode_value_utf8(entry, tmp_path, monkeypatch, clean_env, no_dll):
    f = _write_env(tmp_path, "WS_P_RU=Привет, мир 🙂\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.delenv("WS_P_RU", raising=False)
    entry.prepare()
    assert os.environ["WS_P_RU"] == "Привет, мир 🙂"


def test_prepare_path_with_spaces_and_cyrillic_folder(entry, tmp_path, monkeypatch, clean_env, no_dll):
    d = tmp_path / "папка с пробелами"
    d.mkdir()
    f = _write_env(d, "WS_P_DIR=ok\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.delenv("WS_P_DIR", raising=False)
    entry.prepare()
    assert os.environ["WS_P_DIR"] == "ok"


def test_prepare_reads_path_at_call_time_not_at_import(entry, tmp_path, monkeypatch, clean_env, no_dll):
    f = _write_env(tmp_path, "WS_P_LATE=late\n")
    monkeypatch.setenv("WHISPER_ENV_FILE", str(f))
    monkeypatch.delenv("WS_P_LATE", raising=False)
    entry.prepare()
    assert os.environ["WS_P_LATE"] == "late"


def test_prepare_calls_env_load_before_dll_dirs(entry, tmp_path, monkeypatch, clean_env):
    order = []
    monkeypatch.setattr(env_file, "load_env_file", lambda p: order.append(("env", Path(p))))
    monkeypatch.setattr(cuda_dlls, "add_nvidia_dll_dirs", lambda: order.append(("dll",)))
    monkeypatch.setenv("WHISPER_ENV_FILE", str(tmp_path / "x.env"))
    entry.prepare()
    assert order == [("env", tmp_path / "x.env"), ("dll",)]


@pytest.mark.skipif(os.name != "nt", reason="CUDA DLL folders are Windows only")
def test_add_nvidia_dll_dirs_registers_bin_folders(entry, tmp_path, monkeypatch, clean_env):
    import site
    sp = tmp_path / "site"
    (sp / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    (sp / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
    (sp / "nvidia" / "empty").mkdir(parents=True)  # no bin: ignored
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(sp)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path / "no-user-site"))
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p), raising=False)
    monkeypatch.setenv("PATH", "C:\\Windows")
    cuda_dlls.add_nvidia_dll_dirs()
    assert sorted(Path(p).parent.name for p in added) == ["cublas", "cudnn"]
    assert os.environ["PATH"].split(os.pathsep)[-1] == "C:\\Windows"
    assert len(os.environ["PATH"].split(os.pathsep)) == 3


# ---------------------------------------------------------------- main(): order and arguments (in-process)

@pytest.fixture
def main_calls(entry, monkeypatch):
    import uvicorn
    from app import config
    from app.api import app as fastapi_app
    from app.jobs import store, worker
    from app.sources import youtube

    events = []
    monkeypatch.setattr(entry, "prepare", lambda: events.append("prepare"))
    monkeypatch.setattr(config, "setup_logging", lambda: events.append("setup_logging"))
    monkeypatch.setattr(worker, "start", lambda: events.append("worker.start"))
    monkeypatch.setattr(youtube, "clean_cookie_copies", lambda: events.append("clean_cookie_copies"))
    monkeypatch.setattr(store, "restore_jobs", lambda: events.append("restore_jobs"))
    monkeypatch.setattr(uvicorn, "run", lambda a, **kw: events.append(("uvicorn.run", a, kw)))
    return events, fastapi_app


def test_main_runs_steps_in_order_and_uvicorn_last(entry, main_calls):
    events, fastapi_app = main_calls
    entry.main()
    assert [e if isinstance(e, str) else e[0] for e in events] == [
        "prepare", "setup_logging", "worker.start", "clean_cookie_copies", "restore_jobs", "uvicorn.run"]


def test_main_passes_app_host_port_and_disables_uvicorn_logging(entry, main_calls):
    from app import config
    events, fastapi_app = main_calls
    entry.main()
    _, a, kw = events[-1]
    assert a is fastapi_app
    assert kw == {"host": config.HOST, "port": config.PORT, "log_config": None}


def test_main_restore_failure_stops_before_uvicorn(entry, monkeypatch, main_calls):
    import uvicorn
    from app.jobs import store
    events, _ = main_calls

    def boom():
        raise RuntimeError("state file is broken")
    monkeypatch.setattr(store, "restore_jobs", boom)
    with pytest.raises(RuntimeError):
        entry.main()
    assert "worker.start" in events          # the worker already started (before the failure)
    assert not any(isinstance(e, tuple) for e in events)  # uvicorn.run was not called


def test_main_prepare_failure_starts_nothing(entry, monkeypatch, main_calls):
    events, _ = main_calls

    def boom():
        raise OSError("cannot read whisper.env")
    monkeypatch.setattr(entry, "prepare", boom)
    with pytest.raises(OSError):
        entry.main()
    assert events == []


# ---------------------------------------------------------------- main(): real chain in a subprocess

_MAIN_PROBE = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import whisper_server as ws
import uvicorn
seen = {}
real_prepare = ws.prepare
def traced_prepare():
    seen["app_loaded_before_prepare"] = any(m == "app" or m.startswith("app.") for m in sys.modules)
    real_prepare()
ws.prepare = traced_prepare
def fake_run(app, **kw):
    from app import config
    seen["kwargs"] = kw
    seen["port_in_config"] = config.PORT
    seen["host_in_config"] = config.HOST
    seen["app_type"] = type(app).__name__
    seen["app_loaded_at_run"] = "app.config" in sys.modules
    sys.stdout.write("RESULT " + json.dumps(seen) + "\n")
    sys.stdout.flush()
    os._exit(0)
uvicorn.run = fake_run
ws.main()
'''


def test_main_real_chain_applies_whisper_env_with_env_priority(tmp_path):
    env_file = _write_env(tmp_path, "HOST=127.0.0.1\nPORT=18123\n")
    env = _child_env(tmp_path, WHISPER_ENV_FILE=str(env_file), PORT="18124")  # env var beats the file
    res = _run_probe(_MAIN_PROBE, tmp_path, env)
    assert res["app_loaded_before_prepare"] is False
    assert res["app_loaded_at_run"] is True
    assert res["app_type"] == "FastAPI"
    assert res["kwargs"] == {"host": "127.0.0.1", "port": 18124, "log_config": None}
    assert res["port_in_config"] == 18124 and res["host_in_config"] == "127.0.0.1"
    assert (tmp_path / "t.log").exists()  # setup_logging wrote the file in the temp folder
