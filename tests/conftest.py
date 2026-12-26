"""Shared test settings. Nothing listens on ports and the Whisper model is never loaded.

Environment variables are set BEFORE the app package (and tests/server_facade.py) is imported: storage and log go to a temp folder,
whisper.env is not read, API_KEY is empty (authentication off by default)."""

import importlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_TMP = Path(tempfile.mkdtemp(prefix="whisper-tests-"))
os.environ["INBOX_DIR"] = str(_TMP / "inbox")
os.environ["LOG_FILE"] = str(_TMP / "test.log")
os.environ["WHISPER_ENV_FILE"] = str(_TMP / "no-such.env")
os.environ["API_KEY"] = ""
os.environ["DEVICE"] = "cpu"
os.environ["COMPUTE_TYPE"] = "int8"
os.environ["STATE_FILE"] = str(_TMP / "jobs_state.json")  # never touch the real jobs_state.json
os.environ["URL_RETRY_DELAY"] = "0"


# text model: port 0 — the connection is refused at once (a closed port on Windows takes ~2 s to refuse);
# llama-server on 8080 is left alone
os.environ["LLM_URL"] = "http://127.0.0.1:0"

# only after the environment and sys.path: app.config reads settings at import
from app import config  # noqa: E402
from app.jobs import runners, url_job  # noqa: E402


@pytest.fixture(scope="session")
def ws():
    """The test facade tests/server_facade.py (importing it configures logging and starts the background
    queue worker, as importing whisper_server did before; the model is not loaded)."""
    return importlib.import_module("server_facade")


def _noop_job(job):
    job.update(status="done", progress=100)


def _no_powershell(path):
    raise RuntimeError("PowerShell в тестах отключён (фоновый выгрузщик вне теста)")


@pytest.fixture(autouse=True)
def clean_jobs(ws, monkeypatch):
    """Every test gets an empty job list; real transcription is replaced with a stub.

    Background threads (text model unload after a stop etc.) are created with target "run" and
    may outlive the test: without waiting they hit the fake llama-server of the NEXT test (hence 503).
    So at the end of a test we wait for such threads created during it."""
    before = set(threading.enumerate())
    monkeypatch.setattr(runners, "run_local_job", _noop_job)
    monkeypatch.setattr(url_job, "run_url_job", _noop_job)
    monkeypatch.setattr(importlib.import_module("app.jobs.md_summary"), "run_md_job", _noop_job)
    monkeypatch.setattr(config, "API_KEY", "")
    # a test that is about something else counts only the unloads it causes itself
    monkeypatch.setattr(config, "UNLOAD_AFTER_QUEUE", False)
    # llm_mod — the module that really holds the llm instance (the facade does not have it); imported after the env above
    llm_mod = importlib.import_module("app.summary.llm")
    monkeypatch.setattr(llm_mod.llm, "_script", _no_powershell)  # safety net: never run ps1 without a fake
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()
    yield
    for t in set(threading.enumerate()) - before:
        if t.is_alive() and t.name.endswith("(run)"):
            t.join(timeout=10)
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()


@pytest.fixture
def wait_for():
    """Waits for a condition (polling every 10 ms), otherwise fails on timeout."""

    def _wait(pred, timeout=5.0, msg="condition"):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return
            time.sleep(0.01)
        raise AssertionError(f"timeout waiting for {msg}")

    return _wait
