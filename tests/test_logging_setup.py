"""Logging is configured by an explicit call, not at import: app.config adds no handler and opens no LOG_FILE
on import; setup_logging() adds console + rotating file (or console only when LOG_FILE is empty), INFO level,
and the _QuietPolling filter on uvicorn.access exactly once.

The handler checks run in a fresh subprocess: pytest keeps its own handlers on the root logger, so
basicConfig in-process would be a no-op and prove nothing. The filter checks are in-process (pure function)."""
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

_OWN_KEYS = ("HOST", "PORT", "LOG_FILE", "STATE_FILE", "INBOX_DIR", "COOKIES_FILE", "WHISPER_ENV_FILE",
             "DEVICE", "COMPUTE_TYPE", "API_KEY", "LLM_URL")


def _child_env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in _OWN_KEYS and not k.startswith(("LLM_", "SUMMARY_"))}
    env.update(INBOX_DIR=str(tmp_path / "inbox"), STATE_FILE=str(tmp_path / "state.json"), COOKIES_FILE="",
               DEVICE="cpu", COMPUTE_TYPE="int8", API_KEY="", LLM_URL="http://127.0.0.1:0",
               WHISPER_ENV_FILE=str(tmp_path / "none.env"))
    env.update(extra)
    return env


def _run(code, cwd, env):
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], cwd=str(cwd), env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, r.stdout[-1000:]
    return json.loads(line[-1][len("RESULT "):])


# ---------------------------------------------------------------- import of app.config: no logging side effects

_IMPORT_PROBE = r'''
import json, logging, sys
sys.path.insert(0, sys.argv[1])
from app import config
access = logging.getLogger("uvicorn.access")
print("RESULT " + json.dumps({
    "root_handlers": [type(h).__name__ for h in logging.getLogger().handlers],
    "access_filters": [type(f).__name__ for f in access.filters],
    "log_file": config.LOG_FILE,
}))
'''


def test_importing_app_config_adds_no_root_handler_and_no_access_filter(tmp_path):
    log_file = tmp_path / "never.log"
    res = _run(_IMPORT_PROBE, tmp_path, _child_env(tmp_path, LOG_FILE=str(log_file)))
    assert res["root_handlers"] == []
    assert res["access_filters"] == []
    assert res["log_file"] == str(log_file)
    assert not log_file.exists(), "LOG_FILE must not be opened at import"


def test_default_log_file_is_next_to_the_code_and_not_created_by_import(tmp_path):
    env = _child_env(tmp_path)  # LOG_FILE is not in env: the default applies (the probe never calls setup_logging)
    res = _run(_IMPORT_PROBE, tmp_path, env)
    assert res["log_file"] == str(REPO / "whisper.log")
    assert res["root_handlers"] == []


# ---------------------------------------------------------------- setup_logging() in a fresh process

_SETUP_PROBE = r'''
import json, logging, sys
sys.path.insert(0, sys.argv[1])
from app import config
config.setup_logging()
config.setup_logging()  # second call must not add handlers or filters again
logging.getLogger("whisper").info("строка INFO")
logging.getLogger("whisper").debug("hidden debug line")
root = logging.getLogger()
access = logging.getLogger("uvicorn.access")
print("RESULT " + json.dumps({
    "root_handlers": [type(h).__name__ for h in root.handlers],
    "root_level": root.level,
    "polling_filters": sum(1 for f in access.filters if isinstance(f, config._QuietPolling)),
}))
'''


def test_setup_logging_creates_file_writes_info_and_is_idempotent(tmp_path):
    log_file = tmp_path / "лог файл.log"  # Cyrillic name with a space
    res = _run(_SETUP_PROBE, tmp_path, _child_env(tmp_path, LOG_FILE=str(log_file)))
    assert res["root_handlers"] == ["StreamHandler", "RotatingFileHandler"]
    assert res["root_level"] == logging.INFO
    assert res["polling_filters"] == 1
    assert log_file.exists()
    text = log_file.read_text(encoding="utf-8")
    assert "строка INFO" in text
    assert " INFO " in text
    assert "hidden debug line" not in text


def test_setup_logging_with_empty_log_file_is_console_only(tmp_path):
    res = _run(_SETUP_PROBE, tmp_path, _child_env(tmp_path, LOG_FILE=""))
    assert res["root_handlers"] == ["StreamHandler"]
    assert res["polling_filters"] == 1
    assert not any(p.suffix == ".log" for p in tmp_path.iterdir())  # no file log anywhere in the temp folder


def test_setup_logging_log_file_in_missing_folder_fails_loudly(tmp_path):
    # RotatingFileHandler does not create parent folders: a bad LOG_FILE is a startup error, not silence
    bad = tmp_path / "no" / "such" / "dir" / "x.log"
    r = subprocess.run([sys.executable, "-c", _SETUP_PROBE, str(REPO)], cwd=str(tmp_path),
                       env=_child_env(tmp_path, LOG_FILE=str(bad)), capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode != 0
    assert "FileNotFoundError" in r.stderr or "No such file" in r.stderr


# ---------------------------------------------------------------- _QuietPolling filter (pure, in-process)

def _record(msg, args=None):
    return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, msg, args, None)


@pytest.fixture
def quiet_filter():
    from app import config
    return config._QuietPolling()


def test_quiet_polling_drops_job_list_and_health_polls(quiet_filter):
    assert quiet_filter.filter(_record('127.0.0.1:5000 - "GET /v1/jobs HTTP/1.1" 200')) is False
    assert quiet_filter.filter(_record('127.0.0.1:5000 - "GET /v1/jobs/abc12345 HTTP/1.1" 200')) is False
    assert quiet_filter.filter(_record('127.0.0.1:5000 - "GET /health HTTP/1.1" 200')) is False


def test_quiet_polling_filters_the_formatted_message(quiet_filter):
    # uvicorn logs a template plus args: the filter must look at the formatted text
    rec = _record('%s - "%s %s HTTP/%s" %d', ("10.0.0.2:1", "GET", "/v1/jobs/x", "1.1", 200))
    assert quiet_filter.filter(rec) is False


def test_quiet_polling_keeps_other_requests_and_unquoted_text(quiet_filter):
    assert quiet_filter.filter(_record('127.0.0.1 - "POST /v1/local/transcribe HTTP/1.1" 200')) is True
    assert quiet_filter.filter(_record('127.0.0.1 - "GET /docs HTTP/1.1" 200')) is True
    assert quiet_filter.filter(_record("GET /v1/jobs without quotes")) is True  # quotes are part of the pattern
    assert quiet_filter.filter(_record("Пришёл запрос \"GET /health\" от клиента")) is False
