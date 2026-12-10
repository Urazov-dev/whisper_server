"""The app package (summary moved out of whisper_server.py): import order, a single JobStopped, the logger, no cycles.

Main: LLM_* and SUMMARY_* settings from whisper.env must apply (app is imported after
whisper.env is loaded), and app must not import whisper_server."""
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import app.errors.job_errors
import app.summary.llm as llm_mod
import app.summary.summarize as summ

REPO = Path(__file__).resolve().parent.parent

_PROBE = (
    "import sys; sys.path.insert(0, sys.argv[1])\n"
    "import whisper_server; whisper_server.prepare()\n"
    "import app.summary.llm as l, app.summary.summarize as s\n"
    "print(l.LLM_MAX_TOKENS, s.SUMMARY_CHUNK_CHARS, l.LLM_MODEL)\n"
)


def test_whisper_env_settings_reach_app_modules(tmp_path):
    env_file = tmp_path / "w.env"
    env_file.write_text("LLM_MAX_TOKENS=1234\nSUMMARY_CHUNK_CHARS=4321\nLLM_MODEL=from-env-file\n",
                        encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "SUMMARY_"))}
    env.update(WHISPER_ENV_FILE=str(env_file), INBOX_DIR=str(tmp_path / "inbox"),
               LOG_FILE=str(tmp_path / "t.log"), STATE_FILE=str(tmp_path / "s.json"),
               DEVICE="cpu", COMPUTE_TYPE="int8", API_KEY="")
    r = subprocess.run([sys.executable, "-c", _PROBE, str(REPO)], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["1234", "4321", "from-env-file"]


def test_job_stopped_is_one_class(ws):
    assert ws.JobStopped is app.errors.job_errors.JobStopped
    assert llm_mod.JobStopped is app.errors.job_errors.JobStopped
    assert ws.LLMTruncated is llm_mod.LLMTruncated


def test_app_does_not_import_whisper_server():
    for p in (REPO / "app").rglob("*.py"):
        assert not re.search(r"(?m)^\s*(import|from)\s+whisper_server\b", p.read_text(encoding="utf-8")), p


def test_moved_code_logs_through_whispers_logger(ws):
    assert llm_mod.log is ws.log is summ.log
    assert llm_mod.log.name == "whisper" and logging.getLogger("whisper") is ws.log
