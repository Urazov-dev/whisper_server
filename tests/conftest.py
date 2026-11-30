"""Общие настройки тестов. Ничего не запускает на портах и не грузит модель Whisper.

Переменные окружения выставляются ДО импорта whisper_server: хранилище и лог — во временной папке,
whisper.env не читается, API_KEY пуст (аутентификация выключена по умолчанию)."""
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
os.environ["STATE_FILE"] = str(_TMP / "jobs_state.json")  # не трогать боевой jobs_state.json
os.environ["URL_RETRY_DELAY"] = "0"


@pytest.fixture(scope="session")
def ws():
    """Модуль whisper_server (импорт поднимает фоновый воркер очереди, модель не загружается)."""
    return importlib.import_module("whisper_server")


def _noop_job(job):
    job.update(status="done", progress=100)


@pytest.fixture(autouse=True)
def clean_jobs(ws, monkeypatch):
    """Каждый тест получает пустой список задач; реальная транскрибация подменена заглушкой."""
    monkeypatch.setattr(ws, "run_local_job", _noop_job)
    monkeypatch.setattr(ws, "run_url_job", _noop_job)
    monkeypatch.setattr(ws, "API_KEY", "")
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()
    yield
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()


@pytest.fixture
def wait_for():
    """Ждёт условие (опрос каждые 10 мс), иначе падает по таймауту."""
    def _wait(pred, timeout=5.0, msg="condition"):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return
            time.sleep(0.01)
        raise AssertionError(f"timeout waiting for {msg}")
    return _wait
