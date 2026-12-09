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


# текстовая модель: порт 0 — соединение отказывает сразу (закрытый порт на Windows отказывает за ~2 с);
# llama-server на 8080 не трогаем
os.environ["LLM_URL"] = "http://127.0.0.1:0"

# только после окружения и sys.path: app.config читает настройки при импорте
from app import config  # noqa: E402
from app.jobs import runners


@pytest.fixture(scope="session")
def ws():
    """Модуль whisper_server (импорт поднимает фоновый воркер очереди, модель не загружается)."""
    return importlib.import_module("whisper_server")


def _noop_job(job):
    job.update(status="done", progress=100)


def _no_powershell(path):
    raise RuntimeError("PowerShell в тестах отключён (фоновый выгрузщик вне теста)")


@pytest.fixture(autouse=True)
def clean_jobs(ws, monkeypatch):
    """Каждый тест получает пустой список задач; реальная транскрибация подменена заглушкой.

    Фоновые потоки (выгрузка текстовой модели после остановки и т.п.) создаются с target «run» и
    могут пережить тест: без ожидания они дёргают фейковый llama-server СЛЕДУЮЩЕГО теста (отсюда 503).
    Поэтому в конце теста ждём такие потоки, созданные во время теста."""
    before = set(threading.enumerate())
    monkeypatch.setattr(runners, "run_local_job", _noop_job)
    monkeypatch.setattr(runners, "run_url_job", _noop_job)
    monkeypatch.setattr(importlib.import_module("app.jobs.md_summary"), "run_md_job", _noop_job)
    monkeypatch.setattr(config, "API_KEY", "")
    # llm_mod — модуль, который реально хранит экземпляр llm (в whisper_server его нет); импорт после env выше
    llm_mod = importlib.import_module("app.summary.llm")
    monkeypatch.setattr(llm_mod.llm, "_script", _no_powershell)  # страховка: без своего фейка не запускать ps1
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
    """Ждёт условие (опрос каждые 10 мс), иначе падает по таймауту."""
    def _wait(pred, timeout=5.0, msg="condition"):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return
            time.sleep(0.01)
        raise AssertionError(f"timeout waiting for {msg}")
    return _wait
