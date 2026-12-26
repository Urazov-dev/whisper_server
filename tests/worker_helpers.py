"""Shared by the test_worker*.py modules: jobs in the store, a gated engine, waiting for the worker. Test code only."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import config
from app.jobs import store, worker
from app.jobs.store import JOB_EVENTS, JOBS, JOBS_LOCK
from app.transcription import models as models_mod
from helpers import MgrFake


def _hammer(n, fn):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return [f.result() for f in [ex.submit(fn) for _ in range(n)]]


class CountMgr(MgrFake):
    """MgrFake that counts loads (acquire) and unload calls; unload returns the list of unloaded models."""

    def __init__(self, model=None, unload_result=("large-v3",)):
        super().__init__(model)
        self.acquired = []
        self._unload_result = list(unload_result)

    def acquire(self, name):
        self.acquired.append(name)
        return super().acquire(name)

    def unload(self, *a, **kw):
        self.unloads += 1
        return list(self._unload_result)


def _use_mgr(monkeypatch, ws, model=None, unload_result=("large-v3",)):
    m = CountMgr(model, unload_result)
    monkeypatch.setattr(models_mod, "manager", m)
    return m


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Private queue and state file; unload calls are recorded instead of run; drop_replaced is recorded."""
    calls = {"model_unload": 0, "llm_unload": 0, "drop": [], "deleted": []}
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(
        worker.models.manager, "unload", lambda *a, **k: calls.__setitem__("model_unload", calls["model_unload"] + 1)
    )
    monkeypatch.setattr(worker, "unload_llm_async", lambda: calls.__setitem__("llm_unload", calls["llm_unload"] + 1))
    monkeypatch.setattr(store, "delete_job_files", lambda j: calls["deleted"].append(j["id"]))
    monkeypatch.setattr(worker, "drop_replaced", lambda j: calls["drop"].append(j["id"]))
    with JOBS_LOCK:
        JOBS.clear()
    yield calls
    with JOBS_LOCK:
        JOBS.clear()


def job(jid="w1", status="running", **kw):
    base = {"id": jid, "status": status, "kind": "local", "path": f"C:\\media\\{jid}.mp3", "progress": 0}
    base.update(kw)
    return base


def put_live(j):
    with JOBS_LOCK:
        JOBS[j["id"]] = j
        JOB_EVENTS[j["id"]] = threading.Event()
    return JOB_EVENTS[j["id"]]
