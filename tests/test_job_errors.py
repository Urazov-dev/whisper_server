"""app/errors/job_errors.py: one JobStopped class for every module, err_text."""

import importlib.util

import pytest

from app.errors import job_errors
from helpers import _isolate, _ws_module

JOBSTOPPED_HOLDERS = (
    "app.summary.llm",
    "app.transcription.transcribe",
    "app.jobs.worker",
    "app.jobs.url_job",
    "app.jobs.transitions",
    "app.jobs.retries",
    "app.jobs.summary_step",
    "app.sources.download",
    "app.sources.cloud",
    "app.sources.youtube",
)


# ---------------------------------------------------------------- one JobStopped class


@pytest.mark.parametrize("module_name", JOBSTOPPED_HOLDERS)
def test_jobstopped_is_the_one_class_in_every_module(ws, module_name):
    module = importlib.import_module(module_name)
    assert module.JobStopped is job_errors.JobStopped


def test_stop_raised_in_llm_is_caught_by_worker_except_clause(ws):
    # worker.py catches JobStopped by name: a stop raised as llm's name must match it
    llm_mod = importlib.import_module("app.summary.llm")
    worker_mod = importlib.import_module("app.jobs.worker")
    caught = None
    try:
        raise llm_mod.JobStopped()
    except worker_mod.JobStopped as e:
        caught = e
    assert isinstance(caught, job_errors.JobStopped)


def test_jobstopped_and_ytblocked_are_unrelated_classes():
    assert not issubclass(job_errors.JobStopped, job_errors.YtBlocked)
    assert not issubclass(job_errors.YtBlocked, job_errors.JobStopped)
    assert issubclass(job_errors.YtBlocked, RuntimeError)
    assert not issubclass(job_errors.JobStopped, RuntimeError)


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue


@pytest.mark.usefixtures("_isolate")
def test_err_text_strips_all_color_codes(ws):
    raw = "\x1b[0;31mERROR\x1b[0m: \x1b[1;33mвидео\x1b[0m недоступно"
    assert ws.err_text(RuntimeError(raw)) == "ERROR: видео недоступно"


@pytest.mark.usefixtures("_isolate")
def test_err_text_keeps_plain_and_empty_text(ws):
    assert ws.err_text(RuntimeError("")) == ""
    long = "я" * 5000
    assert ws.err_text(RuntimeError(long)) == long
