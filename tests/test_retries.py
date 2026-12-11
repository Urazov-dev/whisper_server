"""app/jobs/retries.py: network error detection, with_retries and retry_pause with stop."""
import pytest

from app import config
from app.errors.job_errors import JobStopped
from app.jobs import retries, url_job
from helpers import Crash, TimeStub, WS, _real_runners, _ws_module, dl_job, isolated


# ---------------------------------------------------------------- batched mode and resume after a restart

def test_with_retries_does_not_retry_base_exceptions(_ws_module, monkeypatch):
    calls = []

    def fn():
        calls.append(1)
        raise Crash("stop")

    with pytest.raises(Crash):
        _ws_module.with_retries(fn, {"id": "x"}, "тест")
    assert calls == [1]


def test_with_retries_gives_up_after_limit(_ws_module, monkeypatch):
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 0.0)
    calls = []

    def fn():
        calls.append(1)
        raise ConnectionError("нет связи")

    with pytest.raises(ConnectionError):
        _ws_module.with_retries(fn, {"id": "x"}, "тест")
    assert len(calls) == config.URL_RETRIES + 1


# ---------------------------------------------------------------- with_retries and retry_pause

def test_with_retries_pauses_through_retries_retry_pause(monkeypatch):
    pauses = []
    monkeypatch.setattr(retries, "retry_pause", lambda job, delay: pauses.append(delay))
    monkeypatch.setattr(config, "URL_RETRIES", 2)
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30)
    job = {"id": "r1", "stage": ""}
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= 2:
            raise ConnectionError("connection reset")
        return "ok"

    assert url_job.with_retries(fn, job, "file") == "ok"
    assert pauses == [30, 60]                       # growing pause, 1x then 2x the delay
    assert "повтор 2/2" in job["stage"]


def test_with_retries_zero_retries_raises_without_pause(monkeypatch):
    monkeypatch.setattr(retries, "retry_pause", lambda *a: (_ for _ in ()).throw(AssertionError("pause")))
    monkeypatch.setattr(config, "URL_RETRIES", 0)
    calls = []

    def fn():
        calls.append(1)
        raise ConnectionError("timeout")

    with pytest.raises(ConnectionError):
        url_job.with_retries(fn, {"id": "r2", "stage": ""}, "file")
    assert len(calls) == 1


@pytest.mark.parametrize("exc, expected", [
    (ConnectionError("x"), True),
    (TimeoutError(), True),
    (Exception(), False),                           # empty message is not a network error
    (RuntimeError("Video unavailable"), False),     # permanent error: no retry
    (RuntimeError("HTTP Error 503: Service Unavailable"), True),
    (RuntimeError("ssl: EOF occurred in violation of protocol"), True),
    (RuntimeError("[WinError 10054] connection aborted"), True),
    (RuntimeError("Unsupported URL: http://x"), False),
    (RuntimeError("ffmpeg: Connection timed out"), True),
    (RuntimeError("[WinError 10054] удалённый хост принудительно разорвал соединение"), True),
    (RuntimeError("По ссылке не найдено аудио или видео"), False),
    (RuntimeError("Нет звука: x"), False),
    (RuntimeError("Для ссылок нужен ffmpeg (FFMPEG_PATH или PATH)"), False),
    (ValueError("bad"), False),
])
def test_is_network_error_edges(exc, expected):
    assert retries.is_network_error(exc) is expected


# ---------------------------------------------------------------- stop while a link downloads

@pytest.mark.usefixtures("isolated")
def test_with_retries_never_retries_JobStopped(monkeypatch):
    job = dl_job()
    calls = []

    def fn():
        calls.append(1)
        raise JobStopped()
    monkeypatch.setattr(retries, "retry_pause", lambda *a: (_ for _ in ()).throw(AssertionError("pause")))
    with pytest.raises(JobStopped):
        WS.with_retries(fn, job, "x")
    assert len(calls) == 1


# ---------------------------------------------------------------- stop and run again

@pytest.mark.usefixtures("_real_runners")
def test_retry_pause_steps_and_total(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    retries.retry_pause({"id": "p"}, 2.5)
    assert t.sleeps == [1.0, 1.0, 0.5]


@pytest.mark.usefixtures("_real_runners")
def test_retry_pause_zero_delay_does_not_sleep(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    retries.retry_pause({"id": "p"}, 0)
    assert t.sleeps == []


@pytest.mark.usefixtures("_real_runners")
def test_retry_pause_with_stop_already_set_raises_without_sleep(_ws_module, monkeypatch):
    ws = _ws_module
    t = TimeStub()
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause({"id": "p", "stop_requested": True}, 30)
    assert t.sleeps == []


@pytest.mark.usefixtures("_real_runners")
def test_retry_pause_stop_during_wait_ends_within_one_step(_ws_module, monkeypatch):
    ws = _ws_module
    job = {"id": "p2", "stop_requested": False}

    def on_sleep(n):
        if n == 2:
            job["stop_requested"] = True

    t = TimeStub(on_sleep)
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause(job, 30)
    assert t.sleeps == [1.0, 1.0]  # not 30 s


@pytest.mark.usefixtures("_real_runners")
def test_retry_pause_stop_on_last_step_still_raises(_ws_module, monkeypatch):
    ws = _ws_module
    job = {"id": "p3", "stop_requested": False}
    t = TimeStub(lambda n: job.__setitem__("stop_requested", True))
    monkeypatch.setattr(retries, "time", t)
    with pytest.raises(ws.JobStopped):
        retries.retry_pause(job, 1.0)
