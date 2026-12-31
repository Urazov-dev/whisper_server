"""app/summary/llm.py: the llama-server client — ensure, chat stream, unload, VRAM hand-over (server faked)."""

import importlib
import io
import itertools
import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
from app.errors.job_errors import JobStopped
from app.jobs import runners, summary_step, worker as worker_mod
from helpers import META, _segs, fine_progress, llm_srv, make_job_summary, settle_llm

MODULE = "app.summary.llm"


ENV_NAMES = ("LLAMA_HOME", "LLM_START_SCRIPT", "LLM_STOP_SCRIPT")


START_NAME = "start-text-qwen4.ps1"


STOP_NAME = "stop-llama.ps1"


DEFAULT_HOME = r"C:\Projects\llama"


@pytest.fixture
def reload_llm(monkeypatch):
    """Return a function: reload_llm(**env) reloads the module with only the given env values set."""
    mod = importlib.import_module(MODULE)
    snapshot = dict(vars(mod))

    def _reload(**env):
        for name in ENV_NAMES:
            monkeypatch.delenv(name, raising=False)  # the machine may already have these set
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(mod)

    yield _reload

    # restore the environment first, then the original objects of the module
    monkeypatch.undo()
    vars(mod).update(snapshot)


def sleep_in_this_thread(monkeypatch):
    """Patch time.sleep for the test's own thread only and return the list of its pauses. Background threads
    (the job worker, the retry loop, model reapers) keep the real sleep: with a global no-op they spun and filled
    the list with their own 0.5 / 5 s pauses (195666 entries instead of 2 in one full run)."""
    real, me, calls = time.sleep, threading.current_thread(), []

    def sleep(s):
        if threading.current_thread() is me:
            calls.append(s)
        else:
            real(s)

    monkeypatch.setattr(time, "sleep", sleep)
    return calls


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------- batch summaries (variant A)


def test_free_vram_after_external_stop_resets_flag(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_mod.llm.full_gpu
    llm_srv.models = None  # the model was stopped from outside: the port is silent
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_mod.llm.full_gpu is False
    assert llm_srv.scripts == []


def test_free_vram_after_other_profile_took_port_resets_flag(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.models = ["qwen-coder"]  # another profile on the port: our model is unloaded
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_mod.llm.full_gpu is False
    assert llm_srv.scripts == []


def test_free_vram_waits_for_busy_model_then_unloads(llm_srv, monkeypatch):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.busy = True
    threading.Timer(0.8, lambda: setattr(llm_srv, "busy", False)).start()
    t0 = time.monotonic()
    llm_mod.llm.free_vram_for_whisper()
    assert time.monotonic() - t0 >= 0.5  # waited until the model was free
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu


def test_free_vram_stop_while_waiting_raises_jobstopped(llm_srv, monkeypatch):
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.busy = True
    with pytest.raises(JobStopped):
        llm_mod.llm.free_vram_for_whisper(should_stop=lambda: True)
    assert llm_mod.llm.full_gpu


def test_free_vram_silent_server_resets_flag_after_retries(llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_SILENT_SECONDS", 0.6)
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.models = None  # the server does not answer
    llm_mod.llm.free_vram_for_whisper()
    assert not llm_mod.llm.full_gpu and llm_srv.scripts == []


def test_failed_start_with_model_up_keeps_full_gpu_flag(llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 1  # the script returned an error, but the server came up
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure(full_gpu=True)
    assert llm_mod.llm.full_gpu


def test_free_vram_short_silence_is_not_treated_as_stopped(llm_srv, monkeypatch):
    """The model may still be loading after a failed start: a short silence — wait, do not give away VRAM."""
    monkeypatch.setattr(llm_mod, "LLM_SILENT_SECONDS", 5)
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.models = None
    threading.Timer(0.8, lambda: setattr(llm_srv, "models", [llm_mod.LLM_MODEL])).start()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu  # got an answer and unloaded


# ---------------------------------------------------------------- LLAMA_HOME and script paths

_HOME = r"D:\Инструменты\llama cpp"  # a space and Cyrillic letters, as on a real Windows profile


@pytest.mark.parametrize(
    "env, start, stop",
    [
        ({"LLAMA_HOME": _HOME}, os.path.join(_HOME, "scripts", START_NAME), os.path.join(_HOME, "scripts", STOP_NAME)),
        ({"LLAMA_HOME": "D:\\llama\\"}, "D:\\llama\\scripts\\" + START_NAME, "D:\\llama\\scripts\\" + STOP_NAME),
        ({}, os.path.join(DEFAULT_HOME, "scripts", START_NAME), os.path.join(DEFAULT_HOME, "scripts", STOP_NAME)),
        (
            {"LLAMA_HOME": ""},
            os.path.join(DEFAULT_HOME, "scripts", START_NAME),
            os.path.join(DEFAULT_HOME, "scripts", STOP_NAME),
        ),
        (
            {"LLAMA_HOME": "   "},
            os.path.join(DEFAULT_HOME, "scripts", START_NAME),
            os.path.join(DEFAULT_HOME, "scripts", STOP_NAME),
        ),
        (
            {
                "LLAMA_HOME": r"D:\llama",
                "LLM_START_SCRIPT": r"E:\custom\start.ps1",
                "LLM_STOP_SCRIPT": r"E:\custom\stop.ps1",
            },
            r"E:\custom\start.ps1",
            r"E:\custom\stop.ps1",
        ),
        (
            {"LLAMA_HOME": r"D:\llama", "LLM_START_SCRIPT": r"E:\custom\start.ps1"},
            r"E:\custom\start.ps1",
            os.path.join(r"D:\llama", "scripts", STOP_NAME),
        ),
        (
            {"LLAMA_HOME": r"D:\llama", "LLM_STOP_SCRIPT": r"E:\custom\stop.ps1"},
            os.path.join(r"D:\llama", "scripts", START_NAME),
            r"E:\custom\stop.ps1",
        ),
    ],
)
def test_llama_home_and_script_paths(reload_llm, env, start, stop):
    mod = reload_llm(**env)
    assert (mod.LLM_START_SCRIPT, mod.LLM_STOP_SCRIPT) == (start, stop)


# ---------------------------------------------------------------- summaries through the text model


def test_ensure_model_loaded_sends_nothing(ws, llm_srv):
    llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_server_down_starts_profile(ws, llm_srv):
    llm_srv.models = None
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.START]  # nothing to stop
    assert llm_srv.models == ["qwen-text"]


def test_ensure_empty_profile_list_starts_without_stop(ws, llm_srv):
    llm_srv.models = []
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.START]


def test_ensure_start_failure_reports_code_and_tail(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_code = 3
    llm_srv.start_text = "x" * 1000 + " CUDA out of memory"
    with pytest.raises(RuntimeError) as e:
        llm_mod.llm.ensure()
    assert "код 3" in str(e.value)
    assert "CUDA out of memory" in str(e.value)
    assert len(str(e.value)) < 500  # only the tail of the output goes into the error


def test_ensure_start_ok_but_model_missing_raises(ws, llm_srv):
    llm_srv.models = None
    llm_srv.start_loads = False  # the script returned 0, but qwen-text did not appear on the port
    with pytest.raises(RuntimeError, match="не удалось запустить qwen-text"):
        llm_mod.llm.ensure()


def test_ensure_other_profile_is_refused_untouched(ws, llm_srv):
    llm_srv.models = ["qwen-coder"]
    with pytest.raises(RuntimeError, match="qwen-coder"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_mixed_with_foreign_profile_is_refused(ws, llm_srv):
    llm_srv.models = ["qwen-vision", "qwen-coder"]
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []  # vision is not stopped: another profile is next to it


def test_ensure_idle_switchable_profile_is_stopped_then_started(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    llm_srv.busy = False
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    assert llm_srv.models == ["qwen-text"]


def test_ensure_busy_switchable_profile_is_refused(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    llm_srv.busy = True
    with pytest.raises(RuntimeError, match="занят работой"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_ensure_custom_switchable_list(ws, llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_SWITCHABLE", ["qwen-x"])
    llm_srv.models = ["qwen-x"]
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    llm_srv.models = ["qwen-vision"]  # no longer in the list — left alone
    llm_srv.scripts.clear()
    with pytest.raises(RuntimeError):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_chat_joins_deltas_and_strips(ws, llm_srv):
    llm_srv.reply = ["  Привет", ", мир  "]
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "Привет, мир"


def test_chat_ignores_noise_lines(ws, llm_srv):
    llm_srv.reply = ["Ответ"]
    llm_srv.after_reply = [
        ": keep-alive",
        "event: ping",
        "data: {не json",
        'data: {"choices": []}',
        'data: {"choices": [{"delta": null}]}',
        'data: {"choices": [{"delta": {"content": null}}]}',
        "",
    ]
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "Ответ"


def test_chat_stops_reading_at_done_marker(ws, llm_srv):
    llm_srv.reply = ["конец"]
    llm_srv.after_done = ['data: {"choices": [{"delta": {"content": " ЛИШНЕЕ"}}]}']
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "конец"


def test_chat_request_body_fields(ws, llm_srv):
    msgs = [{"role": "system", "content": "сис"}, {"role": "user", "content": "Текст «кавычки» 2–4"}]
    llm_mod.llm.chat(msgs)
    path, body = llm_srv.requests[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == llm_mod.LLM_MODEL and body["stream"] is True
    assert body["max_tokens"] == llm_mod.LLM_MAX_TOKENS
    assert body["messages"] == msgs  # Cyrillic and special characters in full


def test_chat_stop_before_request_sends_nothing(ws, llm_srv):
    with pytest.raises(ws.JobStopped):
        llm_mod.llm.chat([{"role": "user", "content": "x"}], should_stop=lambda: True)
    assert llm_srv.requests == []
    assert llm_mod.llm.active == 0


def test_chat_stop_mid_stream_raises_and_releases(ws, llm_srv):
    llm_srv.reply = ["a", "b", "c", "d"]
    calls = itertools.count()
    with pytest.raises(ws.JobStopped):
        # 1st call — before the request (no), then per line; stop on the second line
        llm_mod.llm.chat([{"role": "user", "content": "x"}], should_stop=lambda: next(calls) >= 2)
    assert llm_mod.llm.active == 0


def test_chat_http_error_propagates_and_releases(ws, llm_srv):
    llm_srv.chat_code = 500
    with pytest.raises(urllib.error.HTTPError):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert llm_mod.llm.active == 0


def test_chat_connection_refused_propagates_and_releases(ws, monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(urllib.request.ProxyHandler({})))
    monkeypatch.setattr(llm_mod, "LLM_URL", f"http://127.0.0.1:{closed_port()}")
    settle_llm()
    with pytest.raises(OSError):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert llm_mod.llm.active == 0


def test_chat_counts_active_while_streaming(ws, llm_srv):
    seen = {}

    def during():
        seen["active"] = llm_mod.llm.active
        seen["unload"] = llm_mod.llm.unload_if_idle()  # from the same server thread: the client waits for the answer

    llm_srv.before_stream = during
    llm_mod.llm.chat([{"role": "user", "content": "x"}])
    assert seen == {"active": 1, "unload": False}
    assert llm_srv.scripts == []  # the unload did not touch a model someone is using


def test_chat_concurrent_calls_all_answer_and_counter_returns_to_zero(ws, llm_srv):
    results, errors = [], []

    def worker(i):
        try:
            results.append(llm_mod.llm.chat([{"role": "user", "content": f"запрос {i}"}]))
        except Exception as e:  # pragma: no cover - ends up in the assert below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert results == ["Тезисы готовы"] * 6
    assert len(llm_srv.requests) == 6
    assert llm_mod.llm.active == 0


def test_unload_idle_qwen_text_runs_stop_script(ws, llm_srv):
    assert llm_mod.llm.unload_if_idle() is True
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_other_profile_only_is_not_touched(ws, llm_srv):
    llm_srv.models = ["qwen-coder"]
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_switchable_profile_is_not_touched(ws, llm_srv):
    llm_srv.models = ["qwen-vision"]
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_server_down_is_noop(ws, llm_srv):
    llm_srv.models = None
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_refused_while_our_request_active(ws, llm_srv):
    llm_mod.llm.active = 1
    try:
        assert llm_mod.llm.unload_if_idle() is False
    finally:
        llm_mod.llm.active = 0
    assert llm_srv.scripts == []


def test_unload_waits_while_other_client_busy_then_unloads(ws, llm_srv, monkeypatch):
    sleeps = sleep_in_this_thread(monkeypatch)
    llm_srv.busy_seq = [True, True]  # busy twice, then free
    assert llm_mod.llm.unload_if_idle() is True
    assert len(sleeps) == 2
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_gives_up_when_busy_all_the_time(ws, llm_srv, monkeypatch):
    sleeps = sleep_in_this_thread(monkeypatch)
    llm_srv.busy = True
    assert llm_mod.llm.unload_if_idle() is False
    assert len(sleeps) == 10  # no more than five seconds of waiting
    assert llm_srv.scripts == []


def test_unload_stop_script_failure_returns_false(ws, llm_srv):
    llm_srv.stop_code = 1
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == [llm_srv.STOP]


def test_unload_async_swallows_exceptions(ws, monkeypatch):
    done = threading.Event()

    def boom():
        done.set()
        raise RuntimeError("stop script exploded")

    monkeypatch.setattr(llm_mod.llm, "unload_if_idle", boom)
    worker_mod.unload_llm_async()
    assert done.wait(5), "фоновая выгрузка не запустилась"


def test_unload_between_ensure_and_chat_must_not_kill_summary(ws, llm_srv, monkeypatch, tmp_path):
    """A job with a summary passed ensure(), and before the first request (n_ctx) a background unload for a neighbouring
    stopped job stops qwen-text. Expected: the summary is made anyway."""
    real_n_ctx = llm_mod.llm.n_ctx

    def n_ctx_with_neighbour_unload():
        llm_mod.llm.unload_if_idle()  # the background unload slipped in between ensure() and chat()
        return real_n_ctx()

    monkeypatch.setattr(llm_mod.llm, "n_ctx", n_ctx_with_neighbour_unload)
    job = make_job_summary(ws, tmp_path)
    paths = summary_step.job_summary(
        job, runners.render("md", _segs(), SimpleNamespace(duration=4.0, language="ru"), META), tmp_path, "lec", "x"
    )
    assert "summary_error" not in job
    assert [Path(p).name for p in paths] == ["summary_lec.md"]


def test_chat_raises_on_stream_error(ws, llm_srv):
    """A llama-server error mid-stream — RuntimeError with its text, not "empty answer"."""
    llm_srv.reply = ["a"]
    llm_srv.after_reply = ['data: {"error": {"message": "ctx full"}}']
    with pytest.raises(RuntimeError, match="ctx full"):
        llm_mod.llm.chat([{"role": "user", "content": "x"}])


def test_ensure_slots_unavailable_does_not_stop_vision(ws, llm_srv):
    """/slots did not answer — busy state unknown: someone else's vision is not stopped."""
    llm_srv.models = ["qwen-vision"]
    llm_srv.slots_code = 501
    with pytest.raises(RuntimeError, match="занят работой"):
        llm_mod.llm.ensure()
    assert llm_srv.scripts == []


def test_unload_skipped_when_slots_unavailable(ws, llm_srv):
    llm_srv.slots_code = 503
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_unload_rechecks_profile_before_stop(ws, llm_srv, monkeypatch):
    """While waiting for a free slot another profile came up on the port — the stop script is not run."""
    llm_srv.busy_seq = [True]
    orig = llm_mod.llm.busy

    def busy_then_switch():
        r = orig()
        llm_srv.models = ["qwen-vision"]
        return r

    monkeypatch.setattr(llm_mod.llm, "busy", busy_then_switch)
    assert llm_mod.llm.unload_if_idle() is False
    assert llm_srv.scripts == []


def test_ensure_full_gpu_restarts_idle_model_once(llm_srv):
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]
    assert llm_srv.start_args == [llm_mod.LLM_BATCH_ARGS] and llm_mod.llm.full_gpu
    llm_mod.llm.ensure(full_gpu=True)
    llm_mod.llm.ensure()
    assert llm_srv.scripts == [llm_srv.STOP, llm_srv.START]  # already in the right mode — no restarts


def test_ensure_full_gpu_does_not_restart_busy_model(llm_srv):
    llm_srv.busy = True
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == [] and not llm_mod.llm.full_gpu


def test_ensure_full_gpu_disabled_by_empty_args(llm_srv, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_BATCH_ARGS", [])
    llm_mod.llm.ensure(full_gpu=True)
    assert llm_srv.scripts == []


def test_ensure_plain_start_has_no_extra_args(llm_srv):
    llm_srv.models = None
    llm_mod.llm.ensure()
    assert llm_srv.start_args == [[]] and not llm_mod.llm.full_gpu


def test_free_vram_for_whisper_unloads_only_full_gpu_model(llm_srv):
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == []  # normal mode: both models fit
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [llm_srv.STOP] and not llm_mod.llm.full_gpu


def test_free_vram_for_whisper_busy_model_logs_and_keeps_flag(llm_srv, caplog, monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_TIMEOUT", 0.3)  # waits for the model to be free no longer than LLM_TIMEOUT
    llm_mod.llm.ensure(full_gpu=True)
    llm_srv.scripts.clear()
    llm_srv.busy = True
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [] and llm_mod.llm.full_gpu
    assert "may run out of VRAM" in caplog.text


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
def test_chat_reports_every_20_pieces_capped_at_095(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch, expected=100)
    llm_srv.reply = ["w"] * 200
    seen = []
    llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=seen.append)
    assert len(seen) == 10  # every 20 chunks
    assert seen[:4] == pytest.approx([0.2, 0.4, 0.6, 0.8])
    assert seen[-1] == 0.95 and max(seen) <= 0.95  # the bar does not reach 100 without an answer
    assert seen == sorted(seen)


@pytest.mark.usefixtures("llm_srv")
def test_chat_no_progress_call_before_20_pieces(ws, llm_srv, monkeypatch):
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 19
    seen = []
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=seen.append) == "w" * 19
    assert seen == []


@pytest.mark.usefixtures("llm_srv")
def test_chat_without_progress_callback_still_answers(ws, llm_srv):
    llm_srv.reply = ["w"] * 50
    assert llm_mod.llm.chat([{"role": "user", "content": "x"}]) == "w" * 50


@pytest.mark.usefixtures("llm_srv")
def test_chat_progress_callback_exception_is_not_swallowed_silently(ws, llm_srv, monkeypatch):
    """The progress callback is part of the stream: its error must not silently eat the model's answer."""
    fine_progress(ws, monkeypatch)
    llm_srv.reply = ["w"] * 40

    def boom(f):
        raise ValueError("progress boom")

    with pytest.raises(ValueError, match="progress boom"):
        llm_mod.llm.chat([{"role": "user", "content": "x"}], progress=boom)
    assert llm_mod.llm.active == 0  # the busy counter went back


# ---------------------------------------------------------------- truncated model answers


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_chat_checks_finish_reason(ws, monkeypatch, finish):
    settle_llm()  # a job thread of an earlier test may still be inside chat()
    lines = [
        {"choices": [{"delta": {"content": "текст"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": finish}]},
        {"choices": [], "usage": {}},
    ]
    raw = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(raw.encode()))
    if finish == "stop":
        assert llm_mod.llm.chat([]) == "текст"
    else:
        with pytest.raises(ws.LLMTruncated) as e:
            llm_mod.llm.chat([])
        assert e.value.text == "текст"
    assert llm_mod.llm.active == 0


def test_shared_server_of_unknown_sleep_state_is_used_and_not_stopped(llm_srv):
    # Risk: a summary stops the model that other projects are using, or refuses to work with it.
    llm_srv.models, llm_srv.shared, llm_srv.n_ctx = ["qwen-coder", "qwen-text", "qwen-vision"], True, 65536
    llm_mod.llm.ensure()
    llm_mod.llm.ensure(full_gpu=True)
    llm_mod.llm.full_gpu = True  # left from the time before the shared server
    assert llm_mod.llm.unload_if_idle() is False
    llm_mod.llm.full_gpu = True
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == [] and not llm_mod.llm.full_gpu
    assert llm_mod.llm.n_ctx() == 65536


@pytest.mark.parametrize(
    ("props", "busy", "stopped"),
    [
        ({"is_sleeping": False}, False, True),
        ({"is_sleeping": False}, True, False),
        ({"is_sleeping": True}, False, False),
        ({}, False, False),
        (None, False, False),
    ],
    ids=["loaded-idle", "loaded-busy", "sleeping", "no-sleep-field", "no-props"],
)
def test_shared_server_is_stopped_before_whisper_only_when_loaded_and_idle(llm_srv, props, busy, stopped):
    # Risk: Whisper has no VRAM next to the loaded model, or another project's request is cut.
    llm_srv.models, llm_srv.shared = ["qwen-coder", "qwen-text", "qwen-vision"], True
    llm_srv.props, llm_srv.busy = props, busy
    llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == ([llm_mod.LLM_STOP_SCRIPT] if stopped else [])
    if props != {"is_sleeping": False}:
        assert "/slots" not in llm_srv.gets  # a slot query may wake a sleeping server


def test_shared_server_with_our_own_request_is_not_stopped(llm_srv):
    llm_srv.models, llm_srv.shared = ["qwen-coder", "qwen-text"], True
    llm_srv.props = {"is_sleeping": False}
    with llm_mod.llm.using():
        llm_mod.llm.free_vram_for_whisper()
    assert llm_srv.scripts == []
