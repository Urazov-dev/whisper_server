"""app/transcription/transcribe.py: sequential and batched decoding, OOM fallback, stop (model faked)."""
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
from app import config
from app.errors.job_errors import JobStopped
from app.transcription import models as models_mod, transcribe as transcribe_mod
from helpers import AUDIO, CountingEngine, Engine, MgrFake, _real_runners, _ws_module, tx


def _with_errors(model, errs, pipes):
    p = Engine(errors=errs)
    p.model = model
    pipes.append(p)
    return p


def _gen_pipe(model, pipes):
    p = Engine(gen_fail=RuntimeError("CUDA failed with error out of memory"))
    p.model = model
    pipes.append(p)
    return p


def _empty_pipe(model, pipes):
    p = Engine(segs=[])
    p.model = model
    pipes.append(p)
    return p


# ---------------------------------------------------------------- batch summaries (variant A)

def test_transcribe_audio_frees_text_model_before_acquiring_whisper(ws, monkeypatch):
    order = []
    monkeypatch.setattr(llm_mod.llm, "free_vram_for_whisper", lambda *a: order.append("free"))

    class Mgr:
        def acquire(self, name):
            order.append("acquire")
            raise RuntimeError("дальше не идём")
    monkeypatch.setattr(models_mod, "manager", Mgr())
    with pytest.raises(RuntimeError, match="дальше не идём"):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3")
    assert order == ["free", "acquire"]


def test_transcribe_audio_stop_before_load_does_not_touch_text_model(ws, monkeypatch):
    order = []
    monkeypatch.setattr(llm_mod.llm, "free_vram_for_whisper", lambda *a: order.append("free"))

    class Mgr:
        def acquire(self, name):
            order.append("acquire")
    monkeypatch.setattr(models_mod, "manager", Mgr())
    with pytest.raises(JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", should_stop=lambda: True)
    assert order == []


# ---------------------------------------------------------------- batched mode and resume after a restart

def test_batched_uses_pipeline_with_forced_vad_and_batch_size(tx):
    segs, info = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False, batched=True)
    assert len(tx.pipes) == 1 and tx.model.calls == []
    kw = tx.pipes[0].calls[0]
    assert kw["vad_filter"] is True  # without VAD batched mode does not cut the recording: forced
    assert kw["batch_size"] == config.BATCH_SIZE >= 1
    assert kw["language"] == "ru" and kw["beam_size"] == config.BEAM_SIZE
    assert [s.text for s in segs] == ["Привет", "мир"] and info.language == "ru"


def test_sequential_default_does_not_create_pipeline(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False)
    assert tx.pipes == []
    kw = tx.model.calls[0]
    assert kw["vad_filter"] is False  # the original parameter is untouched in sequential mode
    assert "batch_size" not in kw


def test_pipeline_created_once_and_cached_in_slot(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 1
    assert len(tx.pipes[0].calls) == 2
    assert tx.mgr.slot["batched"] is tx.pipes[0]
    assert tx.pipes[0].model is tx.model  # a wrapper around the loaded model


def test_oom_falls_back_to_sequential_with_original_kwargs(tx, monkeypatch):
    pipe_err = [RuntimeError("CUDA failed with error out of memory")]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _with_errors(model, pipe_err, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", vad_filter=False, batched=True)
    assert len(tx.pipes[0].calls) == 1  # there was a batched attempt
    assert len(tx.model.calls) == 1     # and a fallback to sequential mode
    seq = tx.model.calls[0]
    assert "batch_size" not in seq and seq["vad_filter"] is False  # the original kwargs, not the batched ones
    assert len(segs) == 2


@pytest.mark.parametrize("msg", [
    "CUDA failed with error out of memory",
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "OUT OF MEMORY",
    "cudaErrorMemoryAllocation: out of memory",
    "RuntimeError: cudaErrorMemoryAllocation",
])
def test_oom_message_variants_trigger_fallback(tx, monkeypatch, msg):
    errs = [RuntimeError(msg)]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, errs, tx.pipes))
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.model.calls) == 1


@pytest.mark.parametrize("exc", [RuntimeError("ffmpeg: invalid data"), ValueError("bad model"),
                                 OSError("disk full")])
def test_non_oom_error_propagates_without_fallback(tx, monkeypatch, exc):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, [exc], tx.pipes))
    with pytest.raises(type(exc)):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert tx.model.calls == []  # not swallowed and not retried
    assert tx.mgr.released == 1  # the slot is released even on an error


def test_oom_raised_lazily_during_iteration_still_falls_back(tx, monkeypatch):
    """faster-whisper returns a lazy generator: OOM may arrive only while reading segments."""
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _gen_pipe(model, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.model.calls) == 1
    assert len(segs) == 2


def test_oom_on_both_paths_propagates(tx, monkeypatch):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _with_errors(model, [RuntimeError("out of memory")], tx.pipes))
    tx.model._errors = [RuntimeError("out of memory again")]
    with pytest.raises(RuntimeError, match="again"):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert tx.mgr.released == 1


def test_multi_language_and_hotwords_reach_pipeline(tx):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="multi", prompt="Доклад", hotwords="RAG, MCP",
                           batched=True)
    kw = tx.pipes[0].calls[0]
    assert kw["language"] is None and kw["multilingual"] is True
    assert kw["hotwords"] == "RAG, MCP" and kw["initial_prompt"] == "Доклад"


def test_old_faster_whisper_typeerror_drops_hotwords_and_retries(tx, monkeypatch):
    err = [TypeError("transcribe() got an unexpected keyword argument 'hotwords'")]
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: _with_errors(model, err, tx.pipes))
    segs, _ = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", hotwords="RAG", batched=True)
    assert len(segs) == 2
    assert "hotwords" in tx.pipes[0].calls[0] and "hotwords" not in tx.pipes[0].calls[1]


def test_unrelated_typeerror_is_not_swallowed(tx):
    tx.model._errors = [TypeError("transcribe() got an unexpected keyword argument 'bogus'")]
    with pytest.raises(TypeError):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", hotwords="RAG")


def test_empty_result_is_returned_not_error(tx, monkeypatch):
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline",
                        lambda model: _empty_pipe(model, tx.pipes))
    segs, info = transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert segs == [] and info.duration == 4.0


def test_batched_keeps_segment_timestamps(_ws_module, monkeypatch):
    """Batched mode asks for timestamps inside chunks (otherwise SRT gets 30 s blocks)."""
    ws = _ws_module
    calls = []

    class FakePipe:
        def __init__(self, model):
            pass

        def transcribe(self, audio, **kw):
            calls.append(kw)
            return iter([]), SimpleNamespace(duration=1.0, language="ru")

    slot = {"model": object(), "batched": None}
    monkeypatch.setattr(models_mod.manager, "acquire", lambda name: slot)
    monkeypatch.setattr(models_mod.manager, "release", lambda s: None)
    monkeypatch.setattr(transcribe_mod, "pick_language", lambda m, a, l: "ru")
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", FakePipe)
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True)
    assert calls[0]["without_timestamps"] is False and calls[0]["vad_filter"] is True


# ---------------------------------------------------------------- stop and run again

@pytest.mark.usefixtures("_real_runners")
def test_decode_stops_before_start_without_calling_engine(_ws_module):
    eng = CountingEngine()
    with pytest.raises(_ws_module.JobStopped):
        _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", lambda: True)
    assert eng.calls == [] and eng.produced == 0


@pytest.mark.usefixtures("_real_runners")
def test_decode_stops_mid_stream_after_current_segment(_ws_module):
    eng = CountingEngine(n=5)
    answers = iter([False, False, True])  # before the start, after segment 0, after segment 1
    with pytest.raises(_ws_module.JobStopped):
        _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", lambda: next(answers))
    assert eng.produced == 2  # the generator is not pulled further


@pytest.mark.usefixtures("_real_runners")
def test_decode_without_stop_returns_all_segments(_ws_module):
    eng = CountingEngine(n=4)
    segs, info = _ws_module._decode_segments(eng, AUDIO, {"language": "ru"}, None, "t", None)
    assert len(segs) == 4 and info is eng.info


@pytest.mark.usefixtures("_real_runners")
def test_sequential_transcribe_stops_and_releases_slot(_ws_module, monkeypatch):
    ws = _ws_module
    model = CountingEngine(n=5)
    mgr = MgrFake(model)
    monkeypatch.setattr(models_mod, "manager", mgr)
    seen = {"n": 0}

    def stop_after_two():
        seen["n"] += 1
        return seen["n"] > 3  # 1st check — before loading the model, 2nd — before the start

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=False, should_stop=stop_after_two)
    assert model.produced == 2 and mgr.released == 1


@pytest.mark.usefixtures("_real_runners")
def test_batched_stop_does_not_fall_back_to_sequential(_ws_module, monkeypatch):
    """JobStopped is not like running out of VRAM: batched mode is not rerun as sequential."""
    ws = _ws_module
    model = CountingEngine(n=5)
    pipe = CountingEngine(n=5)
    mgr = MgrFake(model)
    monkeypatch.setattr(models_mod, "manager", mgr)
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    seen = {"n": 0}

    def stop_after_one():
        seen["n"] += 1
        return seen["n"] > 2  # 1st check — before loading the model

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=stop_after_one)
    assert model.calls == []  # sequential mode did not run
    assert pipe.produced == 1 and mgr.released == 1


@pytest.mark.usefixtures("_real_runners")
def test_batched_stop_before_start_skips_pipeline(_ws_module, monkeypatch):
    ws = _ws_module
    model = CountingEngine()
    pipe = CountingEngine()
    monkeypatch.setattr(models_mod, "manager", MgrFake(model))
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=lambda: True)
    assert pipe.calls == [] and model.calls == []


@pytest.mark.usefixtures("_real_runners")
def test_oom_then_stop_during_sequential_retry_is_stop(_ws_module, monkeypatch):
    """Batched mode failed on memory → sequential mode, and the user pressed "Stop" right there."""
    ws = _ws_module

    class OomEngine(CountingEngine):
        def transcribe(self, audio, **kw):
            if "batch_size" in kw:
                raise RuntimeError("CUDA out of memory")
            return super().transcribe(audio, **kw)

    model = CountingEngine(n=5)
    pipe = OomEngine(n=5)
    monkeypatch.setattr(models_mod, "manager", MgrFake(model))
    monkeypatch.setattr(transcribe_mod, "BatchedInferencePipeline", lambda model: pipe)
    monkeypatch.setattr(transcribe_mod, "gc", SimpleNamespace(collect=lambda: 0))
    seen = {"n": 0}

    def stop_on_second_check():
        seen["n"] += 1
        return seen["n"] >= 2  # 1st check — before batched mode, 2nd — before sequential

    with pytest.raises(ws.JobStopped):
        transcribe_mod.transcribe_audio(AUDIO, "large-v3", "ru", batched=True, should_stop=stop_on_second_check)
    assert model.calls == []  # sequential mode did not start: the stop came before it
