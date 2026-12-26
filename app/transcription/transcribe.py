"""Speech recognition: sequential and batched (BatchedInferencePipeline) modes, language choice, segment collection.
Layer: service (language, kwargs, OOM fallback); the model comes from the models adapter.
Main: transcribe_audio (model slot from models.manager, language, kwargs: prompt, hotwords, temperature,
multilingual), _decode_segments (progress + stop check after each segment), pick_language, _is_oom (out of VRAM ->
fall back from batched to sequential with the original kwargs).
Depends on: app.transcription.models, app.config, app.errors.job_errors, app.summary.llm (frees VRAM), faster_whisper.
Easy to break: manager as models.manager, BatchedInferencePipeline/pick_language/gc/time through this module (tests
patch them here); JobStopped must not be confused with the OOM fallback.
"""

import gc
import logging
import time

from faster_whisper import BatchedInferencePipeline

import app.summary.llm as llm_mod
from app import config
from app.errors.job_errors import JobStopped
from app.transcription import models

log = logging.getLogger("whisper")


def pick_language(model, audio, requested):
    if requested == "multi":
        return None
    if requested:
        return requested
    try:
        lang, _prob, all_probs = model.detect_language(audio=audio)
    except Exception:
        return None
    allowed = [(l, p) for l, p in all_probs if l in config.LANGUAGES]
    return max(allowed, key=lambda x: x[1])[0] if allowed else lang


def _decode_segments(engine, audio, kwargs, progress, label, should_stop=None):
    """Runs transcription and collects segments with progress. Old faster-whisper without hotwords/
    multilingual: the parameter is dropped with a warning. should_stop() is checked after each
    segment: True — JobStopped (the generator is abandoned, the model is free)."""
    if should_stop and should_stop():
        raise JobStopped()
    while True:
        try:
            segments, info = engine.transcribe(audio, **kwargs)
            break
        except TypeError as e:
            bad = [k for k in ("hotwords", "multilingual") if k in kwargs and k in str(e)]
            if not bad:
                raise
            log.warning("faster-whisper does not support %s; upgrade it. Ignoring.", bad)
            for k in bad:
                kwargs.pop(k)
    log.info(
        "Start %s: %.0fs audio, lang=%s, mode=%s",
        label,
        info.duration,
        info.language,
        f"batched x{kwargs['batch_size']}" if "batch_size" in kwargs else "sequential",
    )
    segs, last_logged = [], 0
    for s in segments:
        if should_stop and should_stop():
            log.info("%s: stopped by user", label)
            raise JobStopped()
        segs.append(s)
        if info.duration:
            pct = min(99, int(s.end / info.duration * 100))
            if progress:
                progress(pct)
            if pct >= last_logged + 10:
                last_logged = pct - pct % 10
                log.info("  %s: %d%%", label, pct)
    return segs, info


def _is_oom(e):
    t = str(e).lower()
    return "out of memory" in t or "cudaerrormemoryallocation" in t


# Kept compact: formatted, the function would pass the 60-line limit.
# fmt: off
def transcribe_audio(audio, model_name, language=None, task="transcribe", prompt=None,
                     vad_filter=True, temperature=None, progress=None, label="", hotwords=None,
                     batched=False, should_stop=None):
    """batched=True — faster-whisper batched mode (BatchedInferencePipeline): the recording is cut at
    pauses (VAD) into chunks of up to 30 s, the GPU runs BATCH_SIZE chunks at once — several times faster; chunks
    are recognised independently (without the previous text). Out of VRAM — sequential mode."""
    if should_stop and should_stop():  # stopped while the audio was downloading: do not load the model
        raise JobStopped()
    llm_mod.llm.free_vram_for_whisper(should_stop)  # the text model fully on the GPU (batch summary) — unload it
    slot = models.manager.acquire(model_name)
    try:
        with models.manager.infer_lock:
            m = slot["model"]
            lang = pick_language(m, audio, language)
            kwargs = dict(language=lang, task=task, beam_size=config.BEAM_SIZE,
                          vad_filter=vad_filter, initial_prompt=prompt or None)
            if language == "multi":
                kwargs["multilingual"] = True
            if temperature is not None:
                kwargs["temperature"] = temperature
            if hotwords:
                kwargs["hotwords"] = hotwords
            t0 = time.time()
            if batched:
                if slot["batched"] is None:
                    slot["batched"] = BatchedInferencePipeline(model=m)
                # without VAD batched mode does not cut the recording; without_timestamps=False — otherwise one segment
                # per chunk of up to 30 s and large blocks in SRT/VTT
                bkw = dict(kwargs, vad_filter=True, batch_size=config.BATCH_SIZE, without_timestamps=False)
                try:
                    segs, info = _decode_segments(slot["batched"], audio, bkw, progress, label,
                                                  should_stop)
                except Exception as e:
                    if not _is_oom(e):
                        raise
                    log.warning("%s: not enough VRAM for batch_size=%d (%s), retrying sequentially",
                                label, config.BATCH_SIZE, str(e)[:200])
                    gc.collect()
                    segs, info = _decode_segments(m, audio, kwargs, progress, label, should_stop)
            else:
                segs, info = _decode_segments(m, audio, kwargs, progress, label, should_stop)
            log.info("Done %s in %.1fs", label, time.time() - t0)
    finally:
        models.manager.release(slot)
    return segs, info
# fmt: on
