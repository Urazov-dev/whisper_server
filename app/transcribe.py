"""Распознавание речи: обычный и пакетный (BatchedInferencePipeline) режимы, выбор языка, сбор сегментов.

Главное: transcribe_audio (берёт слот модели у models.manager, выбирает язык, собирает kwargs:
prompt, hotwords, temperature, multilingual), _decode_segments (сегменты + прогресс + проверка
остановки после каждого сегмента), pick_language, _is_oom (нехватка видеопамяти -> откат пакетного
режима на обычный с исходными kwargs).
Зависимости: app.models (manager), app.config, app.errors (JobStopped), app.summary.llm
(освободить VRAM от текстовой модели в режиме пачки), faster_whisper.
Легко сломать: manager брать как models.manager, BatchedInferencePipeline/pick_language/gc/time —
через этот модуль (тесты подменяют их здесь); JobStopped не должен путаться с OOM-откатом.
"""
import gc
import logging
import time

from faster_whisper import BatchedInferencePipeline

import app.summary.llm as llm_mod
from app import config, models
from app.errors import JobStopped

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
    """Запуск транскрипции и сбор сегментов с прогрессом. Старый faster-whisper без hotwords/
    multilingual: параметр отбрасывается с предупреждением. should_stop() проверяется после каждого
    сегмента: True — JobStopped (генератор бросается, модель свободна)."""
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
    log.info("Start %s: %.0fs audio, lang=%s, mode=%s", label, info.duration, info.language,
             f"batched x{kwargs['batch_size']}" if "batch_size" in kwargs else "sequential")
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


def transcribe_audio(audio, model_name, language=None, task="transcribe", prompt=None,
                     vad_filter=True, temperature=None, progress=None, label="", hotwords=None,
                     batched=False, should_stop=None):
    """batched=True — пакетный режим faster-whisper (BatchedInferencePipeline): запись режется по
    паузам (VAD) на куски до 30 с, на GPU идёт BATCH_SIZE кусков разом — в разы быстрее; куски
    распознаются независимо (без текста предыдущего). Не хватило видеопамяти — обычный режим."""
    if should_stop and should_stop():  # остановили, пока скачивался звук: модель не загружать
        raise JobStopped()
    llm_mod.llm.free_vram_for_whisper(should_stop)  # текстовая модель целиком на GPU (саммари пачки) — выгрузить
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
                # без VAD пакетный режим не режет запись; without_timestamps=False — иначе один сегмент
                # на кусок до 30 с и крупные блоки в SRT/VTT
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
