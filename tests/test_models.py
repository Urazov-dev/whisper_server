"""app/transcription/models.py: ModelManager unload and the batched pipeline cache."""
import threading

from app.transcription import models as models_mod, transcribe as transcribe_mod
from helpers import AUDIO, _ws_module, tx


def _slot(model=None, batched=None, active=0):
    return {"model": model, "batched": batched, "active": active, "last_used": 0.0,
            "load_lock": threading.Lock()}


def test_unload_clears_model_and_batched_pipeline(_ws_module):
    mm = models_mod.ModelManager()
    mm._slots["large-v3"] = _slot(model=object(), batched=object())
    assert mm.unload(name="large-v3") == ["large-v3"]
    assert mm._slots["large-v3"]["model"] is None
    assert mm._slots["large-v3"]["batched"] is None


def test_unload_skips_busy_slot_and_keeps_pipeline(_ws_module):
    mm = models_mod.ModelManager()
    pipe = object()
    mm._slots["busy"] = _slot(model=object(), batched=pipe, active=1)
    assert mm.unload(name="busy") == []
    assert mm._slots["busy"]["batched"] is pipe


def test_rebuilt_pipeline_after_unload(tx, monkeypatch):
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 1
    tx.mgr.slot["batched"] = None  # as after unload(): the pipeline is recreated for the new model
    transcribe_mod.transcribe_audio(AUDIO, "large-v3", language="ru", batched=True)
    assert len(tx.pipes) == 2
