"""Whisper models: load on demand, cache by name, unload idle ones, free GPU memory.
Layer: adapter (faster-whisper models on the GPU) with its own shared state (manager, infer_lock).

Main: ModelManager (slots {model, batched, last_used, active}; acquire/release count active
users of a slot; unload unloads only inactive ones, by IDLE_TIMEOUT — the background _reaper) and
the single instance manager; infer_lock — one transcription at a time (saves VRAM).
Depends on: app.config (DEVICE, COMPUTE_TYPE, CPU_THREADS, MODEL_DIR, IDLE_TIMEOUT), faster_whisper.
Easy to break: read manager as models.manager (tests patch it on the module); settings only as
config.X; unload must call gc.collect() after dropping references, otherwise VRAM is not freed.
"""

import gc
import logging
import threading
import time

from faster_whisper import WhisperModel

from app import config

log = logging.getLogger("whisper")


class ModelManager:
    def __init__(self):
        self._slots = {}
        self._lock = threading.Lock()
        self.infer_lock = threading.Lock()  # one transcription at a time (saves VRAM)
        threading.Thread(target=self._reaper, daemon=True).start()

    def acquire(self, name):
        with self._lock:
            slot = self._slots.setdefault(
                name,
                {
                    "model": None,
                    "batched": None,
                    "last_used": time.time(),
                    "active": 0,
                    "load_lock": threading.Lock(),
                },
            )
            slot["active"] += 1
            slot["last_used"] = time.time()
        try:
            with slot["load_lock"]:
                if slot["model"] is None:
                    log.info("Loading model %s on %s (%s)...", name, config.DEVICE, config.COMPUTE_TYPE)
                    t0 = time.time()
                    slot["model"] = WhisperModel(
                        name,
                        device=config.DEVICE,
                        compute_type=config.COMPUTE_TYPE,
                        cpu_threads=config.CPU_THREADS,
                        download_root=config.MODEL_DIR,
                    )
                    log.info("Model %s loaded in %.1fs", name, time.time() - t0)
        except Exception:
            self.release(slot)
            raise
        return slot

    def release(self, slot):
        with self._lock:
            slot["active"] -= 1
            slot["last_used"] = time.time()

    def unload(self, name=None, only_idle=False):
        unloaded = []
        with self._lock:
            for n, s in self._slots.items():
                if name and n != name:
                    continue
                if s["model"] is None or s["active"] > 0:
                    continue
                if only_idle and time.time() - s["last_used"] < config.IDLE_TIMEOUT:
                    continue
                s["model"] = s["batched"] = None
                unloaded.append(n)
        if unloaded:
            gc.collect()
            log.info("Unloaded: %s", ", ".join(unloaded))
        return unloaded

    def _reaper(self):
        while True:
            time.sleep(30)
            try:
                self.unload(only_idle=True)
            except Exception:
                log.exception("Reaper error")

    def status(self):
        now = time.time()
        with self._lock:
            return {
                n: {
                    "loaded": s["model"] is not None,
                    "active_requests": s["active"],
                    "idle_seconds": int(now - s["last_used"]),
                }
                for n, s in self._slots.items()
            }


manager = ModelManager()
