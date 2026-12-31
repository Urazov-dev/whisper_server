"""Client of the local text LLM (llama-server, profile qwen-text).
Layer: adapter (llama-server process and its HTTP API).

LLM_* settings are read from the environment at import: the app package must be imported AFTER
whisper.env is loaded in whisper_server.py, otherwise settings from whisper.env silently do not apply.
Main: TextLLM (ensure / chat / using / unload_if_idle / free_vram_for_whisper), LLMTruncated, the single instance llm.
Depends on: app.errors.job_errors (JobStopped), the "whisper" logger (same handlers and log file).
Easy to break: a shared server (several names) is stopped only before a transcription, loaded and idle; read LLM_* and llm
only through the module (llm_mod.LLM_URL), or test patches do not apply; answer progress uses SUMMARY_EXPECTED_TOKENS.
"""

import contextlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
import urllib.request

from app.errors.job_errors import JobStopped

log = logging.getLogger("whisper")

# ---------------- SUMMARY: local text LLM (llama-server, profile qwen-text) ----------------
# Profile and procedure — whisper-summary-profile.md. One llama-server profile on the port at a time.
LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-text")
# profiles that may be stopped for a summary if they are idle
LLM_SWITCHABLE = [m.strip() for m in os.getenv("LLM_SWITCHABLE", "qwen-vision").split(",") if m.strip()]
LLAMA_HOME = (
    os.getenv("LLAMA_HOME", "").strip() or r"C:\Projects\llama"
)  # llama.cpp folder with scripts\ (user env var; blank = default)
LLM_START_SCRIPT = os.getenv("LLM_START_SCRIPT", os.path.join(LLAMA_HOME, "scripts", "start-text-qwen4.ps1"))
LLM_STOP_SCRIPT = os.getenv("LLM_STOP_SCRIPT", os.path.join(LLAMA_HOME, "scripts", "stop-llama.ps1"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))  # first request after sleep + long text
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))  # answer length (summary of one part)
# batch with summaries (variant A): Whisper unloaded, model fully on GPU — ~×1.4 faster, but 20.5 GB:
# does not fit next to Whisper. Arguments for LLM_START_SCRIPT; empty — do not restart the model.
LLM_BATCH_ARGS = os.getenv("LLM_BATCH_ARGS", "-CpuMoeLayers 0").split()
LLM_SILENT_SECONDS = 30  # the server is silent longer — there is no process (model load ~10–12 s)
SUMMARY_EXPECTED_TOKENS = 2000  # typical answer length — for the summary progress bar


class LLMTruncated(RuntimeError):
    """The model's answer was cut off (length or context limit); text is what arrived."""

    def __init__(self, text):
        super().__init__("ответ модели оборван по лимиту длины")
        self.text = text


def _names(model):
    """All names of a served model: `id`, and `aliases` when one server works for several projects."""
    aliases = model.get("aliases")
    return [n for n in (model.get("id"), *(aliases if isinstance(aliases, list) else [])) if n]


def _shared(ids):
    """One server under several names belongs to other projects too: never stop or restart it."""
    return bool(ids) and len(ids) > 1


class TextLLM:
    """llama-server client: start the qwen-text profile, ask (streaming, with stop checks),
    unload — only if nobody uses the model right now (neither we nor other clients)."""

    def __init__(self):
        self._lock = threading.RLock()  # starting/stopping the profile
        self.active = 0  # our requests right now
        self.full_gpu = False  # we started the model with LLM_BATCH_ARGS (no room for Whisper)

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(urllib.request.Request(LLM_URL + path), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self):
        """Model names on the port, or None if the server does not answer."""
        try:
            data = self._get("/v1/models")
        except Exception:
            return None
        return list(dict.fromkeys(name for m in data.get("data", []) if isinstance(m, dict) for name in _names(m)))

    def n_ctx(self):
        try:
            for m in self._get("/v1/models").get("data", []):
                if LLM_MODEL in _names(m):
                    return int((m.get("meta") or {}).get("n_ctx") or 0) or None
        except Exception:
            pass
        return None

    def busy(self):
        """Someone (maybe another client) is processing a request right now."""
        try:
            return any(s.get("is_processing") for s in self._get("/slots"))
        except Exception:
            return True  # busy state unknown — treat as busy: never touch someone else's profile

    def _script(self, path, args=()):
        # output to a temp file, not a pipe: llama-server inherits handles and the pipe would never close
        with tempfile.TemporaryFile() as out:
            code = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path, *args],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=900,
            ).returncode
            out.seek(0)
            raw = out.read()[-2000:]
        try:  # PowerShell output to a file is in the console code page (OEM), not UTF-8
            text = raw.decode("oem")
        except (LookupError, UnicodeDecodeError):
            text = raw.decode("utf-8", "replace")
        text = text[-500:]
        return code, text

    def ensure(self, full_gpu=False):
        """The qwen-text profile is ready for a request; otherwise RuntimeError with a clear reason.
        full_gpu — for a batch summary: restart the model fully on the GPU if it is idle."""
        with self._lock:
            ids = self.models()
            if ids and LLM_MODEL in ids:
                if _shared(ids):
                    self.full_gpu = False
                    return
                if not full_gpu or self.full_gpu or not LLM_BATCH_ARGS or self.active or self.busy():
                    return  # already as needed, no mode set, or the model is answering someone right now
                log.info("LLM: restarting %s with all layers on GPU", LLM_MODEL)
                self._script(LLM_STOP_SCRIPT)
            elif ids:
                other = [i for i in ids if i not in LLM_SWITCHABLE]
                if other:  # e.g. qwen-coder for Claude Code — leave it alone
                    raise RuntimeError(f"порт LLM занят профилем {', '.join(ids)} — саммари не сделано")
                if self.busy():
                    raise RuntimeError(f"профиль {', '.join(ids)} сейчас занят работой — саммари не сделано")
                if self.models() != ids:  # the profile changed while we checked — do not stop blindly
                    raise RuntimeError("профиль LLM сменился во время проверки — саммари не сделано")
                log.info("LLM: switching %s -> %s", ids, LLM_MODEL)
                self._script(LLM_STOP_SCRIPT)
            args = LLM_BATCH_ARGS if full_gpu else []
            log.info("LLM: starting %s%s", LLM_START_SCRIPT, "".join(" " + a for a in args))
            # the flag goes up before the start: Whisper waiting for the lock in free_vram_for_whisper sees it right after
            self.full_gpu = bool(args)
            code, text = self._script(LLM_START_SCRIPT, args)
            ids = self.models()
            if code != 0 or not ids or LLM_MODEL not in ids:
                # the script may have started the server even though it returned an error: the flag stays until the model says "no"
                self.full_gpu = bool(args) and (ids is None or LLM_MODEL in ids)
                raise RuntimeError(f"не удалось запустить {LLM_MODEL} (код {code}): {text.strip()[-300:]}")
            log.info("LLM: %s ready", LLM_MODEL)

    @contextlib.contextmanager
    def using(self):
        """The model is in use by us (unload_if_idle will not touch it)."""
        with self._lock:
            self.active += 1
        try:
            yield
        finally:
            with self._lock:
                self.active -= 1

    def chat(self, messages, should_stop=None, progress=None):
        """The model's whole answer (cut off by the limit — LLMTruncated). The stream is read in pieces: stopping the job closes the connection,
        and llama-server stops generating."""
        body = json.dumps(
            {"model": LLM_MODEL, "temperature": 0.3, "max_tokens": LLM_MAX_TOKENS, "stream": True, "messages": messages}
        ).encode("utf-8")
        req = urllib.request.Request(
            LLM_URL + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        parts, finish = [], None
        with self._lock:
            self.active += 1
        try:
            if should_stop and should_stop():
                raise JobStopped()
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as r:
                for raw in r:
                    if should_stop and should_stop():
                        raise JobStopped()
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):  # server error in the middle of the stream
                        err = obj["error"]
                        raise RuntimeError("LLM: " + str(err.get("message") if isinstance(err, dict) else err))
                    try:
                        ch = obj["choices"][0]
                    except (KeyError, IndexError, TypeError):
                        continue
                    finish = ch.get("finish_reason") or finish
                    parts.append((ch.get("delta") or {}).get("content") or "")
                    if (
                        progress and len(parts) % 20 == 0
                    ):  # a stream chunk ~ a token; the answer length is unknown in advance
                        progress(min(0.95, len(parts) / SUMMARY_EXPECTED_TOKENS))
        finally:
            with self._lock:
                self.active -= 1
        text = "".join(parts).strip()
        if finish == "length":
            raise LLMTruncated(text)
        return text

    def unload_if_idle(self):
        """Unload qwen-text (stop-llama.ps1) if it is running and nobody uses it.
        Other profiles (vision, coder) are left alone. True — unloaded."""
        with self._lock:
            if self.active:
                return False
            ids = self.models()
            if _shared(ids):
                self.full_gpu = False  # it sleeps by itself; Whisper fits next to it
                return False
            if not ids or LLM_MODEL not in ids:
                return False
            for _ in range(10):  # the server does not drop a request we aborted instantly
                if not self.busy():
                    break
                time.sleep(0.5)
            else:
                log.info("LLM: %s is busy with another client, not unloading", LLM_MODEL)
                return False
            ids = self.models()  # stop-llama.ps1 stops any profile: make sure it is still ours
            if not ids or LLM_MODEL not in ids:
                return False
            code, _ = self._script(LLM_STOP_SCRIPT)
            log.info("LLM: %s unloaded (code %s)", LLM_MODEL, code)
            if code == 0:
                self.full_gpu = False
            return code == 0

    def _release_shared(self):
        """Stop the shared server if its model sits in VRAM and nobody uses it. A sleeping one holds no VRAM;
        a server that does not say whether it sleeps is left alone. /slots is asked only when it is awake."""
        if self.active:
            return
        try:
            sleeping = self._get("/props").get("is_sleeping")
        except Exception:
            return
        if sleeping is not False:
            return
        if self.busy():
            log.warning("LLM: the shared model is busy with another client, Whisper may run out of VRAM")
            return
        code, _ = self._script(LLM_STOP_SCRIPT)
        log.info("LLM: shared model unloaded before Whisper (code %s)", code)

    def free_vram_for_whisper(self, should_stop=None):
        """Before loading Whisper: the model fully on the GPU (batch summary) leaves it no room —
        unload it; if busy — wait until it is free (up to LLM_TIMEOUT). A shared server is stopped only
        if it is loaded and idle. In the normal mode both models fit and nothing is done here."""
        with self._lock:
            if _shared(self.models()):
                self.full_gpu = False
                self._release_shared()
                return
        deadline, silent_since = time.time() + LLM_TIMEOUT, None
        while True:
            with self._lock:  # ensure() holds the lock while it starts the model: the flag is already correct here
                if not self.full_gpu or self.unload_if_idle():
                    return
                ids = self.models()
                if ids is not None and LLM_MODEL not in ids:
                    self.full_gpu = False  # the model was stopped from outside (or another profile is on the port)
                    return
            silent_since = (silent_since or time.time()) if ids is None else None
            if silent_since and time.time() - silent_since >= LLM_SILENT_SECONDS:  # not loading — there is no process
                self.full_gpu = False
                log.warning("LLM: %s does not answer, assuming it is stopped", LLM_MODEL)
                return
            if should_stop and should_stop():
                raise JobStopped()
            if time.time() > deadline:
                log.warning("LLM: %s is still busy on all-GPU layers, Whisper may run out of VRAM", LLM_MODEL)
                return
            time.sleep(0.5)


llm = TextLLM()
