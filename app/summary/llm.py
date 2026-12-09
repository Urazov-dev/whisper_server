"""Клиент локальной текстовой LLM (llama-server, профиль qwen-text).

Настройки LLM_* читаются из окружения при импорте: пакет app нужно импортировать ПОСЛЕ загрузки
whisper.env в whisper_server.py, иначе настройки из whisper.env молча не применятся.
Главное: TextLLM (ensure / chat / using / unload_if_idle / free_vram_for_whisper), LLMTruncated, единственный экземпляр llm.
Зависимости: app.errors (JobStopped), логгер "whisper" (те же обработчики и файл лога).
Легко сломать: обращаться к LLM_* и llm только через модуль (llm_mod.LLM_URL), иначе подмена
в тестах и в whisper_server.py не сработает; прогресс ответа зависит от SUMMARY_EXPECTED_TOKENS.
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

from app.errors import JobStopped

log = logging.getLogger("whisper")

# ---------------- SUMMARY: local text LLM (llama-server, profile qwen-text) ----------------
# Профиль и порядок работы — whisper-summary-profile.md. На порту одновременно один профиль llama-server.
LLM_URL = os.getenv("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-text")
# профили, которые можно остановить ради саммари, если они простаивают
LLM_SWITCHABLE = [m.strip() for m in os.getenv("LLM_SWITCHABLE", "qwen-vision").split(",") if m.strip()]
LLAMA_HOME = os.getenv("LLAMA_HOME", r"C:\Projects\llama")  # llama.cpp folder with scripts\ (user environment variable)
LLM_START_SCRIPT = os.getenv("LLM_START_SCRIPT", os.path.join(LLAMA_HOME, "scripts", "start-text-qwen4.ps1"))
LLM_STOP_SCRIPT = os.getenv("LLM_STOP_SCRIPT", os.path.join(LLAMA_HOME, "scripts", "stop-llama.ps1"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))      # первый запрос после сна + длинный текст
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))  # длина ответа (саммари одной части)
# пачка с саммари (вариант А): Whisper выгружен, модель целиком на GPU — быстрее ~×1,4, но 20,5 ГБ:
# рядом с Whisper не помещается. Аргументы для LLM_START_SCRIPT; пусто — не перезапускать модель.
LLM_BATCH_ARGS = os.getenv("LLM_BATCH_ARGS", "-CpuMoeLayers 0").split()
LLM_SILENT_SECONDS = 30  # сервер молчит дольше — процесса нет (загрузка модели ~10–12 с)
SUMMARY_EXPECTED_TOKENS = 2000  # типичная длина ответа — для полосы прогресса саммари


class LLMTruncated(RuntimeError):
    """Ответ модели оборван (лимит длины или контекста); text — то, что успело прийти."""

    def __init__(self, text):
        super().__init__("ответ модели оборван по лимиту длины")
        self.text = text


class TextLLM:
    """Клиент llama-server: поднять профиль qwen-text, спросить (потоком, с проверкой остановки),
    выгрузить — только если модель сейчас никто не использует (ни мы, ни другие клиенты)."""

    def __init__(self):
        self._lock = threading.RLock()  # запуск/остановка профиля
        self.active = 0                 # наши запросы прямо сейчас
        self.full_gpu = False           # мы запустили модель с LLM_BATCH_ARGS (места для Whisper нет)

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(urllib.request.Request(LLM_URL + path), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self):
        """id моделей на порту или None, если сервер не отвечает."""
        try:
            data = self._get("/v1/models")
        except Exception:
            return None
        return [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]

    def n_ctx(self):
        try:
            for m in self._get("/v1/models").get("data", []):
                if m.get("id") == LLM_MODEL:
                    return int((m.get("meta") or {}).get("n_ctx") or 0) or None
        except Exception:
            pass
        return None

    def busy(self):
        """Кто-то (в т.ч. другой клиент) сейчас обрабатывает запрос."""
        try:
            return any(s.get("is_processing") for s in self._get("/slots"))
        except Exception:
            return True  # занятость неизвестна — считаем занятым: чужой профиль не трогаем

    def _script(self, path, args=()):
        # вывод — во временный файл, не pipe: llama-server наследует хэндлы, и pipe не закроется
        with tempfile.TemporaryFile() as out:
            code = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path,
                                   *args],
                                  stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                  timeout=900).returncode
            out.seek(0)
            raw = out.read()[-2000:]
        try:  # вывод PowerShell в файл — в кодировке консоли (OEM), не UTF-8
            text = raw.decode("oem")
        except (LookupError, UnicodeDecodeError):
            text = raw.decode("utf-8", "replace")
        text = text[-500:]
        return code, text

    def ensure(self, full_gpu=False):
        """Профиль qwen-text готов к запросу; иначе RuntimeError с понятной причиной.
        full_gpu — для саммари пачки: перезапустить модель целиком на GPU, если она простаивает."""
        with self._lock:
            ids = self.models()
            if ids and LLM_MODEL in ids:
                if not full_gpu or self.full_gpu or not LLM_BATCH_ARGS or self.active or self.busy():
                    return  # уже как надо, режим не задан или модель сейчас кому-то отвечает
                log.info("LLM: restarting %s with all layers on GPU", LLM_MODEL)
                self._script(LLM_STOP_SCRIPT)
            elif ids:
                other = [i for i in ids if i not in LLM_SWITCHABLE]
                if other:  # например qwen-coder для Claude Code — не трогаем
                    raise RuntimeError(f"порт LLM занят профилем {', '.join(ids)} — саммари не сделано")
                if self.busy():
                    raise RuntimeError(f"профиль {', '.join(ids)} сейчас занят работой — саммари не сделано")
                if self.models() != ids:  # за время проверки профиль сменился — не останавливаем вслепую
                    raise RuntimeError("профиль LLM сменился во время проверки — саммари не сделано")
                log.info("LLM: switching %s -> %s", ids, LLM_MODEL)
                self._script(LLM_STOP_SCRIPT)
            args = LLM_BATCH_ARGS if full_gpu else []
            log.info("LLM: starting %s%s", LLM_START_SCRIPT, "".join(" " + a for a in args))
            # флаг — до запуска: Whisper, ждущий замок в free_vram_for_whisper, увидит его сразу после
            self.full_gpu = bool(args)
            code, text = self._script(LLM_START_SCRIPT, args)
            ids = self.models()
            if code != 0 or not ids or LLM_MODEL not in ids:
                # скрипт мог поднять сервер, хоть и вернул ошибку: флаг остаётся, пока модель не ответила «нет»
                self.full_gpu = bool(args) and (ids is None or LLM_MODEL in ids)
                raise RuntimeError(f"не удалось запустить {LLM_MODEL} (код {code}): {text.strip()[-300:]}")
            log.info("LLM: %s ready", LLM_MODEL)

    @contextlib.contextmanager
    def using(self):
        """Модель занята нами (unload_if_idle её не тронет)."""
        with self._lock:
            self.active += 1
        try:
            yield
        finally:
            with self._lock:
                self.active -= 1

    def chat(self, messages, should_stop=None, progress=None):
        """Ответ модели целиком (оборван по лимиту — LLMTruncated). Поток читается по кусочкам: остановка задачи обрывает соединение,
        и llama-server прекращает генерацию."""
        body = json.dumps({"model": LLM_MODEL, "temperature": 0.3, "max_tokens": LLM_MAX_TOKENS,
                           "stream": True, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(LLM_URL + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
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
                    if isinstance(obj, dict) and obj.get("error"):  # ошибка сервера посреди потока
                        err = obj["error"]
                        raise RuntimeError("LLM: " + str(err.get("message") if isinstance(err, dict) else err))
                    try:
                        ch = obj["choices"][0]
                    except (KeyError, IndexError, TypeError):
                        continue
                    finish = ch.get("finish_reason") or finish
                    parts.append((ch.get("delta") or {}).get("content") or "")
                    if progress and len(parts) % 20 == 0:  # кусок потока ~ токен; длина ответа заранее неизвестна
                        progress(min(0.95, len(parts) / SUMMARY_EXPECTED_TOKENS))
        finally:
            with self._lock:
                self.active -= 1
        text = "".join(parts).strip()
        if finish == "length":
            raise LLMTruncated(text)
        return text

    def unload_if_idle(self):
        """Выгрузить qwen-text (stop-llama.ps1), если он запущен и его никто не использует.
        Чужие профили (vision, coder) не трогаем. True — выгрузили."""
        with self._lock:
            if self.active:
                return False
            ids = self.models()
            if not ids or LLM_MODEL not in ids:
                return False
            for _ in range(10):  # оборванный нами запрос сервер снимает не мгновенно
                if not self.busy():
                    break
                time.sleep(0.5)
            else:
                log.info("LLM: %s is busy with another client, not unloading", LLM_MODEL)
                return False
            ids = self.models()  # stop-llama.ps1 гасит любой профиль: убедиться, что это всё ещё наш
            if not ids or LLM_MODEL not in ids:
                return False
            code, _ = self._script(LLM_STOP_SCRIPT)
            log.info("LLM: %s unloaded (code %s)", LLM_MODEL, code)
            if code == 0:
                self.full_gpu = False
            return code == 0

    def free_vram_for_whisper(self, should_stop=None):
        """Перед загрузкой Whisper: модель целиком на GPU (саммари пачки) не оставит ему места —
        выгрузить её; занята — ждать, пока освободится (до LLM_TIMEOUT). В обычном режиме обе
        модели помещаются, и здесь ничего не делается."""
        deadline, silent_since = time.time() + LLM_TIMEOUT, None
        while True:
            with self._lock:  # ensure() держит замок, пока запускает модель: флаг здесь уже верный
                if not self.full_gpu or self.unload_if_idle():
                    return
                ids = self.models()
                if ids is not None and LLM_MODEL not in ids:
                    self.full_gpu = False  # модель остановили снаружи (или на порту другой профиль)
                    return
            silent_since = (silent_since or time.time()) if ids is None else None
            if silent_since and time.time() - silent_since >= LLM_SILENT_SECONDS:  # не грузится — процесса нет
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
