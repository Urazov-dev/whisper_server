"""Вызовы ffmpeg: декодирование файла или потока в mono 16 kHz float32 (формат, который нужен Whisper).

Главное: load_audio (файл на диске; без ffmpeg — PyAV), _ffmpeg_cmd (командная строка для URL и pipe),
_pcm (проверка, что звук не пустой).
Зависимости: app.config (FFMPEG), numpy, faster_whisper.decode_audio.
Легко сломать: параметры вывода (-ac 1 -ar 16000 -f f32le) должны совпадать с тем, что ждёт
транскрибатор; FFMPEG читать как config.FFMPEG, иначе подмена в тестах не подействует.
"""
import subprocess

import numpy as np
from faster_whisper import decode_audio

from app import config

def load_audio(path):
    """Декодирует любой аудио/видеофайл в mono 16 kHz float32. ffmpeg, если есть; иначе PyAV."""
    if config.FFMPEG:
        cmd = [config.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg: " + r.stderr.decode("utf-8", "replace").strip()[-500:])
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    return decode_audio(str(path))


# --- ffmpeg: вход по URL или из pipe -> mono 16 kHz float32 в памяти
def _ffmpeg_cmd(inp, headers=None):
    if not config.FFMPEG:
        raise RuntimeError("Для ссылок нужен ffmpeg (FFMPEG_PATH или PATH)")
    cmd = [config.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if inp.startswith(("http://", "https://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_on_network_error", "1",
                "-reconnect_delay_max", "30", "-rw_timeout", "120000000"]
        if headers:
            cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]
    return cmd + ["-i", inp, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]


def _pcm(raw, what):
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    if audio.size < 1600:  # < 0.1 с
        raise RuntimeError(f"Нет звука: {what}")
    return audio
