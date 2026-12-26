"""ffmpeg calls: decode a file or a stream into mono 16 kHz float32 (the format Whisper needs).
Layer: adapter (ffmpeg / PyAV).

Main: load_audio (a file on disk; without ffmpeg — PyAV), ffmpeg_cmd (command line for URL and pipe),
pcm_audio (checks the audio is not empty).
Depends on: app.config (FFMPEG), numpy, faster_whisper.decode_audio.
Easy to break: output parameters (-ac 1 -ar 16000 -f f32le) must match what the transcriber
expects; read FFMPEG as config.FFMPEG, otherwise test patches do not apply.
"""

import subprocess

import numpy as np
from faster_whisper import decode_audio

from app import config


def load_audio(path):
    """Decodes any audio/video file into mono 16 kHz float32. ffmpeg if present; otherwise PyAV."""
    if config.FFMPEG:
        cmd = [
            config.FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg: " + r.stderr.decode("utf-8", "replace").strip()[-500:])
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    return decode_audio(str(path))


# --- ffmpeg: input from a URL or a pipe -> mono 16 kHz float32 in memory
def ffmpeg_cmd(inp, headers=None):
    if not config.FFMPEG:
        raise RuntimeError("Для ссылок нужен ffmpeg (FFMPEG_PATH или PATH)")
    cmd = [config.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if inp.startswith(("http://", "https://")):
        cmd += [
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_on_network_error",
            "1",
            "-reconnect_delay_max",
            "30",
            "-rw_timeout",
            "120000000",
        ]
        if headers:
            cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]
    return cmd + ["-i", inp, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]


def pcm_audio(raw, what):
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    if audio.size < 1600:  # < 0.1 s
        raise RuntimeError(f"Нет звука: {what}")
    return audio
