"""app/transcription/audio.py: the ffmpeg command line and PCM conversion."""

import numpy as np
import pytest

from app import config
from app.transcription import audio


def test_ffmpeg_cmd_without_ffmpeg_raises(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "")
    with pytest.raises(RuntimeError):
        audio.ffmpeg_cmd("https://example.invalid/a.mp3")


def test_ffmpeg_cmd_puts_url_last_before_output_and_adds_headers(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    url = "https://example.invalid/%D0%A2%D0%B5%D1%81%D1%82.mp3?x=1&y=2"
    cmd = audio.ffmpeg_cmd(url, {"Referer": "https://example.invalid/"})
    assert cmd[cmd.index("-i") + 1] == url
    assert cmd[-1] == "-" and "f32le" in cmd
    assert "-headers" in cmd


def test_ffmpeg_cmd_local_path_has_no_reconnect_options(monkeypatch):
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    cmd = audio.ffmpeg_cmd(r"D:\Storage\Whisper\Дата\file name.wav", {"A": "b"})
    assert "-reconnect" not in cmd and "-headers" not in cmd


def test_pcm_audio_empty_and_short_input_raise():
    with pytest.raises(RuntimeError, match="Нет звука"):
        audio.pcm_audio(b"", "empty")
    with pytest.raises(RuntimeError):
        audio.pcm_audio(np.zeros(1599, dtype=np.float32).tobytes(), "short")


def test_pcm_audio_exact_threshold_returns_writable_float32_copy():
    raw = np.ones(1600, dtype=np.float32).tobytes()
    out = audio.pcm_audio(raw, "ok")
    assert out.dtype == np.float32 and out.size == 1600
    assert out.flags.writeable
