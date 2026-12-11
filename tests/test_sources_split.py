"""Edge cases of the split of app/sources/common.py into link_items (pure rules) and download (adapter).
Offline: requests.get, yt_dlp.YoutubeDL and download.decode_url are replaced with fakes; no process is started.
Existing tests cover the kill/stop behaviour of decode_url; this file covers the wiring between the modules."""
import ast
import yt_dlp
from pathlib import Path

import pytest
import requests

from app.sources import cloud, download, youtube


REPO = Path(__file__).resolve().parent.parent


SOURCES = REPO / "app" / "sources"


def _imports(path):
    """(module names, (module, name) pairs) from every import statement in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods, pairs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            pairs.update((node.module or "", a.name) for a in node.names)
    return mods, pairs


class _FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self.ok = status < 400
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


FORBIDDEN_IN_SERVICE = {"subprocess", "os", "threading", "requests", "urllib", "socket", "http", "shutil",
                        "tempfile", "time", "yt_dlp", "faster_whisper", "numpy"}


def test_yadisk_audio_calls_patched_download_decode_url(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "get", lambda url, params=None, timeout=None:
                        _FakeResp(200, {"href": "https://dl.example.invalid/f.mp3"}))
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append((url, headers)) or "PCM")
    item = {"public_key": "https://disk.yandex.ru/d/KEY", "path": "/Папка/Лекция 1.mp3"}
    assert cloud.yadisk_audio(item) == "PCM"
    assert len(calls) == 1
    url, headers = calls[0]
    assert url == "https://dl.example.invalid/f.mp3"
    assert headers == {"User-Agent": cloud.BROWSER_UA}


def test_gdrive_audio_audio_mime_goes_straight_to_download_decode_url(monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: ("https://dl.example.invalid/g", "x.mp3", {"Cookie": "a=b"}))
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append((url, headers)) or "PCM")
    monkeypatch.setattr(youtube, "decode_ytdlp_pipe", lambda *a, **k: pytest.fail("pipe must not run for audio"))
    assert cloud.gdrive_audio({"id": "f1", "mime": "audio/mpeg", "url": "u"}) == "PCM"
    assert calls == [("https://dl.example.invalid/g", {"Cookie": "a=b"})]


def test_gdrive_video_pipe_failure_falls_back_to_download_decode_url(monkeypatch):
    calls = []

    def pipe_fails(*a, **k):
        raise RuntimeError("no audio-only stream")
    monkeypatch.setattr(youtube, "decode_ytdlp_pipe", pipe_fails)
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: ("https://dl.example.invalid/v", "v.mp4", {}))
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append(url) or "PCM")
    assert cloud.gdrive_audio({"id": "f2", "mime": "video/mp4", "url": "u"}) == "PCM"
    assert calls == ["https://dl.example.invalid/v"]


def test_youtube_direct_fallback_calls_patched_download_decode_url(monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            # only the audio format has a URL, the video one has acodec none
            return {"requested_formats": [
                {"acodec": "none", "url": "https://video.invalid/v"},
                {"acodec": "opus", "url": "https://audio.invalid/a", "http_headers": {"X": "1"}}]}
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    calls = []
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append((url, headers)) or "PCM")
    assert youtube.decode_ytdlp_direct("https://www.youtube.com/watch?v=abc", "bestaudio") == "PCM"
    assert calls == [("https://audio.invalid/a", {"X": "1"})]
    assert seen["opts"]["noplaylist"] is True


def test_youtube_direct_without_url_raises_before_download(monkeypatch):
    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            return {"url": None}
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(download, "decode_url", lambda *a, **k: pytest.fail("must not decode"))
    with pytest.raises(RuntimeError, match="не вернул URL"):
        youtube.decode_ytdlp_direct("https://www.youtube.com/watch?v=abc", "bestaudio")


def test_link_items_has_no_io_or_adapter_imports():
    mods, _ = _imports(SOURCES / "link_items.py")
    bad = sorted(m for m in mods if m.split(".")[0] in FORBIDDEN_IN_SERVICE)
    assert bad == []


def test_link_items_does_not_import_jobs_or_sources_adapters():
    mods, _ = _imports(SOURCES / "link_items.py")
    bad = sorted(m for m in mods if m.startswith(("app.jobs", "app.sources.download", "app.sources.cloud",
                                                  "app.sources.youtube")))
    assert bad == []


def test_download_does_not_import_cloud_or_youtube_no_cycle():
    mods, pairs = _imports(SOURCES / "download.py")
    assert not any(m.startswith(("app.sources.cloud", "app.sources.youtube")) for m in mods)
    assert ("app.sources", "cloud") not in pairs and ("app.sources", "youtube") not in pairs
