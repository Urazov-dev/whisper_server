"""YouTube block ("Sign in to confirm you're not a bot"): yt_call with cookies, a deferred queue,
POST /v1/cookies, restore after a restart, playlists with resume, the page.

Offline: yt-dlp, ffmpeg (subprocess.Popen), network and Whisper are replaced. COOKIES_FILE, STATE_FILE and
the job queue are in a temp folder; the global JOB_QUEUE is replaced with an own one, otherwise the conftest
background worker would run the tests' jobs. _yt_blocked_until is reset before each test."""
import asyncio
import base64
import hashlib
import importlib
import io
import json
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yt_dlp
from app import config
from app.jobs import runners, url_job
from app.jobs import store
import tempfile
from app.transcription import transcribe as transcribe_mod
from app.sources import youtube as src_youtube

REPO = Path(__file__).resolve().parent.parent

_WS = importlib.import_module("whisper_server")
ORIG_RUN_URL = url_job.run_url_job  # before the conftest fixtures: the real URL job handler
YtBlocked = _WS.YtBlocked

BOT_MSG = "ERROR: [youtube] abc123: Sign in to confirm you're not a bot. Use --cookies-from-browser"
COOKIE_LINE_MARK = "# Netscape HTTP Cookie File"


# ---------------------------------------------------------------- fixtures and helpers

@pytest.fixture(scope="session")
def _ws_module():
    return _WS


@pytest.fixture(autouse=True)
def _isolate(_ws_module, monkeypatch, tmp_path):
    ws = _ws_module
    monkeypatch.setattr(config, "COOKIES_FILE", str(tmp_path / "cookies.txt"))
    monkeypatch.setattr(config, "STATE_FILE", str(tmp_path / "jobs_state.json"))
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(store, "JOB_QUEUE", queue.Queue())
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [60.0, 120.0])
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", 0.0)
    monkeypatch.setattr(config, "FFMPEG", "ffmpeg")
    yield


def youtube_job(jid="yt1", status="queued", **kw):
    base = {
        "id": jid, "path": "https://www.youtube.com/watch?v=abc123", "kind": "url",
        "status": status, "progress": 0, "model": "large-v3", "language": "ru", "task": "transcribe",
        "prompt": None, "prompt_source": None, "hotwords": None, "hotwords_source": None,
        "vad_filter": True, "formats": ["md"], "output_dir": None, "overwrite": False, "outputs": [],
        "duration": None, "error": None, "created": "2026-12-01T10:00:00", "started": None,
        "finished": None, "source": "url", "batched": False, "resumed": 0, "title": None,
        "stage": "", "items_total": None, "items_done": 0, "errors": [],
    }
    base.update(kw)
    return base


def put_job(ws, job):
    with ws.JOBS_LOCK:
        ws.JOBS[job["id"]] = job
    return job


def call(ws, method, path, body=None, client=("127.0.0.1", 5555), headers=()):
    """A request straight to the ASGI app (httpx is not installed, TestClient is unavailable)."""
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = [(b"host", b"testserver"), (b"content-length", str(len(raw)).encode())]
    if body is not None:
        hdrs.append((b"content-type", b"application/json"))
    hdrs += [(k.lower().encode("latin-1"), v.encode("utf-8")) for k, v in headers]
    path, _, query = path.partition("?")
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": query.encode("ascii"), "headers": hdrs, "client": client,
             "server": ("testserver", 80)}
    pending = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    resp = {"status": None, "body": b""}

    async def send(msg):
        if msg["type"] == "http.response.start":
            resp["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            resp["body"] += msg.get("body", b"")

    asyncio.run(ws.app(scope, receive, send))
    try:
        resp["json"] = json.loads(resp["body"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        resp["json"] = None
    return resp


ORIGIN = "chrome-extension://" + "piofoippdcapfejdhdenldhoocpifhka"


def post_cookies(ws, cookies, origin=ORIGIN, client=("127.0.0.1", 5555)):
    headers = [("origin", origin)] if origin is not None else []
    return call(ws, "POST", "/v1/cookies", {"cookies": cookies}, client=client, headers=headers)


def ck(domain=".youtube.com", name="LOGIN_INFO", value="v1", **kw):
    d = {"domain": domain, "name": name, "value": value}
    d.update(kw)
    return d


def run_worker(ws, *ids):
    """Run the worker on its own queue until it takes all ids and finishes the last one.
    A dummy marker is taken after all jobs, so its disappearance = the jobs are finished."""
    q = queue.Queue()
    for i in ids:
        q.put(i)
    q.put("__end__")
    t = threading.Thread(target=ws.job_worker, args=(q,), daemon=True)
    t.start()
    end = time.time() + 10
    while not q.empty():
        assert time.time() < end, "worker did not drain its queue"
        time.sleep(0.005)
    time.sleep(0.02)  # the last job may still be running finally (the queue is already empty)


def wait_until(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


class FakeProc:
    def __init__(self, stdout=b"", stderr=b"", rc=0):
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.returncode = rc

    def communicate(self, timeout=None):
        return self.stdout.getvalue(), self.stderr.getvalue()

    def wait(self, timeout=None):
        return self.returncode


PCM = np.zeros(16000, dtype=np.float32).tobytes()


# ---------------------------------------------------------------- pure functions

def test_err_text_strips_all_color_codes(ws):
    raw = "\x1b[0;31mERROR\x1b[0m: \x1b[1;33mвидео\x1b[0m недоступно"
    assert ws.err_text(RuntimeError(raw)) == "ERROR: видео недоступно"


def test_err_text_keeps_plain_and_empty_text(ws):
    assert ws.err_text(RuntimeError("")) == ""
    long = "я" * 5000
    assert ws.err_text(RuntimeError(long)) == long


def test_yt_blocked_messages_depend_on_cookies(ws):
    no = YtBlocked(True)
    yes = YtBlocked(False)
    assert no.need_cookies is True and yes.need_cookies is False
    assert "не подключены" in str(no)
    assert "не помогли" in str(yes) and "войдите в YouTube заново" in str(yes)
    assert isinstance(no, RuntimeError)


@pytest.mark.parametrize("msg", [
    BOT_MSG,
    "Sign in to confirm you\u2019re not a bot",          # typographic apostrophe
    "SIGN IN TO CONFIRM YOU'RE NOT A BOT",               # case
    "confirm you\nre not a bot",                         # a line break inside the phrase
])
def test_is_bot_check_recognises_variants(ws, msg):
    assert ws.is_bot_check(RuntimeError(msg)) is True


@pytest.mark.parametrize("msg", [
    "Sign in to confirm your age",
    "Video unavailable",
    "not a bot",
    "confirm you're not a robot",
    "",
])
def test_is_bot_check_rejects_other_errors(ws, msg):
    assert ws.is_bot_check(RuntimeError(msg)) is False


def test_is_bot_check_sees_through_ansi_codes(ws):
    # yt-dlp colour codes inside the phrase must not hide the block (is_bot_check strips them)
    assert ws.is_bot_check(RuntimeError("ERROR: Sign in to confirm you[1;31m're not a bot")) is True


def test_pipe_bot_check_with_ansi_inside_phrase_is_block(ws, monkeypatch):
    _pipe(ws, monkeypatch, ydl_rc=1,
          ydl_err="ERROR: Sign in to confirm you[1;31m're not a bot".encode("utf-8"))
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    assert ws.is_bot_check(ei.value)
    assert "" not in str(ei.value)


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=abc",
    "https://youtube.com/watch?v=abc&t=10",
    "http://m.youtube.com/playlist?list=PL1",
    "https://youtu.be/abc123?si=x",
    "https://www.youtube-nocookie.com/embed/abc",
    "HTTPS://WWW.YOUTUBE.COM/watch?v=ABC",
    "https://www.youtube.com:443/watch?v=abc",
    "https://www.youtube.com/watch?v=%D0%BB%D0%B5%D0%BA%D1%86%D0%B8%D1%8F",
    "https://www.youtube.com/results?search_query=лекция",
])
def test_youtube_re_matches_youtube_urls(ws, url):
    assert src_youtube.YOUTUBE_RE.match(url)


@pytest.mark.parametrize("url", [
    "https://notyoutube.com/watch",
    "https://youtube.com.evil.com/watch",
    "https://evil.com/?u=https://youtube.com/",
    "https://youtube.com@evil.com/x",
    "https://evil.com/youtube.com",
    "ftp://youtube.com/x",
    "https://vk.com/video1",
    "https://example.com/course",
    " https://www.youtube.com/watch?v=abc",  # a space before the address: not YouTube (the line is not trimmed)
])
def test_youtube_re_rejects_other_hosts(ws, url):
    assert not src_youtube.YOUTUBE_RE.match(url)


def test_has_cookies_requires_existing_regular_file(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "COOKIES_FILE", "")
    assert ws.has_cookies() is False
    monkeypatch.setattr(config, "COOKIES_FILE", str(tmp_path / "none.txt"))
    assert ws.has_cookies() is False
    monkeypatch.setattr(config, "COOKIES_FILE", str(tmp_path))  # a folder is not a cookies file
    assert ws.has_cookies() is False
    f = tmp_path / "c.txt"
    f.write_text("x", encoding="utf-8")
    monkeypatch.setattr(config, "COOKIES_FILE", str(f))
    assert ws.has_cookies() is True


def test_extension_id_matches_manifest_key(ws):
    manifest = json.loads((REPO / "chrome-extension" / "manifest.json").read_text(encoding="utf-8"))
    der = base64.b64decode(manifest["key"])
    digest = hashlib.sha256(der).hexdigest()[:32]
    derived = "".join(chr(ord("a") + int(c, 16)) for c in digest)
    assert derived == config.EXTENSION_ID


# ---------------------------------------------------------------- yt_call

def _write_cookies(ws, text="# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tLOGIN_INFO\tzz\n"):
    Path(config.COOKIES_FILE).write_text(text, encoding="utf-8")


def test_yt_call_non_youtube_never_uses_cookies(ws, monkeypatch):
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError(BOT_MSG)

    with pytest.raises(RuntimeError) as ei:
        ws.yt_call("https://vk.com/video1", fn)
    assert seen == [None]
    assert not isinstance(ei.value, YtBlocked)


def time_future():
    return time.time() + 1800


def test_yt_call_success_without_cookies_does_not_touch_file(ws):
    _write_cookies(ws)
    seen = []
    assert ws.yt_call("https://youtu.be/abc", lambda c: seen.append(c) or "ok") == "ok"
    assert seen == [None]
    assert src_youtube._yt_blocked_until == 0.0


def test_yt_call_block_without_cookies_file_raises_need_cookies(ws):
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert ei.value.need_cookies is True
    assert seen == [None]  # one attempt, no retries
    assert src_youtube._yt_blocked_until == 0.0  # the "cookies first" window is not opened without cookies


def test_yt_call_block_retries_with_temp_copy_not_original(ws):
    _write_cookies(ws, "# Netscape HTTP Cookie File\nORIGINAL\n")
    seen = []

    def fn(cookies):
        seen.append(cookies)
        if cookies is None:
            raise RuntimeError(BOT_MSG)
        # yt-dlp rewrites the cookies file on exit: write to the given path
        Path(cookies).write_text("CHANGED BY YTDLP\n", encoding="utf-8")
        return "video"

    assert ws.yt_call("https://www.youtube.com/watch?v=abc", fn) == "video"
    assert seen[0] is None and seen[1] != config.COOKIES_FILE
    assert Path(config.COOKIES_FILE).read_text(encoding="utf-8") == "# Netscape HTTP Cookie File\nORIGINAL\n"
    assert not Path(seen[1]).exists()  # the temp copy is deleted
    assert src_youtube._yt_blocked_until > time.time() + 1700  # a 30-minute window after a block


def test_yt_call_temp_copy_has_same_content_as_cookies(ws):
    text = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSAPISID\tкириллица\n"
    _write_cookies(ws, text)
    got = {}

    def fn(cookies):
        if cookies is None:
            raise RuntimeError(BOT_MSG)
        got["text"] = Path(cookies).read_text(encoding="utf-8")
        return 1

    ws.yt_call("https://youtu.be/abc", fn)
    assert got["text"] == text


def test_yt_call_cookie_retry_bot_check_raises_cookies_not_helping(ws):
    _write_cookies(ws)
    created = []
    real_mkstemp = tempfile.mkstemp

    def spy(*a, **kw):
        fd, p = real_mkstemp(*a, **kw)
        created.append(p)
        return fd, p

    def fn(cookies):
        if cookies is None:
            raise RuntimeError(BOT_MSG)
        raise RuntimeError(BOT_MSG)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tempfile, "mkstemp", spy)
        with pytest.raises(YtBlocked) as ei:
            ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert ei.value.need_cookies is False
    assert created and not Path(created[0]).exists()  # the temp file is removed after an error too


def test_yt_call_non_bot_error_with_cookies_is_not_converted(ws):
    _write_cookies(ws)

    def fn(cookies):
        if cookies is None:
            raise RuntimeError(BOT_MSG)
        raise RuntimeError("HTTP Error 403: Forbidden")

    with pytest.raises(RuntimeError) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert not isinstance(ei.value, YtBlocked)
    assert "403" in str(ei.value)


def test_yt_call_non_bot_error_on_first_try_skips_cookies(ws):
    _write_cookies(ws)
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError("Video unavailable")

    with pytest.raises(RuntimeError, match="Video unavailable"):
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None]


def test_yt_call_no_direct_retry_loop_on_bot_check(ws):
    """Bot check — exactly one attempt without cookies and one with them (no endless retries)."""
    _write_cookies(ws)
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked):
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert len(seen) == 2 and seen[0] is None and seen[1] is not None


def test_yt_call_blocked_window_tries_cookies_first(ws, monkeypatch):
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())
    seen = []

    def fn(cookies):
        seen.append(cookies)
        return "ok"

    assert ws.yt_call("https://www.youtube.com/watch?v=abc", fn) == "ok"
    assert len(seen) == 1 and seen[0] is not None and seen[0] != config.COOKIES_FILE


def test_yt_call_expired_window_goes_without_cookies_first(ws, monkeypatch):
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time.time() - 1)
    seen = []

    def fn(cookies):
        seen.append(cookies)
        return "ok"

    ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None]


def test_yt_call_blocked_window_without_cookies_file_uses_plain_call(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None] and ei.value.need_cookies is True


def test_yt_call_blocked_window_bot_with_cookies_is_not_helping(ws, monkeypatch):
    """In the "cookies first" window a block means at once: cookies did not help (no retry without them)."""
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())

    def fn(cookies):
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert ei.value.need_cookies is False


def test_yt_call_with_cookies_present_but_unreadable_copy_fails_cleanly(ws, monkeypatch):
    _write_cookies(ws)

    def fn(cookies):
        raise RuntimeError(BOT_MSG)

    def broken_copy(src, dst):
        raise PermissionError("cookies locked by Chrome")

    monkeypatch.setattr(shutil, "copyfile", broken_copy)
    with pytest.raises(PermissionError):  # not YtBlocked: this is not a block but a file error
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)


# ---------------------------------------------------------------- decode_ytdlp / ytdlp_list

def test_decode_ytdlp_no_direct_fallback_on_bot_check(ws, monkeypatch):
    calls = {"pipe": [], "direct": []}

    def pipe(url, fmt, cookies=None):
        calls["pipe"].append(cookies)
        raise RuntimeError("yt-dlp: Sign in to confirm you're not a bot")

    def direct(url, fmt, cookies=None):
        calls["direct"].append(cookies)
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", direct)
    with pytest.raises(YtBlocked):
        ws.decode_ytdlp("https://www.youtube.com/watch?v=abc")
    assert calls["direct"] == []
    assert calls["pipe"] == [None]  # no cookies in the file — one attempt


def test_decode_ytdlp_non_bot_pipe_error_still_falls_back_to_direct(ws, monkeypatch):
    def pipe(url, fmt, cookies=None):
        raise RuntimeError("yt-dlp/ffmpeg: broken pipe")

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda url, fmt, cookies=None: "direct-audio")
    assert ws.decode_ytdlp("https://www.youtube.com/watch?v=abc") == "direct-audio"


def test_decode_ytdlp_direct_failure_with_bot_text_becomes_block(ws, monkeypatch):
    def pipe(url, fmt, cookies=None):
        raise RuntimeError("yt-dlp/ffmpeg: network reset")

    def direct(url, fmt, cookies=None):
        raise RuntimeError("ERROR: Sign in to confirm you're not a bot")

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", direct)
    with pytest.raises(YtBlocked):
        ws.decode_ytdlp("https://www.youtube.com/watch?v=abc")


def test_decode_ytdlp_block_then_cookies_pipe_gets_cookie_copy(ws, monkeypatch):
    _write_cookies(ws)
    seen = []

    def pipe(url, fmt, cookies=None):
        seen.append(cookies)
        if cookies is None:
            raise RuntimeError(f"yt-dlp: {BOT_MSG.split(': ', 2)[-1]}")
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    out = ws.decode_ytdlp("https://www.youtube.com/watch?v=abc")
    assert out.size == 16000
    assert seen[0] is None and seen[1] not in (None, config.COOKIES_FILE)


def test_decode_ytdlp_direct_passes_cookiefile_option(ws, monkeypatch):
    opts_seen = []

    class FakeYDL:
        def __init__(self, opts):
            opts_seen.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            raise RuntimeError("stop after options")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(RuntimeError, match="stop after options"):
        src_youtube.decode_ytdlp_direct("https://youtu.be/abc", "bestaudio", cookies="C:\\Temp\\x y.txt")
    with pytest.raises(RuntimeError):
        src_youtube.decode_ytdlp_direct("https://youtu.be/abc", "bestaudio")
    assert opts_seen[0]["cookiefile"] == "C:\\Temp\\x y.txt"
    assert "cookiefile" not in opts_seen[1]


def _fake_ydl(monkeypatch, handler):
    """handler(url, opts) -> info or an exception; returns the list of created opts."""
    made = []

    class FakeYDL:
        def __init__(self, opts):
            made.append(opts)
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return handler(url, self.opts)

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    return made


def test_ytdlp_list_retries_with_cookie_copy_after_block(ws, monkeypatch):
    _write_cookies(ws)

    def handler(url, opts):
        if "cookiefile" not in opts:
            raise yt_dlp.utils.DownloadError(BOT_MSG)
        return {"_type": "video", "title": "Лекция 1", "id": "x", "webpage_url": url}

    made = _fake_ydl(monkeypatch, handler)
    title, items = src_youtube.ytdlp_list("https://www.youtube.com/watch?v=abc")
    assert title is None
    assert items[0]["rel"] == "Лекция 1"
    assert len(made) == 2 and made[1]["cookiefile"] != config.COOKIES_FILE


def test_ytdlp_list_block_without_cookies_is_need_cookies(ws, monkeypatch):
    def handler(url, opts):
        raise yt_dlp.utils.DownloadError(BOT_MSG)

    made = _fake_ydl(monkeypatch, handler)
    with pytest.raises(YtBlocked) as ei:
        src_youtube.ytdlp_list("https://www.youtube.com/playlist?list=PL1")
    assert ei.value.need_cookies is True and len(made) == 1


def test_ytdlp_list_nested_bot_check_inside_playlist_walk(ws, monkeypatch):
    """A block while expanding a nested playlist also leads to YtBlocked, not to an abort."""
    _write_cookies(ws)

    def handler(url, opts):
        if url == "https://www.youtube.com/playlist?list=PL1":
            return {"_type": "playlist", "title": "Курс", "entries": [
                {"_type": "url", "ie_key": "YoutubeTab", "url": "https://www.youtube.com/@x/videos",
                 "title": "Раздел"}]}
        raise yt_dlp.utils.DownloadError(BOT_MSG)

    _fake_ydl(monkeypatch, handler)
    with pytest.raises(YtBlocked) as ei:
        src_youtube.ytdlp_list("https://www.youtube.com/playlist?list=PL1")
    assert ei.value.need_cookies is False


# ---------------------------------------------------------------- decode_ytdlp_pipe (stderr)

def _pipe(ws, monkeypatch, ydl_rc=0, ydl_err=b"", ff_rc=0, ff_err=b"", out=PCM):
    calls = []
    procs = [FakeProc(stdout=b"", stderr=ydl_err, rc=ydl_rc),
             FakeProc(stdout=out, stderr=ff_err, rc=ff_rc)]

    def fake_popen(argv, **kw):
        calls.append(argv)
        return procs.pop(0)

    monkeypatch.setattr(src_youtube.subprocess, "Popen", fake_popen)
    return calls


def test_pipe_long_stderr_is_cut_to_last_500_chars(ws, monkeypatch):
    err = ("A" * 700 + "TAIL-" + "B" * 500).encode("utf-8")
    _pipe(ws, monkeypatch, ydl_rc=1, ydl_err=err)
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    msg = str(ei.value)
    assert msg == "yt-dlp/ffmpeg: " + err.decode()[-500:]
    assert len(msg) == len("yt-dlp/ffmpeg: ") + 500


def test_pipe_bot_check_past_500_chars_is_still_detected(ws, monkeypatch):
    err = ("W" * 1500 + "\n" + BOT_MSG + "\n" + "x" * 900).encode("utf-8")
    _pipe(ws, monkeypatch, ydl_rc=1, ydl_err=err)
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    assert ws.is_bot_check(ei.value)
    assert "W" not in str(ei.value)  # the error text — only the block marker


def test_pipe_error_uses_ffmpeg_stderr_when_ytdlp_silent(ws, monkeypatch):
    _pipe(ws, monkeypatch, ydl_rc=0, ydl_err=b"", ff_rc=1, ff_err=b"Invalid data found")
    with pytest.raises(RuntimeError, match="Invalid data found"):
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")


def test_pipe_adds_cookies_argument_only_when_given(ws, monkeypatch):
    url = "https://www.youtube.com/watch?v=%D0%BB%D0%B5%D0%BA%D1%86%D0%B8%D1%8F&list=PL 1"
    calls = _pipe(ws, monkeypatch)
    assert src_youtube.decode_ytdlp_pipe(url, "bestaudio").size == 16000
    assert "--cookies" not in calls[0] and calls[0][-1] == url
    calls = _pipe(ws, monkeypatch)
    src_youtube.decode_ytdlp_pipe(url, "bestaudio", cookies="C:\\Temp\\copy file.txt")
    i = calls[0].index("--cookies")
    assert calls[0][i + 1] == "C:\\Temp\\copy file.txt" and calls[0][-1] == url


def test_pipe_empty_audio_is_error_not_block(ws, monkeypatch):
    _pipe(ws, monkeypatch, out=b"\x00" * 40)  # 10 samples
    with pytest.raises(RuntimeError, match="Нет звука"):
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")


# ---------------------------------------------------------------- queue: worker

def _block_run(exc_factory, calls=None):
    def run(job):
        if calls is not None:
            calls.append(job["id"])
        raise exc_factory()
    return run


def test_worker_block_without_cookies_requeues_with_delay(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job(ws, youtube_job("b1"))
    before = time.time()
    run_worker(ws, "b1")
    j = ws.JOBS["b1"]
    assert j["status"] == "queued"
    assert before + 60 - 1 <= j["retry_at"] <= time.time() + 60 + 1
    assert j["block_retries"] == 1 and j["need_cookies"] is True
    assert re.search(r"повтор в \d\d:\d\d$", j["stage"])
    assert "не подключены" in j["stage"]
    assert "finished" not in j or j.get("finished") is None


def test_worker_second_block_uses_next_delay(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(False)))
    put_job(ws, youtube_job("b2", block_retries=1))
    before = time.time()
    run_worker(ws, "b2")
    j = ws.JOBS["b2"]
    assert j["block_retries"] == 2 and j["status"] == "queued"
    assert before + 120 - 1 <= j["retry_at"] <= time.time() + 120 + 1
    assert j["need_cookies"] is False and "не помогли" in j["stage"]


def test_worker_exhausted_delays_become_error_with_text(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(False)))
    put_job(ws, youtube_job("b3", block_retries=2))  # two pauses have already passed
    run_worker(ws, "b3")
    j = ws.JOBS["b3"]
    assert j["status"] == "error"
    assert j["error"] == str(YtBlocked(False))
    assert j.get("retry_at") is None and j["stage"] == ""
    assert j["finished"]


def test_worker_empty_delays_error_immediately(ws, monkeypatch):
    monkeypatch.setattr(config, "YT_BLOCK_DELAYS", [])
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job(ws, youtube_job("b4"))
    run_worker(ws, "b4")
    assert ws.JOBS["b4"]["status"] == "error"
    assert ws.JOBS["b4"]["error"] == str(YtBlocked(True))


def test_worker_block_with_stop_requested_becomes_stopped(ws, monkeypatch):
    def run(job):
        job["stop_requested"] = True  # "Stop" was pressed during the block
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("b5"))
    run_worker(ws, "b5")
    j = ws.JOBS["b5"]
    assert j["status"] == "stopped" and j.get("retry_at") is None and j["stage"] == ""


def test_worker_block_with_stop_on_exhausted_is_stopped_not_error(ws, monkeypatch):
    def run(job):
        job["stop_requested"] = True
        raise YtBlocked(False)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("b6", block_retries=2))
    run_worker(ws, "b6")
    assert ws.JOBS["b6"]["status"] == "stopped"


def test_worker_generic_error_text_is_ansi_stripped(ws, monkeypatch):
    def run(job):
        raise RuntimeError("\x1b[0;31mERROR\x1b[0m: Video unavailable")

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("e1"))
    run_worker(ws, "e1")
    j = ws.JOBS["e1"]
    assert j["status"] == "error" and j["error"] == "ERROR: Video unavailable"


def test_worker_skips_queued_job_with_future_retry(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    put_job(ws, youtube_job("w1", retry_at=time.time() + 600, block_retries=1, stage="x"))
    run_worker(ws, "w1")
    assert calls == []
    j = ws.JOBS["w1"]
    assert j["status"] == "queued" and j["retry_at"] > time.time() and j["stage"] == "x"


def test_worker_runs_job_whose_retry_is_due_and_clears_retry_at(ws, monkeypatch):
    calls = []

    def run(job):
        calls.append(job.get("retry_at"))
        job.update(status="done", progress=100)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("w2", retry_at=time.time() - 5, block_retries=1))
    run_worker(ws, "w2")
    assert calls == [None]
    assert ws.JOBS["w2"]["status"] == "done" and "retry_at" not in ws.JOBS["w2"]


def test_worker_ignores_deleted_waiting_job(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    run_worker(ws, "ghost")  # an id without a record: skipped without an exception
    assert calls == []


# ---------------------------------------------------------------- release / retry_loop

def test_release_blocked_only_due_predicate_and_queued_waiting(ws):
    put_job(ws, youtube_job("r1", retry_at=time.time() - 1, need_cookies=True))
    put_job(ws, youtube_job("r2", retry_at=time.time() + 900, need_cookies=True))
    put_job(ws, youtube_job("r3", status="stopped", retry_at=time.time() - 1))
    put_job(ws, youtube_job("r4"))  # a plain queue — left alone
    released = ws.release_blocked(lambda j: j["retry_at"] <= time.time())
    assert released == ["r1"]
    assert "retry_at" not in ws.JOBS["r1"] and ws.JOBS["r1"]["stage"] == ""
    assert ws.JOBS["r2"].get("retry_at")
    assert ws.JOBS["r3"].get("retry_at") and ws.JOBS["r3"]["status"] == "stopped"
    assert store.JOB_QUEUE.get_nowait() == "r1" and store.JOB_QUEUE.empty()


def test_release_blocked_twice_does_not_duplicate_queue_entries(ws):
    put_job(ws, youtube_job("r5", retry_at=time.time() - 1))
    assert ws.release_blocked(lambda j: True) == ["r5"]
    assert ws.release_blocked(lambda j: True) == []
    assert store.JOB_QUEUE.qsize() == 1


def test_release_blocked_by_cookies_only_need_cookies_jobs(ws):
    put_job(ws, youtube_job("c1", retry_at=time.time() + 900, need_cookies=True))
    put_job(ws, youtube_job("c2", retry_at=time.time() + 900, need_cookies=False))
    assert ws.release_blocked(lambda j: j.get("need_cookies")) == ["c1"]
    assert ws.JOBS["c2"].get("retry_at")


def test_release_blocked_saves_state_to_disk(ws, tmp_path):
    put_job(ws, youtube_job("s1", retry_at=time.time() + 900))
    ws.release_blocked(lambda j: True)
    data = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
    saved = {j["id"]: j for j in data["jobs"]}
    assert "retry_at" not in saved["s1"]


def test_more_summary_jobs_ignores_waiting_summary(ws):
    put_job(ws, youtube_job("m1", summary=True, retry_at=time.time() + 900))
    assert ws._more_summary_jobs() is False
    put_job(ws, youtube_job("m2", summary=True))
    assert ws._more_summary_jobs() is True


def test_more_summary_jobs_ignores_due_but_not_yet_released_job(ws):
    # the retry time has passed, retry_loop has not cleared the mark yet: by spec such jobs are not counted
    put_job(ws, youtube_job("m3", summary=True, retry_at=time.time() - 1))
    assert ws._more_summary_jobs() is False


# ---------------------------------------------------------------- stop / delete / rerun

def test_rerun_waiting_job_runs_now(ws, monkeypatch):
    put_job(ws, youtube_job("rr1", retry_at=time.time() + 3600, block_retries=2, need_cookies=True,
                            stage="ждёт", reruns=0))
    r = call(ws, "POST", "/v1/jobs/rr1/rerun")
    assert r["status"] == 200, r
    j = ws.JOBS["rr1"]
    assert j["status"] == "queued" and j["reruns"] == 1
    for k in ("retry_at", "block_retries", "need_cookies", "stop_requested"):
        assert k not in j
    assert store.JOB_QUEUE.get_nowait() == "rr1"


def test_rerun_plain_queued_job_is_409(ws):
    put_job(ws, youtube_job("rr2"))
    assert call(ws, "POST", "/v1/jobs/rr2/rerun")["status"] == 409


def test_rerun_running_job_is_409(ws):
    put_job(ws, youtube_job("rr3", status="running"))
    assert call(ws, "POST", "/v1/jobs/rr3/rerun")["status"] == 409


def test_rerun_error_after_exhausted_clears_block_fields(ws):
    put_job(ws, youtube_job("rr4", status="error", error="YouTube ...", block_retries=2,
                            need_cookies=False))
    r = call(ws, "POST", "/v1/jobs/rr4/rerun")
    assert r["status"] == 200
    assert ws.JOBS["rr4"]["status"] == "queued" and "block_retries" not in ws.JOBS["rr4"]


def test_rerun_unknown_job_is_404(ws):
    assert call(ws, "POST", "/v1/jobs/nope/rerun")["status"] == 404


def test_stop_waiting_job_is_stopped_and_not_run(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    put_job(ws, youtube_job("st1", retry_at=time.time() + 600, block_retries=1, stage="x"))
    r = call(ws, "POST", "/v1/jobs/st1/stop")
    assert r["status"] == 200
    assert ws.JOBS["st1"]["status"] == "stopped" and ws.JOBS["st1"]["stage"] == ""
    run_worker(ws, "st1")
    assert calls == []
    assert ws.release_blocked(lambda j: True) == []  # retry_loop does not revive a stopped job


def test_stop_all_includes_waiting_jobs(ws):
    put_job(ws, youtube_job("sa1", retry_at=time.time() + 600))
    put_job(ws, youtube_job("sa2"))
    r = call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert sorted(r["json"]["stopped"]) == ["sa1", "sa2"]
    assert ws.JOBS["sa1"]["status"] == "stopped"


def test_delete_waiting_job_removes_it_and_files(ws, tmp_path):
    out = tmp_path / "res" / "lesson.md"
    out.parent.mkdir()
    out.write_text("x", encoding="utf-8")
    put_job(ws, youtube_job("d1", retry_at=time.time() + 600, outputs=[str(out)]))
    r = call(ws, "DELETE", "/v1/jobs/d1?files=true")
    assert r["status"] == 200
    assert r["json"]["was"] == "queued" and r["json"].get("pending") is None
    assert "d1" not in ws.JOBS
    assert not out.exists()


def test_delete_waiting_job_without_files_keeps_them(ws, tmp_path):
    out = tmp_path / "keep.md"
    out.write_text("x", encoding="utf-8")
    put_job(ws, youtube_job("d2", retry_at=time.time() + 600, outputs=[str(out)]))
    assert call(ws, "DELETE", "/v1/jobs/d2")["status"] == 200
    assert out.exists()


def test_delete_pending_on_running_block_removes_job_and_files(ws, monkeypatch, tmp_path):
    """✕ on a running job YouTube blocked: after the stop the job and its files go."""
    out = tmp_path / "partial.md"
    out.write_text("x", encoding="utf-8")
    gate = threading.Event()

    def run(job):
        job["outputs"] = [str(out)]
        gate.wait(5)
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("d3"))
    t = threading.Thread(target=run_worker, args=(ws, "d3"), daemon=True)
    t.start()
    assert wait_until(lambda: ws.JOBS["d3"]["status"] == "running")
    r = call(ws, "DELETE", "/v1/jobs/d3?files=true")
    assert r["json"]["pending"] is True
    gate.set()
    t.join(10)
    assert "d3" not in ws.JOBS
    assert not out.exists()


def test_stop_during_block_wait_race_is_stopped(ws, monkeypatch):
    """"Stop" arrived while yt_call waits for YouTube's answer — the job is not deferred."""
    gate = threading.Event()

    def run(job):
        gate.wait(5)
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("race1"))
    t = threading.Thread(target=run_worker, args=(ws, "race1"), daemon=True)
    t.start()
    assert wait_until(lambda: ws.JOBS["race1"]["status"] == "running")
    assert call(ws, "POST", "/v1/jobs/race1/stop")["status"] == 200
    gate.set()
    t.join(10)
    j = ws.JOBS["race1"]
    assert j["status"] == "stopped" and not j.get("retry_at")


def test_rerun_while_worker_still_running_does_not_double_queue(ws, monkeypatch):
    """The block ended (queued + retry_at), the user pressed ▶ — one job."""
    calls = []

    def run(job):
        calls.append(job["id"])
        raise YtBlocked(True)

    monkeypatch.setattr(url_job, "run_url_job", run)
    put_job(ws, youtube_job("dup1"))
    run_worker(ws, "dup1")
    assert ws.JOBS["dup1"]["status"] == "queued"
    assert call(ws, "POST", "/v1/jobs/dup1/rerun")["status"] == 200
    assert store.JOB_QUEUE.qsize() == 1


# ---------------------------------------------------------------- restart

def _write_state(path, jobs):
    path.write_text(json.dumps({"version": 1, "jobs": jobs}, ensure_ascii=False), encoding="utf-8")


def test_restart_keeps_waiting_job_retry_time_and_stage(ws, tmp_path):
    at = time.time() + 1200
    stage = "YouTube блокирует запросы, cookies не подключены — повтор в 12:00"
    _write_state(Path(config.STATE_FILE), [youtube_job("rs1", retry_at=at, block_retries=1,
                                                   need_cookies=True, stage=stage)])
    assert ws.restore_jobs() == 1
    j = ws.JOBS["rs1"]
    assert j["status"] == "queued" and j["retry_at"] == at
    assert j["stage"] == stage and j["block_retries"] == 1
    assert j.get("resumed", 0) == 0  # waiting for YouTube is not an interruption
    assert store.JOB_QUEUE.get_nowait() == "rs1"


def test_restart_worker_does_not_run_waiting_job_before_due(ws, monkeypatch):
    calls = []
    monkeypatch.setattr(url_job, "run_url_job", lambda job: calls.append(job["id"]))
    _write_state(Path(config.STATE_FILE), [youtube_job("rs2", retry_at=time.time() + 1200, block_retries=1)])
    ws.restore_jobs()
    run_worker(ws, "rs2")
    assert calls == [] and ws.JOBS["rs2"]["status"] == "queued"


def test_restart_interrupted_running_job_is_not_counted_as_block(ws):
    _write_state(Path(config.STATE_FILE), [youtube_job("rs3", status="running", block_retries=1, started="x")])
    ws.restore_jobs()
    j = ws.JOBS["rs3"]
    assert j["status"] == "queued" and j["block_retries"] == 1 and j["resumed"] == 1


def test_restart_after_block_persists_retry_fields(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job(ws, youtube_job("ps1"))
    run_worker(ws, "ps1")
    data = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
    saved = {j["id"]: j for j in data["jobs"]}["ps1"]
    assert saved["status"] == "queued" and saved["retry_at"] > time.time()
    assert saved["block_retries"] == 1 and saved["need_cookies"] is True


# ---------------------------------------------------------------- playlist: abort and resume

def test_playlist_aborts_on_block_and_resumes_in_same_folder(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)
    items = [{"rel": f"v{i}.mp4", "kind": "ytdlp", "url": f"https://www.youtube.com/watch?v=v{i}",
              "title": f"v{i}"} for i in (1, 2, 3)]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", items))
    audio_calls, blocked = [], {"v2.mp4"}

    def fake_audio(item):
        audio_calls.append(item["rel"])
        if item["rel"] in blocked:
            blocked.discard(item["rel"])
            raise YtBlocked(True)
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(url_job, "item_audio", fake_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio",
                        lambda *a, **k: ([], SimpleNamespace(duration=1.0, language="ru")))
    monkeypatch.setattr(url_job, "render", lambda fmt, segs, info, meta: "text")

    job = youtube_job("pl1", path="https://www.youtube.com/playlist?list=PL1", title="Курс")
    put_job(ws, job)
    run_worker(ws, "pl1")
    j = ws.JOBS["pl1"]
    assert j["status"] == "queued" and j["retry_at"] > time.time()
    assert audio_calls == ["v1.mp4", "v2.mp4"]  # v3 was not tried: the playlist was aborted on the block
    assert j["items_done"] == 1
    first_root = j["output_dir"]
    assert Path(first_root, "v1.md").is_file()

    assert ws.release_blocked(lambda x: True) == ["pl1"]
    run_worker(ws, "pl1")
    j = ws.JOBS["pl1"]
    assert j["status"] == "done", j.get("error")
    assert audio_calls == ["v1.mp4", "v2.mp4", "v2.mp4", "v3.mp4"]  # v1 was not transcribed again
    assert j["output_dir"] == first_root  # the same results folder
    assert j["block_retries"] == 0
    assert {Path(p).name for p in j["written_files"]} == {"v1.md", "v2.md", "v3.md"}


def test_single_video_block_retry_keeps_output_folder(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", ORIG_RUN_URL)
    items = [{"rel": "lecture.mp4", "kind": "ytdlp", "url": "https://youtu.be/abc", "title": "Лекция"}]
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Лекция", items))
    attempts = []

    def fake_audio(item):
        attempts.append(1)
        if len(attempts) == 1:
            raise YtBlocked(False)
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(url_job, "item_audio", fake_audio)
    monkeypatch.setattr(transcribe_mod, "transcribe_audio",
                        lambda *a, **k: ([], SimpleNamespace(duration=1.0, language="ru")))
    monkeypatch.setattr(url_job, "render", lambda fmt, segs, info, meta: "text")
    put_job(ws, youtube_job("sv1", path="https://youtu.be/abc"))
    run_worker(ws, "sv1")
    assert ws.JOBS["sv1"]["status"] == "queued"
    ws.release_blocked(lambda x: True)
    run_worker(ws, "sv1")
    j = ws.JOBS["sv1"]
    assert j["status"] == "done" and len(attempts) == 2
    assert Path(j["output_dir"]).is_dir()
    assert j["block_retries"] == 0


# ---------------------------------------------------------------- POST /v1/cookies

def test_cookies_rejects_non_local_client(ws):
    r = post_cookies(ws, [ck()], client=("192.168.1.20", 5555))
    assert r["status"] == 403


def test_cookies_rejects_missing_client(ws):
    r = call(ws, "POST", "/v1/cookies", {"cookies": [ck()]}, client=None,
             headers=[("origin", ORIGIN)])
    assert r["status"] == 403


def test_cookies_accepts_ipv6_loopback(ws):
    assert post_cookies(ws, [ck()], client=("::1", 5555))["status"] == 200


@pytest.mark.parametrize("origin", [
    None,
    "",
    "https://www.youtube.com",
    "chrome-extension://" + "a" * 32,
    ORIGIN + "/",
    ORIGIN.upper(),
    "chrome-extension://piofoippdcapfejdhdenldhoocpifhka.evil",
])
def test_cookies_rejects_foreign_origin(ws, origin):
    r = post_cookies(ws, [ck()], origin=origin)
    assert r["status"] == 403
    assert not Path(config.COOKIES_FILE).exists()


def test_cookies_409_when_cookies_file_disabled(ws, monkeypatch):
    monkeypatch.setattr(config, "COOKIES_FILE", "")
    assert post_cookies(ws, [ck()])["status"] == 409


def test_cookies_422_without_sign_in_keeps_previous_file(ws):
    Path(config.COOKIES_FILE).write_text("OLD SESSION\n", encoding="utf-8")
    r = post_cookies(ws, [ck(name="PREF", value="x")])
    assert r["status"] == 422
    assert Path(config.COOKIES_FILE).read_text(encoding="utf-8") == "OLD SESSION\n"


def test_cookies_422_for_empty_list(ws):
    assert post_cookies(ws, [])["status"] == 422


def test_cookies_google_sapisid_does_not_count_as_sign_in(ws):
    r = post_cookies(ws, [ck(domain=".google.com", name="SAPISID")])
    assert r["status"] == 422


def test_cookies_keeps_only_youtube_domains(ws):
    cookies = [
        ck(domain=".youtube.com", name="LOGIN_INFO", value="a"),
        ck(domain="www.youtube.com", name="PREF", value="b"),
        ck(domain=".google.com", name="SAPISID", value="c"),
        ck(domain=".evil-youtube.com", name="SAPISID", value="d"),
        ck(domain="youtube.com.evil.net", name="SAPISID", value="e"),
        ck(domain="notyoutube.com", name="SAPISID", value="f"),
    ]
    r = post_cookies(ws, cookies)
    assert r["status"] == 200 and r["json"]["cookies"] == 2
    lines = Path(config.COOKIES_FILE).read_text(encoding="utf-8").splitlines()
    assert lines[0] == COOKIE_LINE_MARK
    body = "\n".join(lines[1:])
    assert "evil" not in body and "google" not in body and "notyoutube" not in body
    assert "LOGIN_INFO" in body and "PREF" in body


def test_cookies_uppercase_domain_is_kept(ws):
    r = post_cookies(ws, [ck(domain=".YouTube.COM", name="LOGIN_INFO")])
    assert r["status"] == 200 and r["json"]["cookies"] == 1


def test_cookies_netscape_format_and_flags(ws):
    cookies = [ck(domain=".youtube.com", name="LOGIN_INFO", value="v", path="/", secure=True,
                  expires=1893456000.7),
               ck(domain="www.youtube.com", name="PREF", value="p", secure=False, expires=0)]
    assert post_cookies(ws, cookies)["status"] == 200
    lines = Path(config.COOKIES_FILE).read_text(encoding="utf-8").split("\n")
    assert lines[0] == COOKIE_LINE_MARK
    assert lines[1] == ".youtube.com\tTRUE\t/\tTRUE\t1893456000\tLOGIN_INFO\tv"
    assert lines[2] == "www.youtube.com\tFALSE\t/\tFALSE\t0\tPREF\tp"
    assert lines[-1] == ""


def test_cookies_cyrillic_value_round_trips_utf8(ws):
    assert post_cookies(ws, [ck(value="сессия-ёж")])["status"] == 200
    assert "сессия-ёж" in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


def test_cookies_very_long_value_is_accepted(ws):
    big = "x" * 20000
    assert post_cookies(ws, [ck(value=big)])["status"] == 200
    assert big in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "a\tb", "a\x00b", "a\x7fb", "a\x1bb"])
def test_cookies_control_characters_do_not_inject_lines(ws, bad):
    injected = ck(domain=".youtube.com", name="JUNK", value=bad)
    r = post_cookies(ws, [ck(), injected])
    assert r["status"] == 200 and r["json"]["cookies"] == 1
    text = Path(config.COOKIES_FILE).read_text(encoding="utf-8")
    assert "JUNK" not in text and "evil" not in text


def test_cookies_control_char_in_name_or_path_is_dropped(ws):
    cookies = [ck(), ck(name="BAD\nNAME", value="v"), ck(path="/x\ny", name="OKN")]
    r = post_cookies(ws, cookies)
    assert r["status"] == 200 and r["json"]["cookies"] == 1
    assert "BAD" not in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


def test_cookies_empty_name_is_skipped(ws):
    r = post_cookies(ws, [ck(name="", value="v"), ck()])
    assert r["status"] == 200 and r["json"]["cookies"] == 1


def test_cookies_write_leaves_no_temp_files(ws, tmp_path):
    assert post_cookies(ws, [ck()])["status"] == 200
    assert post_cookies(ws, [ck(value="second")])["status"] == 200
    names = sorted(p.name for p in tmp_path.iterdir())
    assert not [n for n in names if n.endswith(".tmp")]
    assert "second" in Path(config.COOKIES_FILE).read_text(encoding="utf-8")


def test_cookies_overwrites_previous_file_on_success(ws):
    Path(config.COOKIES_FILE).write_text("OLD\n", encoding="utf-8")
    assert post_cookies(ws, [ck(value="new")])["status"] == 200
    text = Path(config.COOKIES_FILE).read_text(encoding="utf-8")
    assert "OLD" not in text and "new" in text


def test_cookies_releases_only_jobs_waiting_for_cookies(ws):
    put_job(ws, youtube_job("ck1", retry_at=time.time() + 3600, need_cookies=True, block_retries=1,
                            stage="x"))
    put_job(ws, youtube_job("ck2", retry_at=time.time() + 3600, need_cookies=False, block_retries=1))
    put_job(ws, youtube_job("ck3", status="stopped", need_cookies=True))
    r = post_cookies(ws, [ck()])
    assert r["status"] == 200
    assert r["json"]["released"] == ["ck1"]
    assert "retry_at" not in ws.JOBS["ck1"] and ws.JOBS["ck1"]["stage"] == ""
    assert ws.JOBS["ck2"].get("retry_at") and ws.JOBS["ck3"]["status"] == "stopped"
    assert store.JOB_QUEUE.get_nowait() == "ck1"


def test_cookies_does_not_echo_cookie_values(ws):
    r = post_cookies(ws, [ck(value="SECRET-VALUE-123")])
    assert "SECRET-VALUE-123" not in json.dumps(r["json"])


def test_cookies_infinite_expires_is_not_server_error(ws):
    r = post_cookies(ws, [ck(expires=float("inf"))])
    assert r["status"] != 500


def test_cookies_not_signed_in_does_not_release_jobs(ws):
    put_job(ws, youtube_job("ck4", retry_at=time.time() + 3600, need_cookies=True))
    assert post_cookies(ws, [ck(name="PREF")])["status"] == 422
    assert ws.JOBS["ck4"].get("retry_at")


# ---------------------------------------------------------------- health and the page

def test_health_reports_cookies_presence(ws, monkeypatch, tmp_path):
    assert ws.health()["youtube_cookies"] is False
    Path(config.COOKIES_FILE).write_text("x", encoding="utf-8")
    assert ws.health()["youtube_cookies"] is True


def _stages_js(ws):
    stages = re.search(r"const STAGES=(.*?);\n", ws.WEB_PAGE, re.S)
    to_stage = re.search(r"^function tStage.*$", ws.WEB_PAGE, re.M)
    assert stages and to_stage, "STAGES/tStage not found on page"
    return stages.group(1), to_stage.group(0)


def _translate(ws, lang, texts):
    node = shutil.which("node")
    if not node:
        pytest.skip("node не установлен")
    arr, fn = _stages_js(ws)
    code = (f'let LANG={json.dumps(lang)};\nconst STAGES={arr};\n{fn}\n'
            f'const xs={json.dumps(texts, ensure_ascii=False)};\n'
            f'process.stdout.write(JSON.stringify(xs.map(tStage)));')
    out = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=30,
                         encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_page_translates_waiting_stage_from_worker(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job(ws, youtube_job("pg1"))
    run_worker(ws, "pg1")
    stage = ws.JOBS["pg1"]["stage"]
    en = _translate(ws, "en", [stage])[0]
    assert en.startswith("YouTube is blocking requests, no cookies set up — retry at ")
    assert _translate(ws, "ru", [stage]) == [stage]


@pytest.mark.parametrize("ru,en", [
    ("YouTube блокирует запросы, cookies не подключены — повтор в 12:00",
     "YouTube is blocking requests, no cookies set up — retry at 12:00"),
    ("YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново — повтор в 03:15",
     "YouTube is blocking requests even with cookies: sign in to YouTube again — retry at 03:15"),
    ("YouTube блокирует запросы, cookies не подключены",
     "YouTube is blocking requests, no cookies set up"),
    ("YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново",
     "YouTube is blocking requests even with cookies: sign in to YouTube again"),
])
def test_page_stage_translations(ws, ru, en):
    assert _translate(ws, "en", [ru]) == [en]


def test_page_old_stage_translations_still_work(ws):
    assert _translate(ws, "en", ["через 5 мин"]) == ["in 5 мин"]
    assert _translate(ws, "en", ["ждёт продолжения после перезапуска"]) == [
        "waiting to resume after restart"]


def test_page_error_text_is_translated_for_error_jobs(ws):
    err = "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново"
    assert _translate(ws, "en", [err]) == [
        "YouTube is blocking requests even with cookies: sign in to YouTube again"]


def test_page_error_handler_uses_stage_translation(ws):
    # errors are shown through tStage (like stages): otherwise the English page would show Russian text
    assert "esc(tStage(j.error))" in ws.WEB_PAGE
