"""test_youtube.py"""

import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yt_dlp

from app import config
from app.errors.job_errors import JobStopped, YtBlocked
from app.jobs import url_job
from app.sources import download, download as src_download, youtube, youtube as src_youtube
from app.transcription import transcribe as transcribe_mod
from helpers import (
    AUDIO,
    ITEM,
    WS,
    _isolate,
    _ws_module,
    dl_ctx,
    fake_transcribe,
    ff_sleep,
    isolated,
    make_url_job,
    scripts,
    set_ff,
    spawn_sleep,
    stop_later,
    wait_status_stop_download,
    wait_until,
    worker_stop_download,
)

PASS_THROUGH = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"


class SubprocessProxy:
    """A stand-in for the subprocess module inside whisper_server: "python -m yt_dlp" -> stub, the rest as is."""

    def __init__(self, real, rewrite):
        self._real, self._rewrite = real, rewrite
        self.cwds = []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def Popen(self, args, **kw):
        if "cwd" in kw:
            self.cwds.append(kw["cwd"])
        return self._real.Popen(self._rewrite(list(args)), **kw)


@pytest.fixture
def proc_tools(monkeypatch, scripts):
    """subprocess proxy: the yt_dlp stub is chosen via MODE['m'] (sleep | ok | fail)."""
    mode = {"m": "sleep"}

    def rewrite(args):
        if len(args) > 2 and args[1] == "-m" and args[2] == "yt_dlp":
            if mode["m"] == "sleep":
                return [sys.executable, scripts["sleeper"], "60", "frag"]
            if mode["m"] == "ok":
                return [sys.executable, scripts["ok"]]
            return [sys.executable, scripts["fail"]]
        return args

    proxy = SubprocessProxy(subprocess, rewrite)
    monkeypatch.setattr(src_youtube, "subprocess", proxy)
    monkeypatch.setattr(src_download, "subprocess", proxy)
    return SimpleNamespace(mode=mode, proxy=proxy)


def ff_pass():
    return [sys.executable, "-c", PASS_THROUGH]


@pytest.fixture
def yt_cookies(tmp_path, monkeypatch):
    src = tmp_path / "cookies.txt"
    src.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time.time() + 600)  # with cookies right away
    return src


REPO = Path(__file__).resolve().parent.parent


BOT_MSG = "ERROR: [youtube] abc123: Sign in to confirm you're not a bot. Use --cookies-from-browser"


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


def _write_cookies(ws, text="# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tLOGIN_INFO\tzz\n"):
    Path(config.COOKIES_FILE).write_text(text, encoding="utf-8")


def time_future():
    return time.time() + 1800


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


def _pipe(ws, monkeypatch, ydl_rc=0, ydl_err=b"", ff_rc=0, ff_err=b"", out=PCM):
    calls = []
    procs = [FakeProc(stdout=b"", stderr=ydl_err, rc=ydl_rc), FakeProc(stdout=out, stderr=ff_err, rc=ff_rc)]

    def fake_popen(argv, **kw):
        calls.append(argv)
        return procs.pop(0)

    monkeypatch.setattr(src_youtube.subprocess, "Popen", fake_popen)
    return calls


# ---------------------------------------------------------------- download adapter calls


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
            return {
                "requested_formats": [
                    {"acodec": "none", "url": "https://video.invalid/v"},
                    {"acodec": "opus", "url": "https://audio.invalid/a", "http_headers": {"X": "1"}},
                ]
            }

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


# ---------------------------------------------------------------- stop while a link downloads


@pytest.mark.usefixtures("isolated")
def test_pipe_stop_kills_yt_dlp_and_ffmpeg_and_removes_temp_dir(monkeypatch, scripts, proc_tools):
    job = dl_ctx()
    set_ff(monkeypatch, ff_sleep(scripts))
    proc_tools.mode["m"] = "sleep"
    stop_later(job, 0.8)  # yt-dlp manages to create --Frag1 in its folder
    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert time.monotonic() - t0 < 6
    cwd = proc_tools.proxy.cwds[0]
    assert cwd is not None
    assert not Path(cwd).exists(), "временная папка yt-dlp осталась после остановки"


@pytest.mark.usefixtures("isolated")
def test_pipe_success_returns_audio_and_removes_temp_dir(monkeypatch, scripts, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    audio = src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert audio.size == 16000
    assert not Path(proc_tools.proxy.cwds[0]).exists()


@pytest.mark.usefixtures("isolated")
def test_pipe_error_removes_temp_dir_and_reports_stderr(monkeypatch, scripts, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "fail"
    with pytest.raises(RuntimeError, match="boom"):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert not Path(proc_tools.proxy.cwds[0]).exists()


@pytest.mark.usefixtures("isolated")
def test_pipe_each_call_gets_own_temp_dir(monkeypatch, proc_tools):
    dl_ctx()
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    a, b = proc_tools.proxy.cwds
    assert a and b and a != b


@pytest.mark.usefixtures("isolated")
def test_pipe_stop_already_set_gives_JobStopped_after_success(monkeypatch, proc_tools):
    job = dl_ctx()
    job["stop_requested"] = True
    set_ff(monkeypatch, ff_pass())
    proc_tools.mode["m"] = "ok"
    with pytest.raises(JobStopped):
        src_youtube.decode_ytdlp_pipe("https://example.com/v1", "bestaudio")
    assert not Path(proc_tools.proxy.cwds[0]).exists()


@pytest.mark.usefixtures("isolated")
def test_pipe_JobStopped_skips_direct_fallback(monkeypatch):
    dl_ctx()
    calls = []

    def pipe(url, fmt, cookies=None):
        raise JobStopped()

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: calls.append(a) or AUDIO)
    with pytest.raises(JobStopped):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)
    assert calls == []


@pytest.mark.usefixtures("isolated")
def test_direct_JobStopped_is_not_wrapped_in_runtime_error(monkeypatch):
    dl_ctx()

    def pipe(url, fmt, cookies=None):
        raise RuntimeError("pipe broke")

    def direct(url, fmt, cookies=None):
        raise JobStopped()

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", direct)
    with pytest.raises(JobStopped):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)


@pytest.mark.usefixtures("isolated")
def test_plain_pipe_error_still_falls_back_to_direct(monkeypatch):
    dl_ctx()

    def pipe(url, fmt, cookies=None):
        raise RuntimeError("pipe broke")

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: AUDIO)
    assert src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None) is AUDIO


@pytest.mark.usefixtures("isolated")
def test_both_paths_failing_reports_both_messages(monkeypatch):
    dl_ctx()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("P")))
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("D")))
    with pytest.raises(RuntimeError, match=r"P; direct: D"):
        src_youtube._decode_ytdlp("https://example.com/v1", "bestaudio", None)


@pytest.mark.usefixtures("isolated")
def test_cookie_copy_removed_after_stop(yt_cookies, tmp_path):
    job = dl_ctx()
    stop_later(job, 0.3)
    seen = {}

    def fn2(cookies):
        seen["cookie"] = cookies
        p = spawn_sleep(60)
        with src_download.killable(p):
            p.wait()

    t0 = time.monotonic()
    with pytest.raises(JobStopped):
        WS.yt_call("https://www.youtube.com/watch?v=abc", fn2)
    assert time.monotonic() - t0 < 6
    assert seen["cookie"] and seen["cookie"] != str(yt_cookies)
    assert not Path(seen["cookie"]).exists()
    assert list(tmp_path.glob("cookies.txt.*.use")) == []
    assert yt_cookies.read_text(encoding="utf-8").startswith("# Netscape")


@pytest.mark.usefixtures("isolated")
def test_cookie_copy_removed_after_error(yt_cookies, tmp_path):
    dl_ctx()
    seen = {}

    def fn(cookies):
        seen["cookie"] = cookies
        raise RuntimeError("сбой")

    with pytest.raises(RuntimeError, match="сбой"):
        WS.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert not Path(seen["cookie"]).exists()
    assert list(tmp_path.glob("cookies.txt.*.use")) == []


@pytest.mark.usefixtures("isolated")
def test_real_chain_stop_marks_job_stopped_fast(worker_stop_download, monkeypatch, scripts, proc_tools, isolated):
    """The real item_audio -> decode_ytdlp -> decode_ytdlp_pipe; yt-dlp and ffmpeg are stub processes."""
    set_ff(monkeypatch, ff_sleep(scripts))
    proc_tools.mode["m"] = "sleep"
    monkeypatch.setattr(url_job, "list_url_items", lambda url: ("Курс", [dict(ITEM)]))
    monkeypatch.setattr(transcribe_mod, "transcribe_audio", fake_transcribe())
    job = make_url_job("real1", status="queued")
    WS.JOBS["real1"] = job
    worker_stop_download.put("real1")
    wait_until(
        lambda: WS.JOBS["real1"]["status"] == "running" and "скачиваю" in WS.JOBS["real1"]["stage"],
        msg="download started",
    )
    t0 = time.monotonic()
    r = WS.stop_job("real1")
    assert r["was"] == "running"
    assert wait_status_stop_download("real1", ("stopped",)) == "stopped"
    assert time.monotonic() - t0 < 8
    assert WS.JOBS["real1"]["stage"] == ""

    # the "stopped" status is set before the last save: wait until the worker writes the file
    def saved_job():
        try:
            state = json.loads(Path(config.STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return next((j for j in state["jobs"] if j["id"] == "real1"), None)

    wait_until(lambda: (saved_job() or {}).get("status") == "stopped", msg="stopped saved")
    saved = saved_job()
    assert "stop_requested" not in saved and "pending_delete" not in saved


@pytest.mark.usefixtures("isolated")
def test_ytdlp_list_single_video_keeps_live_status(monkeypatch):
    info = {
        "id": "v1",
        "title": "Стрим",
        "live_status": "post_live",
        "webpage_url": "https://www.youtube.com/watch?v=v1",
    }

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return info

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    _title, items = src_youtube._ytdlp_list("https://www.youtube.com/watch?v=v1", None)
    assert items[0]["live_status"] == "post_live"
    assert items[0]["url"] == "https://www.youtube.com/watch?v=v1"


@pytest.mark.usefixtures("isolated")
def test_ytdlp_list_playlist_entries_keep_live_status(monkeypatch):
    """Regression: whisper_server.py:2042 (walk) — playlist items lose live_status, so
    post_live videos in a playlist do not get the "(slow)" label."""
    info = {
        "_type": "playlist",
        "title": "Канал",
        "id": "pl",
        "entries": [
            {
                "id": "a",
                "title": "Live A",
                "url": "https://www.youtube.com/watch?v=a",
                "ie_key": "Youtube",
                "live_status": "post_live",
            }
        ],
    }

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return info

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    _title, items = src_youtube._ytdlp_list("https://www.youtube.com/playlist?list=pl", None)
    assert items[0].get("live_status") == "post_live"


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue


@pytest.mark.usefixtures("_isolate")
def test_yt_blocked_messages_depend_on_cookies(ws):
    no = YtBlocked(True)
    yes = YtBlocked(False)
    assert no.need_cookies is True and yes.need_cookies is False
    assert "не подключены" in str(no)
    assert "не помогли" in str(yes) and "войдите в YouTube заново" in str(yes)
    assert isinstance(no, RuntimeError)


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize(
    "msg",
    [
        BOT_MSG,
        "Sign in to confirm you\u2019re not a bot",  # typographic apostrophe
        "SIGN IN TO CONFIRM YOU'RE NOT A BOT",  # case
        "confirm you\nre not a bot",  # a line break inside the phrase
    ],
)
def test_is_bot_check_recognises_variants(ws, msg):
    assert ws.is_bot_check(RuntimeError(msg)) is True


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize(
    "msg",
    [
        "Sign in to confirm your age",
        "Video unavailable",
        "not a bot",
        "confirm you're not a robot",
        "",
    ],
)
def test_is_bot_check_rejects_other_errors(ws, msg):
    assert ws.is_bot_check(RuntimeError(msg)) is False


@pytest.mark.usefixtures("_isolate")
def test_is_bot_check_sees_through_ansi_codes(ws):
    # yt-dlp colour codes inside the phrase must not hide the block (is_bot_check strips them)
    assert ws.is_bot_check(RuntimeError("ERROR: Sign in to confirm you[1;31m're not a bot")) is True


@pytest.mark.usefixtures("_isolate")
def test_pipe_bot_check_with_ansi_inside_phrase_is_block(ws, monkeypatch):
    _pipe(ws, monkeypatch, ydl_rc=1, ydl_err="ERROR: Sign in to confirm you[1;31m're not a bot".encode("utf-8"))
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    assert ws.is_bot_check(ei.value)
    assert "" not in str(ei.value)


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc",
        "https://youtube.com/watch?v=abc&t=10",
        "http://m.youtube.com/playlist?list=PL1",
        "https://youtu.be/abc123?si=x",
        "https://www.youtube-nocookie.com/embed/abc",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=ABC",
        "https://www.youtube.com:443/watch?v=abc",
        "https://www.youtube.com/watch?v=%D0%BB%D0%B5%D0%BA%D1%86%D0%B8%D1%8F",
        "https://www.youtube.com/results?search_query=лекция",
    ],
)
def test_youtube_re_matches_youtube_urls(ws, url):
    assert src_youtube.YOUTUBE_RE.match(url)


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize(
    "url",
    [
        "https://notyoutube.com/watch",
        "https://youtube.com.evil.com/watch",
        "https://evil.com/?u=https://youtube.com/",
        "https://youtube.com@evil.com/x",
        "https://evil.com/youtube.com",
        "ftp://youtube.com/x",
        "https://vk.com/video1",
        "https://example.com/course",
        " https://www.youtube.com/watch?v=abc",  # a space before the address: not YouTube (the line is not trimmed)
    ],
)
def test_youtube_re_rejects_other_hosts(ws, url):
    assert not src_youtube.YOUTUBE_RE.match(url)


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_extension_id_matches_manifest_key(ws):
    manifest = json.loads((REPO / "chrome-extension" / "manifest.json").read_text(encoding="utf-8"))
    der = base64.b64decode(manifest["key"])
    digest = hashlib.sha256(der).hexdigest()[:32]
    derived = "".join(chr(ord("a") + int(c, 16)) for c in digest)
    assert derived == config.EXTENSION_ID


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_yt_call_success_without_cookies_does_not_touch_file(ws):
    _write_cookies(ws)
    seen = []
    assert ws.yt_call("https://youtu.be/abc", lambda c: seen.append(c) or "ok") == "ok"
    assert seen == [None]
    assert src_youtube._yt_blocked_until == 0.0


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_yt_call_non_bot_error_on_first_try_skips_cookies(ws):
    _write_cookies(ws)
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError("Video unavailable")

    with pytest.raises(RuntimeError, match="Video unavailable"):
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None]


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_yt_call_blocked_window_tries_cookies_first(ws, monkeypatch):
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())
    seen = []

    def fn(cookies):
        seen.append(cookies)
        return "ok"

    assert ws.yt_call("https://www.youtube.com/watch?v=abc", fn) == "ok"
    assert len(seen) == 1 and seen[0] is not None and seen[0] != config.COOKIES_FILE


@pytest.mark.usefixtures("_isolate")
def test_yt_call_expired_window_goes_without_cookies_first(ws, monkeypatch):
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time.time() - 1)
    seen = []

    def fn(cookies):
        seen.append(cookies)
        return "ok"

    ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None]


@pytest.mark.usefixtures("_isolate")
def test_yt_call_blocked_window_without_cookies_file_uses_plain_call(ws, monkeypatch, tmp_path):
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())
    seen = []

    def fn(cookies):
        seen.append(cookies)
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert seen == [None] and ei.value.need_cookies is True


@pytest.mark.usefixtures("_isolate")
def test_yt_call_blocked_window_bot_with_cookies_is_not_helping(ws, monkeypatch):
    """In the "cookies first" window a block means at once: cookies did not help (no retry without them)."""
    _write_cookies(ws)
    monkeypatch.setattr(src_youtube, "_yt_blocked_until", time_future())

    def fn(cookies):
        raise RuntimeError(BOT_MSG)

    with pytest.raises(YtBlocked) as ei:
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)
    assert ei.value.need_cookies is False


@pytest.mark.usefixtures("_isolate")
def test_yt_call_with_cookies_present_but_unreadable_copy_fails_cleanly(ws, monkeypatch):
    _write_cookies(ws)

    def fn(cookies):
        raise RuntimeError(BOT_MSG)

    def broken_copy(src, dst):
        raise PermissionError("cookies locked by Chrome")

    monkeypatch.setattr(shutil, "copyfile", broken_copy)
    with pytest.raises(PermissionError):  # not YtBlocked: this is not a block but a file error
        ws.yt_call("https://www.youtube.com/watch?v=abc", fn)


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_decode_ytdlp_non_bot_pipe_error_still_falls_back_to_direct(ws, monkeypatch):
    def pipe(url, fmt, cookies=None):
        raise RuntimeError("yt-dlp/ffmpeg: broken pipe")

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", lambda url, fmt, cookies=None: "direct-audio")
    assert ws.decode_ytdlp("https://www.youtube.com/watch?v=abc") == "direct-audio"


@pytest.mark.usefixtures("_isolate")
def test_decode_ytdlp_direct_failure_with_bot_text_becomes_block(ws, monkeypatch):
    def pipe(url, fmt, cookies=None):
        raise RuntimeError("yt-dlp/ffmpeg: network reset")

    def direct(url, fmt, cookies=None):
        raise RuntimeError("ERROR: Sign in to confirm you're not a bot")

    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", pipe)
    monkeypatch.setattr(src_youtube, "decode_ytdlp_direct", direct)
    with pytest.raises(YtBlocked):
        ws.decode_ytdlp("https://www.youtube.com/watch?v=abc")


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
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


@pytest.mark.usefixtures("_isolate")
def test_ytdlp_list_block_without_cookies_is_need_cookies(ws, monkeypatch):
    def handler(url, opts):
        raise yt_dlp.utils.DownloadError(BOT_MSG)

    made = _fake_ydl(monkeypatch, handler)
    with pytest.raises(YtBlocked) as ei:
        src_youtube.ytdlp_list("https://www.youtube.com/playlist?list=PL1")
    assert ei.value.need_cookies is True and len(made) == 1


@pytest.mark.usefixtures("_isolate")
def test_ytdlp_list_nested_bot_check_inside_playlist_walk(ws, monkeypatch):
    """A block while expanding a nested playlist also leads to YtBlocked, not to an abort."""
    _write_cookies(ws)

    def handler(url, opts):
        if url == "https://www.youtube.com/playlist?list=PL1":
            return {
                "_type": "playlist",
                "title": "Курс",
                "entries": [
                    {
                        "_type": "url",
                        "ie_key": "YoutubeTab",
                        "url": "https://www.youtube.com/@x/videos",
                        "title": "Раздел",
                    }
                ],
            }
        raise yt_dlp.utils.DownloadError(BOT_MSG)

    _fake_ydl(monkeypatch, handler)
    with pytest.raises(YtBlocked) as ei:
        src_youtube.ytdlp_list("https://www.youtube.com/playlist?list=PL1")
    assert ei.value.need_cookies is False


@pytest.mark.usefixtures("_isolate")
def test_pipe_long_stderr_is_cut_to_last_500_chars(ws, monkeypatch):
    err = ("A" * 700 + "TAIL-" + "B" * 500).encode("utf-8")
    _pipe(ws, monkeypatch, ydl_rc=1, ydl_err=err)
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    msg = str(ei.value)
    assert msg == "yt-dlp/ffmpeg: " + err.decode()[-500:]
    assert len(msg) == len("yt-dlp/ffmpeg: ") + 500


@pytest.mark.usefixtures("_isolate")
def test_pipe_bot_check_past_500_chars_is_still_detected(ws, monkeypatch):
    err = ("W" * 1500 + "\n" + BOT_MSG + "\n" + "x" * 900).encode("utf-8")
    _pipe(ws, monkeypatch, ydl_rc=1, ydl_err=err)
    with pytest.raises(RuntimeError) as ei:
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
    assert ws.is_bot_check(ei.value)
    assert "W" not in str(ei.value)  # the error text — only the block marker


@pytest.mark.usefixtures("_isolate")
def test_pipe_error_uses_ffmpeg_stderr_when_ytdlp_silent(ws, monkeypatch):
    _pipe(ws, monkeypatch, ydl_rc=0, ydl_err=b"", ff_rc=1, ff_err=b"Invalid data found")
    with pytest.raises(RuntimeError, match="Invalid data found"):
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")


@pytest.mark.usefixtures("_isolate")
def test_pipe_adds_cookies_argument_only_when_given(ws, monkeypatch):
    url = "https://www.youtube.com/watch?v=%D0%BB%D0%B5%D0%BA%D1%86%D0%B8%D1%8F&list=PL 1"
    calls = _pipe(ws, monkeypatch)
    assert src_youtube.decode_ytdlp_pipe(url, "bestaudio").size == 16000
    assert "--cookies" not in calls[0] and calls[0][-1] == url
    calls = _pipe(ws, monkeypatch)
    src_youtube.decode_ytdlp_pipe(url, "bestaudio", cookies="C:\\Temp\\copy file.txt")
    i = calls[0].index("--cookies")
    assert calls[0][i + 1] == "C:\\Temp\\copy file.txt" and calls[0][-1] == url


@pytest.mark.usefixtures("_isolate")
def test_pipe_empty_audio_is_error_not_block(ws, monkeypatch):
    _pipe(ws, monkeypatch, out=b"\x00" * 40)  # 10 samples
    with pytest.raises(RuntimeError, match="Нет звука"):
        src_youtube.decode_ytdlp_pipe("https://www.youtube.com/watch?v=abc", "bestaudio")
