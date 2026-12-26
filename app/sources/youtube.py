"""yt-dlp: video list for a link, audio download, YouTube cookies, the "confirm you're not a bot" block.
Layer: adapter (yt-dlp and the cookies file) with its own shared state (_yt_blocked_until).
Main: ytdlp_list, decode_ytdlp (yt_call + pipe, direct URL as fallback), decode_ytdlp_pipe / _direct, yt_call (first
without cookies, when blocked with a copy of them; a block is remembered for 30 minutes), has_cookies,
clean_cookie_copies, write_cookies_file (for /v1/cookies).
Depends on: app.config, app.errors.job_errors, app.transcription.audio, app.sources.{download,link_items}, app.names.safe_names, yt_dlp.
Easy to break: _yt_blocked_until is reassigned — read/patch it as youtube._yt_blocked_until; tests patch
decode_ytdlp_pipe/direct, subprocess, time and ffmpeg_cmd in this module.
"""

import contextlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from app import config
from app.errors.job_errors import JobStopped, YtBlocked, err_text
from app.names.safe_names import name_part
from app.sources import download
from app.sources.download import killable
from app.sources.link_items import check_item_limit
from app.transcription.audio import ffmpeg_cmd, pcm_audio

log = logging.getLogger("whisper")


BOT_CHECK_RE = re.compile(r"confirm you.{1,5}re not a bot", re.I | re.S)
YOUTUBE_RE = re.compile(r"https?://(?:[\w-]+\.)*(?:youtube\.com|youtu\.be|youtube-nocookie\.com)(?:[:/?#]|$)", re.I)
_yt_blocked_until = 0.0  # there was a block recently: do not tease YouTube with requests without cookies


def is_bot_check(e):
    return bool(BOT_CHECK_RE.search(err_text(e)))


def has_cookies():
    return bool(config.COOKIES_FILE) and os.path.isfile(config.COOKIES_FILE)


def clean_cookie_copies():
    if config.COOKIES_FILE:
        src = Path(config.COOKIES_FILE).resolve()
        for ext in ("use", "tmp"):
            for p in src.parent.glob(f"{src.name}.*.{ext}"):
                with contextlib.suppress(OSError):
                    p.unlink()


class NotSignedIn(Exception):
    """The sent cookies show no sign of a YouTube login."""


def write_cookies_file(cookies):
    """Netscape file from the extension's cookies (youtube.com only) into config.COOKIES_FILE; returns their count.
    NotSignedIn — logged out (the previous file is left alone), PermissionError — the file was busy for 5 attempts."""
    lines, names = ["# Netscape HTTP Cookie File"], set()
    for c in cookies:
        host = c.domain.lstrip(".").lower()
        if host != "youtube.com" and not host.endswith(".youtube.com"):
            continue
        if not c.name or any(ch < " " or ch == "\x7f" for ch in c.domain + c.name + c.value + c.path):
            continue
        names.add(c.name)
        subdomains, secure = ("TRUE" if v else "FALSE" for v in (c.domain.startswith("."), c.secure))
        lines.append(
            "\t".join(
                [
                    c.domain,
                    subdomains,
                    c.path,
                    secure,
                    str(int(c.expires) if 0 < c.expires < 1e12 else 0),
                    c.name,
                    c.value,
                ]
            )
        )
    if not {"LOGIN_INFO", "SAPISID"} & names:
        raise NotSignedIn()
    tmp = f"{config.COOKIES_FILE}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        Path(tmp).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, config.COOKIES_FILE)
                break
            except PermissionError:  # Windows: yt_call may be copying the file right now
                if attempt == 4:
                    raise
                time.sleep(0.2)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    return len(lines) - 1


def yt_call(url, fn):
    """fn(cookiefile | None): first without cookies, when YouTube blocks — with them (the account is exposed to
    automated requests only when there is no other way). If that fails — YtBlocked."""
    global _yt_blocked_until
    if not YOUTUBE_RE.match(url):
        return fn(None)
    if not (has_cookies() and time.time() < _yt_blocked_until):
        try:
            return fn(None)
        except Exception as e:
            if not is_bot_check(e):
                raise
            if not has_cookies():
                raise YtBlocked(True) from None
            _yt_blocked_until = time.time() + 1800
            log.info("YouTube bot check, retrying with cookies")
    # yt-dlp rewrites the cookies file on exit — give it a copy so it does not fight the extension
    # (next to the original, not in the shared %TEMP%; clean_cookie_copies removes leftovers after a crash)
    src = Path(config.COOKIES_FILE)
    fd, tmp = tempfile.mkstemp(prefix=src.name + ".", suffix=".use", dir=src.resolve().parent)
    os.close(fd)
    try:
        shutil.copyfile(config.COOKIES_FILE, tmp)
        return fn(tmp)
    except Exception as e:
        if is_bot_check(e):
            raise YtBlocked(False) from None
        raise
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def decode_ytdlp_pipe(url, fmt, cookies=None):
    # yt-dlp puts fragments (--FragN) into the current folder; a killed one cannot clean them up
    cwd = tempfile.mkdtemp(prefix="whisper-dl-")
    try:
        return _decode_ytdlp_pipe(url, fmt, cookies, cwd)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


def _decode_ytdlp_pipe(url, fmt, cookies, cwd):
    """yt-dlp -o - | ffmpeg -i pipe:0. yt-dlp downloads in chunks/fragments itself (YouTube, HLS, DASH)."""
    ydl = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yt_dlp",
            "-f",
            fmt,
            "-o",
            "-",
            "--no-playlist",
            "--no-part",
            "--quiet",
            "--no-warnings",
            "--no-progress",
            *(["--cookies", cookies] if cookies else []),
            url,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
    )
    ff = subprocess.Popen(ffmpeg_cmd("pipe:0"), stdin=ydl.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ydl.stdout.close()  # so yt-dlp gets EPIPE if ffmpeg exits first
    ydl_err = []
    t = threading.Thread(target=lambda: ydl_err.append(ydl.stderr.read()), daemon=True)
    t.start()
    with killable(ydl, ff):
        out, ff_err = ff.communicate()
        ydl.wait()
    t.join(5)
    if ydl.returncode != 0 or ff.returncode != 0:
        msg = (b"".join(ydl_err) or ff_err).decode("utf-8", "replace").strip()
        bot = BOT_CHECK_RE.search(err_text(msg))
        if bot:  # the whole text: cutting to 500 characters could cut off the block marker
            raise RuntimeError(f"yt-dlp: {bot.group(0)}")
        raise RuntimeError(f"yt-dlp/ffmpeg: {msg[-500:]}")
    return pcm_audio(out, url)


def decode_ytdlp_direct(url, fmt, cookies=None):
    """Fallback: the direct URL of the chosen format -> ffmpeg (can seek if moov is at the end of the mp4)."""
    from yt_dlp import YoutubeDL

    with YoutubeDL(
        {
            "quiet": True,
            "no_warnings": True,
            "format": fmt,
            "noplaylist": True,
            "socket_timeout": 30,
            **({"cookiefile": cookies} if cookies else {}),
        }
    ) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("requested_formats") or [info]
    f = next((x for x in fmts if x.get("acodec") not in (None, "none")), fmts[0])
    if not f.get("url"):
        raise RuntimeError("yt-dlp не вернул URL потока")
    return download.decode_url(f["url"], f.get("http_headers"))


def decode_ytdlp(url, fmt=None):
    return yt_call(url, lambda cookies: _decode_ytdlp(url, fmt or config.YTDLP_FORMAT, cookies))


def _decode_ytdlp(url, fmt, cookies):
    try:
        return decode_ytdlp_pipe(url, fmt, cookies)
    except JobStopped:
        raise
    except Exception as e:
        if is_bot_check(e):
            raise
        log.info("pipe failed (%s), trying direct stream URL", str(e)[:200])
        try:
            return decode_ytdlp_direct(url, fmt, cookies)
        except JobStopped:
            raise
        except Exception as e2:
            raise RuntimeError(f"{e}; direct: {e2}") from None


# --- online video and playlists (anything yt-dlp supports)
def ytdlp_list(url):
    return yt_call(url, lambda cookies: _ytdlp_list(url, cookies))


def _ytdlp_list(url, cookies):
    from yt_dlp import YoutubeDL

    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "socket_timeout": 30,
    }
    if cookies:
        opts["cookiefile"] = cookies
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("_type") != "playlist":
            title = info.get("title") or info.get("id") or "video"
            return None, [
                {
                    "rel": name_part(title),
                    "title": title,
                    "kind": "ytdlp",
                    "live_status": info.get("live_status"),
                    "url": info.get("webpage_url") or url,
                }
            ]
        items = []

        def walk(pl, prefix, depth):
            for e in pl.get("entries") or []:
                if not e:
                    continue
                eurl = e.get("url") or e.get("webpage_url")
                title = e.get("title") or e.get("id") or "video"
                ie_key = (e.get("ie_key") or "").lower()
                nested = e.get("_type") == "playlist" or (
                    e.get("_type") in ("url", "url_transparent")
                    and any(k in ie_key for k in ("tab", "playlist", "folder", "album", "channel"))
                )
                if nested and depth < 3:
                    sub = e if e.get("_type") == "playlist" else ydl.extract_info(eurl, download=False)
                    walk(sub, f"{prefix}{name_part(title)}/", depth + 1)
                elif eurl:
                    items.append(
                        {
                            "rel": prefix + name_part(title),
                            "title": title,
                            "kind": "ytdlp",
                            "url": eurl,
                            "live_status": e.get("live_status"),
                        }
                    )
                    check_item_limit(items)

        walk(info, "", 0)
    return info.get("title") or info.get("id"), items
