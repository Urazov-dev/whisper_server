"""yt-dlp: список роликов по ссылке, скачивание звука, cookies YouTube, блокировка «подтвердите, что вы не бот».

Главное: ytdlp_list (ролик/плейлист -> элементы), decode_ytdlp (yt_call + pipe, запасной прямой URL),
decode_ytdlp_pipe (yt-dlp -o - | ffmpeg), decode_ytdlp_direct, yt_call (сначала без cookies, при
блокировке — с копией cookies; _yt_blocked_until запоминает блокировку на 30 минут), has_cookies,
clean_cookie_copies, write_cookies_file (запись файла по запросу /v1/cookies; сам эндпоинт — в app/api.py).
Зависимости: app.config, app.errors, app.audio, app.sources.common, yt_dlp (запуском и импортом).
Легко сломать: _yt_blocked_until переприсваивается (global) — читать/подменять только как
youtube._yt_blocked_until; decode_ytdlp_pipe/direct, subprocess, time и _ffmpeg_cmd тесты подменяют в этом модуле.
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
from app.audio import _ffmpeg_cmd, _pcm
from app.errors import JobStopped, YtBlocked, err_text
from app.sources import common
from app.sources.common import _killable, _part, _too_many

log = logging.getLogger("whisper")


BOT_CHECK_RE = re.compile(r"confirm you.{1,5}re not a bot", re.I | re.S)
YOUTUBE_RE = re.compile(r"https?://(?:[\w-]+\.)*(?:youtube\.com|youtu\.be|youtube-nocookie\.com)(?:[:/?#]|$)", re.I)
_yt_blocked_until = 0.0  # недавно была блокировка: не дразнить YouTube запросами без cookies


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
    """В присланных cookies нет признаков входа в аккаунт YouTube."""


def write_cookies_file(cookies):
    """Netscape-файл из cookies расширения (только youtube.com) в config.COOKIES_FILE; возвращает их число.
    NotSignedIn — вышли из аккаунта (прежний файл не трогаем), PermissionError — файл занят 5 попыток."""
    lines, names = ["# Netscape HTTP Cookie File"], set()
    for c in cookies:
        host = c.domain.lstrip(".").lower()
        if host != "youtube.com" and not host.endswith(".youtube.com"):
            continue
        if not c.name or any(ch < " " or ch == "\x7f" for ch in c.domain + c.name + c.value + c.path):
            continue
        names.add(c.name)
        yn = lambda v: "TRUE" if v else "FALSE"
        lines.append("\t".join([c.domain, yn(c.domain.startswith(".")), c.path, yn(c.secure),
                                str(int(c.expires) if 0 < c.expires < 1e12 else 0), c.name, c.value]))
    if not {"LOGIN_INFO", "SAPISID"} & names:
        raise NotSignedIn()
    tmp = f"{config.COOKIES_FILE}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        Path(tmp).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, config.COOKIES_FILE)
                break
            except PermissionError:  # Windows: файл как раз копирует yt_call
                if attempt == 4:
                    raise
                time.sleep(0.2)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    return len(lines) - 1


def yt_call(url, fn):
    """fn(cookiefile | None): сначала без cookies, при блокировке YouTube — с ними (аккаунт под
    автоматические запросы попадает, только когда иначе никак). Не вышло — YtBlocked."""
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
    # yt-dlp дописывает файл cookies при выходе — даём копию, чтобы не спорить с расширением
    # (рядом с оригиналом, не в общем %TEMP%; остатки после сбоя убирает clean_cookie_copies)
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
    # yt-dlp кладёт фрагменты (--FragN) в текущую папку; убитый не успевает их убрать
    cwd = tempfile.mkdtemp(prefix="whisper-dl-")
    try:
        return _decode_ytdlp_pipe(url, fmt, cookies, cwd)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


def _decode_ytdlp_pipe(url, fmt, cookies, cwd):
    """yt-dlp -o - | ffmpeg -i pipe:0. yt-dlp сам качает кусками/фрагментами (YouTube, HLS, DASH)."""
    ydl = subprocess.Popen(
        [sys.executable, "-m", "yt_dlp", "-f", fmt, "-o", "-", "--no-playlist", "--no-part",
         "--quiet", "--no-warnings", "--no-progress", *(["--cookies", cookies] if cookies else []), url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
    ff = subprocess.Popen(_ffmpeg_cmd("pipe:0"), stdin=ydl.stdout,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ydl.stdout.close()  # чтобы yt-dlp получил EPIPE, если ffmpeg завершится раньше
    ydl_err = []
    t = threading.Thread(target=lambda: ydl_err.append(ydl.stderr.read()), daemon=True)
    t.start()
    with _killable(ydl, ff):
        out, ff_err = ff.communicate()
        ydl.wait()
    t.join(5)
    if ydl.returncode != 0 or ff.returncode != 0:
        msg = (b"".join(ydl_err) or ff_err).decode("utf-8", "replace").strip()
        bot = BOT_CHECK_RE.search(err_text(msg))
        if bot:  # целиком: обрезка до 500 знаков могла бы срезать признак блокировки
            raise RuntimeError(f"yt-dlp: {bot.group(0)}")
        raise RuntimeError(f"yt-dlp/ffmpeg: {msg[-500:]}")
    return _pcm(out, url)


def decode_ytdlp_direct(url, fmt, cookies=None):
    """Запасной путь: прямой URL выбранного формата -> ffmpeg (умеет seek, если moov в конце mp4)."""
    from yt_dlp import YoutubeDL
    with YoutubeDL({"quiet": True, "no_warnings": True, "format": fmt, "noplaylist": True,
                    "socket_timeout": 30, **({"cookiefile": cookies} if cookies else {})}) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("requested_formats") or [info]
    f = next((x for x in fmts if x.get("acodec") not in (None, "none")), fmts[0])
    if not f.get("url"):
        raise RuntimeError("yt-dlp не вернул URL потока")
    return common.decode_url(f["url"], f.get("http_headers"))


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


# --- онлайн-видео и плейлисты (всё, что умеет yt-dlp)
def ytdlp_list(url):
    return yt_call(url, lambda cookies: _ytdlp_list(url, cookies))


def _ytdlp_list(url, cookies):
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True,
            "socket_timeout": 30}
    if cookies:
        opts["cookiefile"] = cookies
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("_type") != "playlist":
            title = info.get("title") or info.get("id") or "video"
            return None, [{"rel": _part(title), "title": title, "kind": "ytdlp",
                           "live_status": info.get("live_status"), "url": info.get("webpage_url") or url}]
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
                    and any(k in ie_key for k in ("tab", "playlist", "folder", "album", "channel")))
                if nested and depth < 3:
                    sub = e if e.get("_type") == "playlist" else ydl.extract_info(eurl, download=False)
                    walk(sub, f"{prefix}{_part(title)}/", depth + 1)
                elif eurl:
                    items.append({"rel": prefix + _part(title), "title": title, "kind": "ytdlp", "url": eurl,
                                  "live_status": e.get("live_status")})
                    _too_many(items)

        walk(info, "", 0)
    return info.get("title") or info.get("id"), items
