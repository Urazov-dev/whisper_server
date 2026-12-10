"""Pure rules for items found by a link: safe Windows file names, the media check, the item count limit.
Layer: service (pure functions, no I/O; settings are read as config.X at call time).

Main: _safe_name (a name without path parts or characters Windows forbids), _part (the same, at most 120
characters), _split_rel ('Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk')), _is_media (by extension or MIME),
_too_many (RuntimeError over URL_MAX_ITEMS).
Used by: app.sources.cloud, app.sources.youtube, app.jobs.url_job, app.files.uploads (tests read them through tests/server_facade.py).
Depends on: app.config (AUDIO_EXTS, URL_MAX_ITEMS).
Easy to break: uploaded and downloaded names come from outside: every file name goes through _safe_name / _part
(no path traversal, no forbidden characters); known gaps: "/" in a title and CON/NUL names (xfail tests).
"""
from pathlib import Path

from app import config


def _safe_name(name):
    name = Path(name or "audio").name
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "audio"


def _part(name):
    """A safe Windows file/folder name, at most 120 characters."""
    return _safe_name(name)[:120].strip(" .") or "audio"


def _is_media(name, mime=""):
    return Path(name).suffix.lower() in config.AUDIO_EXTS or (mime or "").startswith(("audio/", "video/"))


def _split_rel(rel):
    """'Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk'); the extension is cut only if it is media."""
    parts = rel.split("/")
    name = parts[-1]
    stem = Path(name).stem if Path(name).suffix.lower() in config.AUDIO_EXTS else name
    return "/".join(parts[:-1]), stem or "audio"


def _too_many(items):
    if len(items) > config.URL_MAX_ITEMS:
        raise RuntimeError(f"Больше {config.URL_MAX_ITEMS} файлов по ссылке (URL_MAX_ITEMS)")
