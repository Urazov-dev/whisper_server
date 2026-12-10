"""Pure rules for items found by a link: safe Windows file names, the media check, the item count limit.
Layer: service (pure shared helper, no I/O: the adapters cloud / youtube / uploads may use it; settings as config.X).

Main: safe_name (a name without path parts or characters Windows forbids), name_part (the same, at most 120
characters), split_rel ('Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk')), is_media (by extension or MIME),
check_item_limit (RuntimeError over URL_MAX_ITEMS).
Used by: app.sources.cloud, app.sources.youtube, app.jobs.url_job, app.files.uploads (tests read them through tests/server_facade.py).
Depends on: app.config (AUDIO_EXTS, URL_MAX_ITEMS).
Easy to break: uploaded and downloaded names come from outside: every file name goes through safe_name / name_part
(no path traversal, no forbidden characters); known gaps: "/" in a title and CON/NUL names (xfail tests).
"""
from pathlib import Path

from app import config


def safe_name(name):
    name = Path(name or "audio").name
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "audio"


def name_part(name):
    """A safe Windows file/folder name, at most 120 characters."""
    return safe_name(name)[:120].strip(" .") or "audio"


def is_media(name, mime=""):
    return Path(name).suffix.lower() in config.AUDIO_EXTS or (mime or "").startswith(("audio/", "video/"))


def split_rel(rel):
    """'Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk'); the extension is cut only if it is media."""
    parts = rel.split("/")
    name = parts[-1]
    stem = Path(name).stem if Path(name).suffix.lower() in config.AUDIO_EXTS else name
    return "/".join(parts[:-1]), stem or "audio"


def check_item_limit(items):
    if len(items) > config.URL_MAX_ITEMS:
        raise RuntimeError(f"Больше {config.URL_MAX_ITEMS} файлов по ссылке (URL_MAX_ITEMS)")
