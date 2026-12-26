"""Pure rules for items found by a link: the media check, the item count limit, splitting an item path.
Layer: service (pure shared helper, no I/O: the adapters cloud / youtube may use it; settings as config.X).

Main: split_rel ('Folder/Sub/Talk.mp4' -> ('Folder/Sub', 'Talk')), is_media (by extension or MIME),
check_item_limit (RuntimeError over URL_MAX_ITEMS). Safe file names live in app.names.safe_names.
Used by: app.sources.cloud, app.sources.youtube, app.jobs.url_job (tests read them through tests/server_facade.py).
Depends on: app.config (AUDIO_EXTS, URL_MAX_ITEMS).
"""

from pathlib import Path

from app import config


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
