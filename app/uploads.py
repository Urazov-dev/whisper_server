"""Saving uploaded files into storage: INBOX_DIR/<date>/<safe name>.
Layer: adapter (files in INBOX_DIR).

Main: day_dir() — today's folder (created); save_upload(uf, folder, max_bytes, suffix) — copies
an UploadFile in 1 MB chunks, the name through _safe_name (+ suffix if missing), on a clash — a time suffix
(and a number); over max_bytes — the file
is deleted, UploadTooLarge. Used by: /v1/upload (audio and video) and /v1/summary/md (ready .md files).
discard(paths) — deletes files saved by a failed request; temp_upload(uf) — a temp copy in TMP_DIR for
/v1/audio/transcriptions, deleted when the block ends (extension only if plain, _temp_suffix).
Depends on: app.config (INBOX_DIR, TMP_DIR — on every call), app.sources.link_items._safe_name.
Easy to break: the file name comes from the client — only through _safe_name (no paths or forbidden characters).
"""
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from app import config
from app.sources.link_items import _safe_name

CHUNK = 1024 * 1024


class UploadTooLarge(ValueError):
    pass


def day_dir():
    d = Path(config.INBOX_DIR) / datetime.now().strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _free_path(folder, name, suffix=None):
    """Path for a new file: safe name, the required extension (a name ".md" keeps it), not taken —
    otherwise a time suffix and a number (several same-named files in one request do not overwrite each other)."""
    name = _safe_name(name)
    if suffix and not name.lower().endswith(suffix):
        name += suffix
    dst = Path(folder) / name
    stamp, k = f"{datetime.now():%H%M%S}", 1
    while dst.exists():
        dst = dst.with_name(f"{Path(name).stem}_{stamp}{'' if k == 1 else f'_{k}'}{Path(name).suffix}")
        k += 1
    return dst


def save_upload(uf, folder, max_bytes=None, suffix=None):
    dst = _free_path(folder, uf.filename, suffix)
    if max_bytes is None:
        with open(dst, "wb") as out:
            shutil.copyfileobj(uf.file, out, CHUNK)
        return dst
    size = 0
    with open(dst, "wb") as out:
        while True:
            chunk = uf.file.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                break
            out.write(chunk)
    if size > max_bytes:
        dst.unlink(missing_ok=True)
        raise UploadTooLarge(f"{uf.filename}: больше {max_bytes // CHUNK} МБ")
    return dst


def discard(paths):
    """Delete files saved by a request that failed (a missing file is not an error)."""
    for p in paths:
        Path(p).unlink(missing_ok=True)


def _temp_suffix(filename):
    """Extension for the temp file: the upload's own one only if it is plain (dot + 1-10 Latin letters/digits),
    otherwise ".bin". A client name such as "x.mp3:stream" would make an NTFS alternate stream: os.remove
    then deletes only the stream and the temp file itself stays behind. ffmpeg detects the format by content."""
    suffix = Path(filename or "audio").suffix
    return suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix) else ".bin"


class temp_upload:
    """A temp copy of an UploadFile in TMP_DIR (keeps its extension), deleted when the block ends.

    Two stages, so the caller can tell them apart: creating the object makes TMP_DIR and the empty temp
    file (a disk problem raises here); entering the block copies the upload and returns the path (a copy
    error deletes the file and raises). Usage: up = temp_upload(uf); then `with up as path: ...`."""

    def __init__(self, uf):
        self._uf = uf
        suffix = _temp_suffix(uf.filename)
        config.TMP_DIR.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=config.TMP_DIR)

    def __enter__(self):
        try:
            shutil.copyfileobj(self._uf.file, self._tmp)
            self._tmp.close()
        except BaseException:
            self._remove()
            raise
        return self._tmp.name

    def __exit__(self, *exc):
        self._remove()
        return False

    def _remove(self):
        self._tmp.close()
        try:
            os.remove(self._tmp.name)
        except OSError:
            pass
