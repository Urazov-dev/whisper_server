"""Job state file on disk: atomic write of the job list and reading it back after a restart.
Layer: adapter (STATE_FILE only; knows the file format, not the job rules).

Main: write_jobs(path, jobs, saved) (JSON, tmp + fsync + replace with retries), read_jobs(path) (the job list,
None if there is no file; reads with retries; ValueError on a broken file, OSError on an unreadable one), quarantine(path) (rename a broken file to .bad),
set_aside(path) (rename an unreadable file to a free .locked-<time> name before the first save).
Depends on: nothing in app.
Easy to break: the write goes through _replace (tests patch it here, never the global os.replace: background
threads save the state too); on Windows the target is briefly held by an antivirus/indexer, hence the retries.
"""

import json
import os
import time
from datetime import datetime


def _replace(src, dst):
    os.replace(src, dst)


def _transient(e):
    """A file briefly held by an antivirus/indexer: PermissionError or WinError 5/32/33."""
    return isinstance(e, PermissionError) or getattr(e, "winerror", None) in (5, 32, 33)


def _replace_with_retry(tmp, dst, attempts=5, pause=0.08):
    """_replace with retries: on Windows the target is briefly held by an antivirus/indexer. Up to ~0.3 s in
    total; the last error is raised."""
    for attempt in range(attempts):
        try:
            _replace(tmp, dst)
            return
        except OSError as e:
            if not _transient(e) or attempt == attempts - 1:
                raise
            time.sleep(pause)


def _read_text(path):
    with open(path, encoding="utf-8-sig") as f:  # a file saved by Notepad may start with a BOM
        return f.read()


def _read_with_retry(path, attempts=10, pause=0.2):
    """_read_text with retries while the file is held (up to ~2 s: this runs once at start); the last error
    is raised."""
    for attempt in range(attempts):
        try:
            return _read_text(path)
        except OSError as e:
            if not _transient(e) or attempt == attempts - 1:
                raise
            time.sleep(pause)


def write_jobs(path, jobs, saved):
    """Writes {"version": 1, "saved": saved, "jobs": jobs} to path atomically. Errors are raised."""
    data = json.dumps({"version": 1, "saved": saved, "jobs": jobs}, ensure_ascii=False)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp, path)


def read_jobs(path):
    """The saved job list; None if the file does not exist. A broken file (not UTF-8, not JSON, not an object,
    jobs not a list) raises ValueError; a file that cannot be read (still held after the retries) raises OSError."""
    if not os.path.isfile(path):
        return None
    data = json.loads(_read_with_retry(path))
    if not isinstance(data, dict):
        raise ValueError("state is not a JSON object")
    saved = data.get("jobs", [])
    if not isinstance(saved, list):
        raise ValueError("jobs is not a list")
    return saved


def set_aside(path):
    """Renames a state file that could not be read to <path>.locked-<YYYYmmdd-HHMMSS> (a free name: _2, _3 if
    taken; with retries) so a new save does not overwrite the jobs in it. Returns the new path, None if there is
    no file; OSError if the file is still held."""
    if not os.path.exists(path):
        return None
    base = f"{path}.locked-{datetime.now():%Y%m%d-%H%M%S}"
    dst, n = base, 2
    while os.path.exists(dst):
        dst, n = f"{base}_{n}", n + 1
    _replace_with_retry(path, dst)
    return dst


def quarantine(path):
    """Renames a broken state file to <path>.bad so the next start begins clean; a failure is ignored."""
    try:
        _replace(path, path + ".bad")
    except OSError:
        pass
