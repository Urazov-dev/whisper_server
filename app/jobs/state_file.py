"""Job state file on disk: atomic write of the job list and reading it back after a restart.
Layer: adapter (STATE_FILE only; knows the file format, not the job rules).

Main: write_jobs(path, jobs, saved) (JSON, tmp + fsync + replace with retries), read_jobs(path) (the job list,
None if there is no file; raises on a broken file), quarantine(path) (rename a broken file to .bad).
Depends on: nothing in app.
Easy to break: the write goes through _replace (tests patch it here, never the global os.replace: background
threads save the state too); on Windows the target is briefly held by an antivirus/indexer, hence the retries.
"""
import json
import os
import time


def _replace(src, dst):
    os.replace(src, dst)


def _replace_with_retry(tmp, dst, attempts=5, pause=0.08):
    """_replace with retries: on Windows the target is briefly held by an antivirus/indexer (PermissionError,
    WinError 5/32/33). Up to ~0.3 s in total; the last error is raised."""
    for attempt in range(attempts):
        try:
            _replace(tmp, dst)
            return
        except OSError as e:
            transient = isinstance(e, PermissionError) or getattr(e, "winerror", None) in (5, 32, 33)
            if not transient or attempt == attempts - 1:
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
    """The saved job list; None if the file does not exist. A broken file (not JSON, jobs not a list) raises."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        saved = json.load(f).get("jobs", [])
    if not isinstance(saved, list):
        raise ValueError("jobs is not a list")
    return saved


def quarantine(path):
    """Renames a broken state file to <path>.bad so the next start begins clean; a failure is ignored."""
    try:
        _replace(path, path + ".bad")
    except OSError:
        pass
