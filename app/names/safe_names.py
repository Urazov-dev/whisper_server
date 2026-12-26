"""Safe Windows file and folder names for names that come from outside (uploads, links, titles).
Layer: service (pure shared helper, no I/O; the adapters cloud / youtube / uploads and app.jobs.url_job use it).

Main: safe_name (a name without path parts or characters Windows forbids), name_part (the same, at most
120 characters). No dependencies (only pathlib).
Used by: app.files.uploads, app.sources.cloud, app.sources.youtube, app.jobs.url_job (tests read them through tests/server_facade.py).
Easy to break: every outside file name goes through safe_name / name_part (no path traversal, no forbidden
characters); known gaps: "/" in a title and CON/NUL names (xfail tests).
"""

from pathlib import Path


def safe_name(name):
    name = Path(name or "audio").name
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .") or "audio"


def name_part(name):
    """A safe Windows file/folder name, at most 120 characters."""
    return safe_name(name)[:120].strip(" .") or "audio"
