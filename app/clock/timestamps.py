"""Time stamps in one format for job records, the state file and result headers.
Layer: service (pure helper; reads only the system clock).

Main: now_iso() — local time as ISO 8601 to the second, e.g. 2026-12-10T20:04:13.
Used by: app.jobs (created / started / finished, the state file), app.results.render (the .md header).
Depends on: nothing in app.
Easy to break: the format is stored in jobs_state.json and sorted as text (created): keep it ISO, to the second.
"""

from datetime import datetime


def now_iso():
    return datetime.now().isoformat(timespec="seconds")
