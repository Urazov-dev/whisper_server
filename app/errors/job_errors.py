"""Exceptions shared by the server and the app package.
Layer: service (pure exception types and text cleanup, no I/O; adapters raise them too).

JobStopped: the user stopped a job (not an error); raised by app/jobs code and by the LLM client
(app.summary.llm), caught in app/jobs/worker.py. YtBlocked: YouTube asks to confirm this is not a bot.
JobNotFound / JobStateConflict: raised by app/jobs/transitions.py, turned into 404 / 409 by api.py.
err_text: error text without yt-dlp ANSI codes. No dependencies (only re).
Easy to break: JobStopped and YtBlocked must stay the SAME objects: app/jobs and the test facade import them
from app.errors.job_errors instead of defining them again, otherwise except JobStopped stops catching a stop from the LLM.
"""

import re


class JobStopped(Exception):
    """The user stopped the job (POST /v1/jobs/{id}/stop) — not an error."""


class YtBlocked(RuntimeError):
    """YouTube wants confirmation that the request is not from a bot: wait or refresh cookies.
    need_cookies — cookies are not connected yet (once they are, the job can be retried at once)."""

    def __init__(self, need_cookies):
        self.need_cookies = need_cookies
        super().__init__(
            "YouTube блокирует запросы, cookies не подключены"
            if need_cookies
            else "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново"
        )


class JobNotFound(LookupError):
    """No job with this id in the list (api.py answers 404)."""


class JobStateConflict(RuntimeError):
    """The action does not fit the job's status (api.py answers 409); the text is for the user."""


def err_text(e):
    """Error text without yt-dlp ANSI colour codes."""
    return re.sub(r"\x1b\[[0-9;]*m", "", str(e))
