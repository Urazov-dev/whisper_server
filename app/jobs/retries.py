"""Retries after a lost connection: is this error worth a retry, and the retry loop with a stoppable pause.
Layer: service (retry rules; the only side effect is time.sleep in retry_pause).

Main: with_retries(fn, job, what) — up to URL_RETRIES retries, pause URL_RETRY_DELAY * attempt, job["stage"] shows
the retry; is_network_error (requests / OS errors or NETWORK_ERROR_RE on the text); retry_pause (1 s steps, "Stop"
does not wait). YtBlocked and permanent errors are raised at once.
Depends on: app.config (URL_RETRIES, URL_RETRY_DELAY as config.X), app.errors.job_errors, requests (exception types only).
Easy to break: tests patch time and retry_pause in THIS module; with_retries calls retry_pause through the
module globals, so a patch here applies.
"""

import logging
import re
import time

import requests

from app import config
from app.errors.job_errors import JobStopped, YtBlocked

log = logging.getLogger("whisper")


NETWORK_ERROR_RE = re.compile(
    r"timed? ?out|timeout|connection|connect|network|unreachable|reset by peer|broken pipe|"
    r"name resolution|getaddrinfo|resolve host|temporar|ssl|eof occurred|incomplete ?read|"
    r"i/o error|input/output error|http error 5\d\d|\b(429|500|502|503|504)\b|too many requests|"
    r"10054|10060|10061|10065|winerror 121",
    re.I,
)


def is_network_error(e):
    """Looks like a lost connection (worth retrying), not a permanent error (deleted video,
    unsupported link, no ffmpeg, too many files) — those do not wait 30+60+90 s."""
    if isinstance(e, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
        return True
    return bool(NETWORK_ERROR_RE.search(f"{type(e).__name__}: {e}"))


def retry_pause(job, delay):
    """Pause before a retry in 1 s steps: "Stop" does not wait for it to end."""
    left = delay
    while left > 0:
        if job.get("stop_requested"):
            raise JobStopped()
        step = min(1.0, left)
        time.sleep(step)
        left -= step
    if job.get("stop_requested"):
        raise JobStopped()


def with_retries(fn, job, what):
    """Lost connection: retry fn() up to URL_RETRIES times with a growing pause (30, 60, 90 s)."""
    for attempt in range(config.URL_RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= config.URL_RETRIES or isinstance(e, YtBlocked) or not is_network_error(e):
                raise
            delay = config.URL_RETRY_DELAY * (attempt + 1)
            log.warning(
                "job %s: %s failed (%s), retry %d/%d in %.0fs",
                job["id"],
                what,
                str(e)[:200],
                attempt + 1,
                config.URL_RETRIES,
                delay,
            )
            job["stage"] = f"нет связи? повтор {attempt + 1}/{config.URL_RETRIES} через {delay:.0f} с: {what}"
            retry_pause(job, delay)
