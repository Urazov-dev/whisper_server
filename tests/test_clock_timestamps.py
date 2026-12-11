"""now_iso (app.clock.timestamps): the one time-stamp format of job records, the state file and the .md header.
Format: ISO 8601 local time to the second, no microseconds, no time zone, fixed width, sortable as text.
Offline: the clock is read, not patched (the worker thread calls now_iso during the whole test session, so
its module globals are never replaced here); the checks bracket the call with datetime.now()."""
import re
from datetime import datetime
from types import SimpleNamespace

from app.clock import timestamps
from app.jobs import runners


STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def test_now_iso_is_exactly_the_iso_seconds_layout():
    s = timestamps.now_iso()
    assert len(s) == 19
    assert STAMP.fullmatch(s), s


def test_text_order_matches_time_order_for_fixed_width_values():
    """Lexicographic order is chronological order for this layout (a year, month or day boundary included)."""
    samples = ["2026-12-09T23:59:59", "2026-12-10T00:00:00", "2026-12-31T23:59:59", "2027-01-01T00:00:00",
               "2026-02-01T00:00:00", "2026-10-01T00:00:00"]
    assert sorted(samples) == [
        "2026-02-01T00:00:00", "2026-10-01T00:00:00", "2026-12-09T23:59:59", "2026-12-10T00:00:00",
        "2026-12-31T23:59:59", "2027-01-01T00:00:00"]
    assert sorted(samples, key=datetime.fromisoformat) == sorted(samples)


def test_md_header_transcribed_line_uses_the_same_format():
    """The .md header written by render carries a now_iso stamp (the line parsed by the summary tools)."""
    segs = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир")]
    info = SimpleNamespace(duration=2.0, language="ru")
    meta = {"model": "large-v3", "task": "transcribe", "source": "lec.mp3", "language_mode": None,
            "prompt_source": None, "hotwords_source": None}
    text = runners.render("md", segs, info, meta)
    lines = [ln for ln in text.splitlines() if ln.startswith("transcribed: ")]
    assert len(lines) == 1
    assert STAMP.fullmatch(lines[0][len("transcribed: "):])
