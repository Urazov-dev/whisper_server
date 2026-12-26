"""app/names/safe_names.py: safe Windows file names for uploads, links and titles."""

import os

import pytest

from app.names import safe_names
from helpers import _ws_module

# ---------------------------------------------------------------- batched mode and resume after a restart


@pytest.mark.xfail(
    reason="BUG: safe_name() берёт Path(name).name, поэтому «/» в заголовке "
    "отбрасывает всё до слеша: «Курс 1/2» -> «2» (whisper_server.py:817)",
    strict=True,
)
def test_BUG_title_with_slash_keeps_its_text(_ws_module):
    assert _ws_module.safe_name("Курс 1/2") == "Курс 1_2"


@pytest.mark.xfail(
    reason="BUG: зарезервированные имена Windows (CON, NUL, COM1) не экранируются "
    "в safe_name/name_part (app/names/safe_names.py)",
    strict=True,
)
def test_BUG_windows_reserved_device_names_not_sanitized(_ws_module):
    """A folder "CON" or "NUL" cannot be created on Windows (reserved device names)."""
    for reserved in ("CON", "nul", "COM1"):
        assert _ws_module.name_part(reserved).upper() not in ("CON", "NUL", "COM1")


# ---------------------------------------------------------------- edge values


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", "audio"),
        (None, "audio"),
        ("   ", "audio"),
        (".", "audio"),
        ("..", "audio"),
        ("...", "audio"),
        (" . ", "audio"),
        ("a/../b", "b"),
        ('a<b>c:d"e|f?g*h', "a_b_c_d_e_f_g_h"),
        ("a\x00b\x1fc", "a_b_c"),
        ("talk. ", "talk"),
        ("Курс 1 — интервью.mp3", "Курс 1 — интервью.mp3"),
        ("🎧 подкаст.mp3", "🎧 подкаст.mp3"),
        ("שלום.wav", "שלום.wav"),
        ("%2e%2e%2fsecret", "%2e%2e%2fsecret"),
    ],
)
def test_safe_name_edge_values(raw, expected):
    assert safe_names.safe_name(raw) == expected


@pytest.mark.skipif(os.name != "nt", reason="Windows path rules: backslash is a separator only on Windows")
def test_safe_name_takes_last_windows_path_part():
    assert safe_names.safe_name("C:\\Users\\x\\talk.mp3") == "talk.mp3"
    assert safe_names.safe_name("dir\\talk.mp3") == "talk.mp3"


def test_name_part_cut_then_strip_leaves_no_trailing_space():
    # 120 characters end in a space after the cut: the space is removed, not left in the name
    assert safe_names.name_part("a" * 119 + " " + "b" * 50) == "a" * 119


def test_name_part_of_blank_or_dots_is_audio():
    for raw in ("", "   ", "...", ". . ."):
        assert safe_names.name_part(raw) == "audio", raw


def test_name_part_bounds_long_emoji_names_by_code_points():
    result = safe_names.name_part("🎧" * 200)
    assert len(result) == 120
    assert set(result) == {"🎧"}


@pytest.mark.parametrize(
    "raw",
    [
        'a/b\\c:d*e?f"g<h>i|j',
        "x" * 500 + "/../" + "y" * 10,
        "\x00\x01\x1f",
        "CON . ",
        "   name with trailing spaces   ",
    ],
)
def test_safe_name_and_name_part_never_return_forbidden_characters(raw):
    forbidden = set('<>:"/\\|?*') | {chr(c) for c in range(32)}
    for result in (safe_names.safe_name(raw), safe_names.name_part(raw)):
        assert not (set(result) & forbidden), result
        assert result and result == result.strip(" ."), result


@pytest.mark.parametrize("raw", ["Курс: 1/2 *final*", "  dots..  ", "🎧 a\\b", "x" * 300])
def test_safe_name_and_name_part_are_idempotent(raw):
    once = safe_names.safe_name(raw)
    assert safe_names.safe_name(once) == once
    once_part = safe_names.name_part(raw)
    assert safe_names.name_part(once_part) == once_part


def test_name_part_is_safe_name_truncated_to_120():
    raw = "ж" * 150 + ".mp3"
    assert safe_names.name_part(raw) == safe_names.safe_name(raw)[:120]
