"""app/sources/link_items.py: pure link rules — media check, relative path split, item limit."""

import pytest

from app import config
from app.sources import link_items


@pytest.mark.parametrize(
    "name,mime,expected",
    [
        ("talk.MP3", "", True),
        ("talk.txt", "audio/ogg", True),
        ("talk.txt", None, False),
        ("talk.txt", "", False),
        ("clip", "video/mp4", True),
        ("talk.mp3.exe", "", False),
        ("Лекция.opus", "", True),
    ],
)
def test_is_media_edge_values(name, mime, expected):
    assert link_items.is_media(name, mime) is expected


@pytest.mark.parametrize(
    "rel,expected",
    [
        ("Talk.MP3", ("", "Talk")),
        ("Talk.txt", ("", "Talk.txt")),
        ("a/.mp3", ("a", ".mp3")),
        ("", ("", "audio")),
        ("a/b/", ("a/b", "audio")),
        ("Курс/Лекция 1.opus", ("Курс", "Лекция 1")),
        ("Folder/Sub/Talk.mp4", ("Folder/Sub", "Talk")),
    ],
)
def test_split_rel_edge_values(rel, expected):
    assert link_items.split_rel(rel) == expected


def test_check_item_limit_boundary(monkeypatch):
    monkeypatch.setattr(config, "URL_MAX_ITEMS", 3)
    link_items.check_item_limit([])
    link_items.check_item_limit([1, 2, 3])  # exactly the limit passes
    with pytest.raises(RuntimeError, match="URL_MAX_ITEMS"):
        link_items.check_item_limit([1, 2, 3, 4])
