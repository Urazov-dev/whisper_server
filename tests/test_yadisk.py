"""Яндекс Диск: разбор ссылок (_ya_split) и обход папок (yadisk_list). requests.get подменён, сети нет."""
import json
from urllib.parse import quote

import pytest
from app import config
import requests
from app.jobs import runners
from app.sources import cloud

KEY = "https://disk.yandex.ru/d/KEY"
KEY360 = "https://disk.360.yandex.ru/d/KEY"


class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self.ok = status < 400
        self._body = body
        self.text = json.dumps(body, ensure_ascii=False)

    def json(self):
        return self._body


def F(name, path, media=None, mime=None):
    it = {"type": "file", "name": name, "path": path}
    if media:
        it["media_type"] = media
    if mime:
        it["mime_type"] = mime
    return it


def D(name, path):
    return {"type": "dir", "name": name, "path": path}


def install_disk(monkeypatch, ws, public_key, nodes, page=2):
    """Фейковое публичное API Диска. nodes: путь -> {'type':'dir','name','children'} или {'type':'file',...}.
    Отдаёт страницы по `page` элементов, чтобы проверить пагинацию. Возвращает список параметров запросов."""
    calls = []

    def fake_get(url, params=None, timeout=None):
        params = dict(params or {})
        calls.append({"url": url, "params": params})
        if url != cloud.YADISK_API or params.get("public_key") != public_key:
            return FakeResp(404, {"message": "DiskNotFoundError"})
        node = nodes.get(params.get("path") or "/")
        if node is None:
            return FakeResp(404, {"message": "DiskNotFoundError"})
        if node["type"] == "file":
            return FakeResp(200, {"type": "file", "name": node["name"]})
        offset = int(params.get("offset", 0))
        kids = node["children"]
        return FakeResp(200, {"type": "dir", "name": node["name"], "_embedded": {
            "items": kids[offset:offset + page], "total": len(kids), "offset": offset}})

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


# ---------------- _ya_split ----------------
def test_split_plain_folder(ws):
    assert cloud._ya_split(KEY) == (KEY, None)


def test_split_example_subfolder_from_360_domain(ws):
    url = KEY360 + "/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%20%D1%81%20%D0%B7%D0%B0%D0%BD%D1%8F%D1%82%D0%B8%D0%B9"
    assert cloud._ya_split(url) == (KEY360, "/Записи с занятий")


def test_split_subfolder_raw_cyrillic_with_spaces(ws):
    assert cloud._ya_split(KEY + "/Записи с занятий") == (KEY, "/Записи с занятий")


def test_split_nested_subfolders(ws):
    url = KEY + quote("/Лекции/Глава 1/Часть 2")
    assert cloud._ya_split(url) == (KEY, "/Лекции/Глава 1/Часть 2")


def test_split_trailing_slash_on_folder_gives_no_subpath(ws):
    assert cloud._ya_split(KEY + "/") == (KEY, None)


def test_split_trailing_slash_on_subfolder_is_stripped(ws):
    assert cloud._ya_split(KEY + quote("/Папка") + "/") == (KEY, "/Папка")


def test_split_query_string_on_folder(ws):
    assert cloud._ya_split(KEY + "?w=1") == (KEY, None)


def test_split_query_string_after_subfolder(ws):
    assert cloud._ya_split(KEY + quote("/Папка") + "?w=1") == (KEY, "/Папка")


def test_split_fragment(ws):
    assert cloud._ya_split(KEY + "#frag") == (KEY, None)
    assert cloud._ya_split(KEY + quote("/Папка") + "#x") == (KEY, "/Папка")


def test_split_file_link_i(ws):
    assert cloud._ya_split("https://disk.yandex.ru/i/KEY") == ("https://disk.yandex.ru/i/KEY", None)


def test_split_short_domain_yadi_sk(ws):
    assert cloud._ya_split("https://yadi.sk/d/KEY") == ("https://yadi.sk/d/KEY", None)
    assert cloud._ya_split("https://yadi.sk/d/KEY/Папка") == ("https://yadi.sk/d/KEY", "/Папка")


def test_split_file_inside_shared_folder_keeps_file_path(ws):
    assert cloud._ya_split(KEY + "/lecture.mp3") == (KEY, "/lecture.mp3")


def test_split_surrounding_whitespace_is_stripped(ws):
    assert cloud._ya_split("  " + KEY + quote("/Папка") + "\n") == (KEY, "/Папка")


@pytest.mark.parametrize("url", [
    "https://example.com/page",
    "https://disk.yandex.ru/",
    "https://disk.yandex.ru/client/disk",
    "https://youtube.com/watch?v=abc",
    "",
])
def test_split_unrelated_urls_unchanged(ws, url):
    assert cloud._ya_split(url) == (url, None)


def test_yadisk_re_routes_only_yandex_links(ws):
    assert cloud.YADISK_RE.match(KEY)
    assert cloud.YADISK_RE.match(KEY360 + "/x")
    assert cloud.YADISK_RE.match("https://yadi.sk/d/KEY")
    assert not cloud.YADISK_RE.match("https://example.com/disk.yandex.ru/d/KEY")


# ---------------- yadisk_list ----------------
def test_list_plain_folder_sends_public_key_and_no_path(ws, monkeypatch):
    calls = install_disk(monkeypatch, ws, KEY, {
        "/": {"type": "dir", "name": "Курс", "children": [F("a.mp3", "/a.mp3", media="audio")]},
    })
    title, items = cloud.yadisk_list(KEY)
    assert title == "Курс"
    assert [i["rel"] for i in items] == ["a.mp3"]
    assert all(c["params"]["public_key"] == KEY for c in calls)
    assert "path" not in calls[0]["params"]
    assert items[0]["public_key"] == KEY
    assert items[0]["path"] == "/a.mp3"


def test_list_subfolder_sends_key_without_subpath_and_path_separately(ws, monkeypatch):
    sub = "/Записи с занятий"
    url = KEY360 + quote(sub)
    calls = install_disk(monkeypatch, ws, KEY360, {
        sub: {"type": "dir", "name": "Записи с занятий", "children": [
            F("урок 1.mp3", sub + "/урок 1.mp3", media="audio"),
        ]},
    })
    title, items = cloud.yadisk_list(url)
    assert title == "Записи с занятий"
    assert calls[0]["params"]["public_key"] == KEY360
    assert calls[0]["params"]["path"] == sub
    assert "?" not in calls[0]["params"]["public_key"]
    assert all(c["params"]["public_key"] == KEY360 for c in calls)
    assert items[0]["rel"] == "урок 1.mp3"
    assert items[0]["public_key"] == KEY360
    assert items[0]["path"] == sub + "/урок 1.mp3"
    assert items[0]["url"] == KEY360 + " :: " + sub + "/урок 1.mp3"


def test_list_subfolder_with_query_and_trailing_slash(ws, monkeypatch):
    sub = "/Папка"
    calls = install_disk(monkeypatch, ws, KEY, {
        sub: {"type": "dir", "name": "Папка", "children": [F("a.wav", sub + "/a.wav", media="audio")]},
    })
    _, items = cloud.yadisk_list(KEY + quote(sub) + "/?w=1#x")
    assert calls[0]["params"]["public_key"] == KEY
    assert calls[0]["params"]["path"] == sub
    assert [i["rel"] for i in items] == ["a.wav"]


def test_list_file_inside_shared_folder_returns_single_item(ws, monkeypatch):
    calls = install_disk(monkeypatch, ws, KEY, {
        "/lecture 1.mp3": {"type": "file", "name": "lecture 1.mp3"},
    })
    title, items = cloud.yadisk_list(KEY + "/lecture 1.mp3")
    assert title is None
    assert len(items) == 1
    assert items[0]["rel"] == "lecture 1.mp3"
    assert items[0]["public_key"] == KEY
    assert items[0]["path"] == "/lecture 1.mp3"
    assert calls[0]["params"] == {"public_key": KEY, "path": "/lecture 1.mp3", "limit": 200}


def test_list_single_file_link_i(ws, monkeypatch):
    calls = install_disk(monkeypatch, ws, "https://disk.yandex.ru/i/KEY", {
        "/": {"type": "file", "name": "record.ogg"},
    })
    title, items = cloud.yadisk_list("https://disk.yandex.ru/i/KEY")
    assert title is None
    assert items[0]["rel"] == "record.ogg"
    assert items[0]["public_key"] == "https://disk.yandex.ru/i/KEY"
    assert items[0]["path"] is None
    assert "path" not in calls[0]["params"]


def test_list_pagination_collects_all_pages(ws, monkeypatch):
    kids = [F(f"n{i:02}.mp3", f"/n{i:02}.mp3", media="audio") for i in range(5)]
    calls = install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "R", "children": kids}}, page=2)
    _, items = cloud.yadisk_list(KEY)
    assert [i["rel"] for i in items] == [f"n{i:02}.mp3" for i in range(5)]
    offsets = [c["params"].get("offset") for c in calls if "offset" in c["params"]]
    assert offsets == [2, 4]


def test_list_pagination_inside_subdir(ws, monkeypatch):
    sub = "/Тема"
    kids = [F(f"f{i}.mp3", f"{sub}/f{i}.mp3", media="audio") for i in range(3)]
    calls = install_disk(monkeypatch, ws, KEY, {
        sub: {"type": "dir", "name": "Тема", "children": kids}}, page=2)
    _, items = cloud.yadisk_list(KEY + quote(sub))
    assert [i["rel"] for i in items] == ["f0.mp3", "f1.mp3", "f2.mp3"]
    paged = [c for c in calls if "offset" in c["params"]]
    assert paged and all(c["params"]["path"] == sub for c in paged)


def test_list_recurses_into_subdirs_with_prefixes(ws, monkeypatch):
    nodes = {
        "/": {"type": "dir", "name": "Курс", "children": [
            D("Лекции", "/Лекции"),
            F("intro.mp4", "/intro.mp4", media="video"),
            F("notes.pdf", "/notes.pdf", mime="application/pdf"),
        ]},
        "/Лекции": {"type": "dir", "name": "Лекции", "children": [
            F("a.mp3", "/Лекции/a.mp3", media="audio"),
            D("Глава 1", "/Лекции/Глава 1"),
        ]},
        "/Лекции/Глава 1": {"type": "dir", "name": "Глава 1", "children": [
            F("b.wav", "/Лекции/Глава 1/b.wav", media="audio"),
        ]},
    }
    install_disk(monkeypatch, ws, KEY, nodes)
    _, items = cloud.yadisk_list(KEY)
    assert sorted(i["rel"] for i in items) == sorted([
        "intro.mp4", "Лекции/a.mp3", "Лекции/Глава 1/b.wav"])
    by_rel = {i["rel"]: i for i in items}
    assert by_rel["Лекции/Глава 1/b.wav"]["path"] == "/Лекции/Глава 1/b.wav"


def test_list_skips_non_media_files(ws, monkeypatch):
    install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "R", "children": [
        F("slides.pdf", "/slides.pdf", mime="application/pdf"),
        F("photo.jpg", "/photo.jpg", media="image", mime="image/jpeg"),
        F("readme.txt", "/readme.txt"),
        F("real.mp3", "/real.mp3", media="audio"),
    ]}})
    _, items = cloud.yadisk_list(KEY)
    assert [i["rel"] for i in items] == ["real.mp3"]


def test_list_media_detected_by_extension_or_mime_when_media_type_missing(ws, monkeypatch):
    install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "R", "children": [
        F("talk.m4a", "/talk.m4a"),
        F("blob.bin", "/blob.bin", mime="audio/mpeg"),
        F("clip.MOV", "/clip.MOV"),
    ]}})
    _, items = cloud.yadisk_list(KEY)
    assert sorted(i["rel"] for i in items) == ["blob.bin", "clip.MOV", "talk.m4a"]


def test_list_empty_folder_and_missing_embedded(ws, monkeypatch):
    install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "Пусто", "children": []}})
    assert cloud.yadisk_list(KEY) == ("Пусто", [])


def test_list_missing_embedded_key_returns_empty(ws, monkeypatch):
    def fake_get(url, params=None, timeout=None):
        return FakeResp(200, {"type": "dir", "name": "X"})
    monkeypatch.setattr(requests, "get", fake_get)
    assert cloud.yadisk_list(KEY) == ("X", [])


def test_list_404_raises_runtime_error(ws, monkeypatch):
    install_disk(monkeypatch, ws, KEY, {})
    with pytest.raises(RuntimeError, match="не найден"):
        cloud.yadisk_list(KEY + quote("/Нет такой папки"))


def test_list_404_for_unknown_public_key(ws, monkeypatch):
    install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "R", "children": []}})
    with pytest.raises(RuntimeError, match="не найден"):
        cloud.yadisk_list("https://disk.yandex.ru/d/OTHER")


def test_list_other_http_error_raises_runtime_error(ws, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(500, "server broke"))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        cloud.yadisk_list(KEY)


def test_list_too_many_items_raises(ws, monkeypatch):
    monkeypatch.setattr(config, "URL_MAX_ITEMS", 2)
    install_disk(monkeypatch, ws, KEY, {"/": {"type": "dir", "name": "R", "children": [
        F(f"m{i}.mp3", f"/m{i}.mp3", media="audio") for i in range(3)]}})
    with pytest.raises(RuntimeError, match="Больше 2"):
        cloud.yadisk_list(KEY)


def test_list_url_items_routes_yandex_subfolder_link(ws, monkeypatch):
    sub = "/Записи с занятий"
    calls = install_disk(monkeypatch, ws, KEY360, {
        sub: {"type": "dir", "name": "Записи с занятий", "children": [
            F("x.mp3", sub + "/x.mp3", media="audio")]}})
    title, items = runners.list_url_items(KEY360 + quote(sub))
    assert title == "Записи с занятий"
    assert items[0]["kind"] == "yadisk"
    assert calls[0]["params"]["public_key"] == KEY360
