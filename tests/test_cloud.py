"""app/sources/cloud.py: Google Drive and Yandex Disk links and folder listings (requests faked)."""

import json
from urllib.parse import quote

import pytest
import requests

from app import config
from app.errors.job_errors import JobStopped
from app.jobs import url_job
from app.sources import cloud, download, download as src_download, youtube, youtube as src_youtube
from helpers import AUDIO, WS, dl_ctx, isolated


class _FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self.ok = status < 400
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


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
    """Fake public Disk API. nodes: path -> {'type':'dir','name','children'} or {'type':'file',...}.
    Serves pages of `page` items to check pagination. Returns the list of request parameters."""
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
        return FakeResp(
            200,
            {
                "type": "dir",
                "name": node["name"],
                "_embedded": {"items": kids[offset : offset + page], "total": len(kids), "offset": offset},
            },
        )

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


# ---------------------------------------------------------------- download adapter calls


def test_yadisk_audio_calls_patched_download_decode_url(monkeypatch):
    calls = []
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, params=None, timeout=None: _FakeResp(200, {"href": "https://dl.example.invalid/f.mp3"}),
    )
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append((url, headers)) or "PCM")
    item = {"public_key": "https://disk.yandex.ru/d/KEY", "path": "/Папка/Лекция 1.mp3"}
    assert cloud.yadisk_audio(item) == "PCM"
    assert len(calls) == 1
    url, headers = calls[0]
    assert url == "https://dl.example.invalid/f.mp3"
    assert headers == {"User-Agent": cloud.BROWSER_UA}


def test_gdrive_audio_audio_mime_goes_straight_to_download_decode_url(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cloud, "gdrive_direct", lambda fid: ("https://dl.example.invalid/g", "x.mp3", {"Cookie": "a=b"})
    )
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append((url, headers)) or "PCM")
    monkeypatch.setattr(youtube, "decode_ytdlp_pipe", lambda *a, **k: pytest.fail("pipe must not run for audio"))
    assert cloud.gdrive_audio({"id": "f1", "mime": "audio/mpeg", "url": "u"}) == "PCM"
    assert calls == [("https://dl.example.invalid/g", {"Cookie": "a=b"})]


def test_gdrive_video_pipe_failure_falls_back_to_download_decode_url(monkeypatch):
    calls = []

    def pipe_fails(*a, **k):
        raise RuntimeError("no audio-only stream")

    monkeypatch.setattr(youtube, "decode_ytdlp_pipe", pipe_fails)
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: ("https://dl.example.invalid/v", "v.mp4", {}))
    monkeypatch.setattr(download, "decode_url", lambda url, headers=None: calls.append(url) or "PCM")
    assert cloud.gdrive_audio({"id": "f2", "mime": "video/mp4", "url": "u"}) == "PCM"
    assert calls == ["https://dl.example.invalid/v"]


# ---------------------------------------------------------------- stop while a link downloads


@pytest.mark.usefixtures("isolated")
def test_gdrive_video_JobStopped_not_swallowed(monkeypatch):
    dl_ctx()
    direct_called = []
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(JobStopped()))
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: direct_called.append(fid))
    with pytest.raises(JobStopped):
        WS.gdrive_audio({"id": "f1", "mime": "video/mp4", "url": "https://drive.google.com/file/d/f1"})
    assert direct_called == []


@pytest.mark.usefixtures("isolated")
def test_gdrive_video_plain_error_uses_source_file(monkeypatch):
    dl_ctx()
    monkeypatch.setattr(src_youtube, "decode_ytdlp_pipe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(cloud, "gdrive_direct", lambda fid: ("https://x/direct", "f.mp4", {}))
    monkeypatch.setattr(src_download, "decode_url", lambda u, h=None: AUDIO)
    assert WS.gdrive_audio({"id": "f1", "mime": "video/mp4", "url": "u"}) is AUDIO


# ---------------------------------------------------------------- Yandex Disk


@pytest.mark.parametrize(
    "url, expected",
    [
        (KEY, (KEY, None)),
        (
            KEY360 + "/%D0%97%D0%B0%D0%BF%D0%B8%D1%81%D0%B8%20%D1%81%20%D0%B7%D0%B0%D0%BD%D1%8F%D1%82%D0%B8%D0%B9",
            (KEY360, "/Записи с занятий"),
        ),  # percent-encoded subfolder, 360 domain
        (KEY + "/Записи с занятий", (KEY, "/Записи с занятий")),  # raw Cyrillic with spaces
        (KEY + quote("/Лекции/Глава 1/Часть 2"), (KEY, "/Лекции/Глава 1/Часть 2")),
        (KEY + "/", (KEY, None)),
        (KEY + quote("/Папка") + "/", (KEY, "/Папка")),
        (KEY + "?w=1", (KEY, None)),
        (KEY + quote("/Папка") + "?w=1", (KEY, "/Папка")),
        (KEY + "#frag", (KEY, None)),
        (KEY + quote("/Папка") + "#x", (KEY, "/Папка")),
        ("https://disk.yandex.ru/i/KEY", ("https://disk.yandex.ru/i/KEY", None)),
        ("https://yadi.sk/d/KEY", ("https://yadi.sk/d/KEY", None)),
        ("https://yadi.sk/d/KEY/Папка", ("https://yadi.sk/d/KEY", "/Папка")),
        (KEY + "/lecture.mp3", (KEY, "/lecture.mp3")),  # a file inside a shared folder keeps its path
        ("  " + KEY + quote("/Папка") + "\n", (KEY, "/Папка")),
        ("https://example.com/page", ("https://example.com/page", None)),
        ("https://disk.yandex.ru/", ("https://disk.yandex.ru/", None)),
        ("https://disk.yandex.ru/client/disk", ("https://disk.yandex.ru/client/disk", None)),
        ("https://youtube.com/watch?v=abc", ("https://youtube.com/watch?v=abc", None)),
        ("", ("", None)),
    ],
)
def test_ya_split(url, expected):
    assert cloud._ya_split(url) == expected


def test_yadisk_re_routes_only_yandex_links(ws):
    assert cloud.YADISK_RE.match(KEY)
    assert cloud.YADISK_RE.match(KEY360 + "/x")
    assert cloud.YADISK_RE.match("https://yadi.sk/d/KEY")
    assert not cloud.YADISK_RE.match("https://example.com/disk.yandex.ru/d/KEY")


def test_list_plain_folder_sends_public_key_and_no_path(ws, monkeypatch):
    calls = install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            "/": {"type": "dir", "name": "Курс", "children": [F("a.mp3", "/a.mp3", media="audio")]},
        },
    )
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
    calls = install_disk(
        monkeypatch,
        ws,
        KEY360,
        {
            sub: {
                "type": "dir",
                "name": "Записи с занятий",
                "children": [
                    F("урок 1.mp3", sub + "/урок 1.mp3", media="audio"),
                ],
            },
        },
    )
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
    calls = install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            sub: {"type": "dir", "name": "Папка", "children": [F("a.wav", sub + "/a.wav", media="audio")]},
        },
    )
    _, items = cloud.yadisk_list(KEY + quote(sub) + "/?w=1#x")
    assert calls[0]["params"]["public_key"] == KEY
    assert calls[0]["params"]["path"] == sub
    assert [i["rel"] for i in items] == ["a.wav"]


def test_list_file_inside_shared_folder_returns_single_item(ws, monkeypatch):
    calls = install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            "/lecture 1.mp3": {"type": "file", "name": "lecture 1.mp3"},
        },
    )
    title, items = cloud.yadisk_list(KEY + "/lecture 1.mp3")
    assert title is None
    assert len(items) == 1
    assert items[0]["rel"] == "lecture 1.mp3"
    assert items[0]["public_key"] == KEY
    assert items[0]["path"] == "/lecture 1.mp3"
    assert calls[0]["params"] == {"public_key": KEY, "path": "/lecture 1.mp3", "limit": 200}


def test_list_single_file_link_i(ws, monkeypatch):
    calls = install_disk(
        monkeypatch,
        ws,
        "https://disk.yandex.ru/i/KEY",
        {
            "/": {"type": "file", "name": "record.ogg"},
        },
    )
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
    calls = install_disk(monkeypatch, ws, KEY, {sub: {"type": "dir", "name": "Тема", "children": kids}}, page=2)
    _, items = cloud.yadisk_list(KEY + quote(sub))
    assert [i["rel"] for i in items] == ["f0.mp3", "f1.mp3", "f2.mp3"]
    paged = [c for c in calls if "offset" in c["params"]]
    assert paged and all(c["params"]["path"] == sub for c in paged)


def test_list_recurses_into_subdirs_with_prefixes(ws, monkeypatch):
    nodes = {
        "/": {
            "type": "dir",
            "name": "Курс",
            "children": [
                D("Лекции", "/Лекции"),
                F("intro.mp4", "/intro.mp4", media="video"),
                F("notes.pdf", "/notes.pdf", mime="application/pdf"),
            ],
        },
        "/Лекции": {
            "type": "dir",
            "name": "Лекции",
            "children": [
                F("a.mp3", "/Лекции/a.mp3", media="audio"),
                D("Глава 1", "/Лекции/Глава 1"),
            ],
        },
        "/Лекции/Глава 1": {
            "type": "dir",
            "name": "Глава 1",
            "children": [
                F("b.wav", "/Лекции/Глава 1/b.wav", media="audio"),
            ],
        },
    }
    install_disk(monkeypatch, ws, KEY, nodes)
    _, items = cloud.yadisk_list(KEY)
    assert sorted(i["rel"] for i in items) == sorted(["intro.mp4", "Лекции/a.mp3", "Лекции/Глава 1/b.wav"])
    by_rel = {i["rel"]: i for i in items}
    assert by_rel["Лекции/Глава 1/b.wav"]["path"] == "/Лекции/Глава 1/b.wav"


def test_list_skips_non_media_files(ws, monkeypatch):
    install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            "/": {
                "type": "dir",
                "name": "R",
                "children": [
                    F("slides.pdf", "/slides.pdf", mime="application/pdf"),
                    F("photo.jpg", "/photo.jpg", media="image", mime="image/jpeg"),
                    F("readme.txt", "/readme.txt"),
                    F("real.mp3", "/real.mp3", media="audio"),
                ],
            }
        },
    )
    _, items = cloud.yadisk_list(KEY)
    assert [i["rel"] for i in items] == ["real.mp3"]


def test_list_media_detected_by_extension_or_mime_when_media_type_missing(ws, monkeypatch):
    install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            "/": {
                "type": "dir",
                "name": "R",
                "children": [
                    F("talk.m4a", "/talk.m4a"),
                    F("blob.bin", "/blob.bin", mime="audio/mpeg"),
                    F("clip.MOV", "/clip.MOV"),
                ],
            }
        },
    )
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
    install_disk(
        monkeypatch,
        ws,
        KEY,
        {
            "/": {
                "type": "dir",
                "name": "R",
                "children": [F(f"m{i}.mp3", f"/m{i}.mp3", media="audio") for i in range(3)],
            }
        },
    )
    with pytest.raises(RuntimeError, match="Больше 2"):
        cloud.yadisk_list(KEY)


def test_list_url_items_routes_yandex_subfolder_link(ws, monkeypatch):
    sub = "/Записи с занятий"
    calls = install_disk(
        monkeypatch,
        ws,
        KEY360,
        {sub: {"type": "dir", "name": "Записи с занятий", "children": [F("x.mp3", sub + "/x.mp3", media="audio")]}},
    )
    title, items = url_job.list_url_items(KEY360 + quote(sub))
    assert title == "Записи с занятий"
    assert items[0]["kind"] == "yadisk"
    assert calls[0]["params"]["public_key"] == KEY360
