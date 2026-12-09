"""Облачные ссылки: Google Drive (файл/папка) и Яндекс Диск (файл/папка с подпапками), выбор источника по ссылке.

Главное: list_url_items (ссылка -> название и элементы: Drive, Яндекс Диск или yt-dlp), gdrive_direct
(прямой URL с обходом страницы «не проверено на вирусы»), gdrive_folder/_gdrive_listing, gdrive_audio,
yadisk_list/_ya_split/_ya_get, yadisk_audio. Публичные API без ключей.
Зависимости: app.sources.common, app.sources.youtube, app.errors, requests.
Легко сломать: decode_url и decode_ytdlp_pipe вызываются как common.decode_url / youtube.decode_ytdlp_pipe
(тесты подменяют их в тех модулях); gdrive_direct и ytdlp_list — здесь/в youtube, подмена в модуле-владельце.
"""
import html as htmllib
import logging
import re
import urllib.parse

import requests

from app.errors import JobStopped
from app.sources import common, youtube
from app.sources.common import BROWSER_UA, HTTP_TIMEOUT, _is_media, _part, _too_many

log = logging.getLogger("whisper")


GDRIVE_FOLDER_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders/|embeddedfolderview\?(?:[^#]*&)?id=)([\w-]{20,})")
GDRIVE_FILE_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:file/d/|open\?(?:[^#]*&)?id=|uc\?(?:[^#]*&)?id=)([\w-]{20,})"
    r"|drive\.usercontent\.google\.com/download\?(?:[^#]*&)?id=([\w-]{20,})")
YADISK_RE = re.compile(r"https?://(?:disk\.yandex\.[a-z]+|disk\.360\.yandex\.[a-z]+|yadi\.sk)/", re.I)
YADISK_API = "https://cloud-api.yandex.net/v1/disk/public/resources"
GDRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"


# --- Google Drive
def _cd_filename(cd):
    m = re.search(r"filename\*=(?:UTF-8|utf-8)''([^;]+)", cd)
    if m:
        return urllib.parse.unquote(m.group(1).strip().strip('"'))
    m = re.search(r'filename="?([^";]+)"?', cd)
    return m.group(1).strip() if m else None


def gdrive_direct(fid):
    """(прямой URL исходного файла, имя файла, заголовки) — с обходом страницы «не удалось проверить на вирусы»."""
    s = requests.Session()
    s.headers["User-Agent"] = BROWSER_UA
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    for _ in range(2):
        r = s.get(url, stream=True, timeout=HTTP_TIMEOUT)
        cd = r.headers.get("Content-Disposition", "")
        if r.ok and cd:
            r.close()
            cookie = "; ".join(f"{c.name}={c.value}" for c in s.cookies)
            hdrs = {"User-Agent": BROWSER_UA, **({"Cookie": cookie} if cookie else {})}
            return r.url, _cd_filename(cd) or fid, hdrs
        page = r.text
        r.close()
        tag = re.search(r'<form\b[^>]*id="download-form"[^>]*>', page)
        if not tag:
            if r.status_code in (403, 404) or "ServiceLogin" in page or "accounts.google.com" in r.url:
                raise RuntimeError("Google Drive: нет доступа к файлу — нужен доступ «Все, у кого есть ссылка»")
            raise RuntimeError(f"Google Drive: не удалось получить файл (HTTP {r.status_code})")
        action = htmllib.unescape(re.search(r'action="([^"]+)"', tag.group(0)).group(1))
        form = page[tag.end():page.find("</form>", tag.end())]
        params = {k: htmllib.unescape(v) for k, v in
                  re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form)}
        url = action + ("&" if "?" in action else "?") + urllib.parse.urlencode(params)
    raise RuntimeError("Google Drive: не удалось подтвердить скачивание")


GDRIVE_ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-([\w-]+)".*?<a href="([^"]*)".*?'
    r'<div class="flip-entry-list-icon"><img src="([^"]*)".*?<div class="flip-entry-title">(.*?)</div>', re.S)


def _gdrive_listing(folder_id):
    """(название папки, [(id, имя, mime по иконке, это_папка)]) — со страницы embeddedfolderview
    (публичная, без ключа; внутреннее API Drive, которым пользуется yt-dlp, отвечает 400)."""
    r = requests.get("https://drive.google.com/embeddedfolderview", params={"id": folder_id},
                     headers={"User-Agent": BROWSER_UA}, timeout=HTTP_TIMEOUT)
    if r.status_code in (403, 404) or "flip-entries" not in r.text:
        raise RuntimeError("Google Drive: папка недоступна — нужен доступ «Все, у кого есть ссылка»")
    m = re.search(r"<title>(.*?)</title>", r.text, re.S)
    title = htmllib.unescape(m.group(1)).strip() if m else folder_id
    entries = []
    for iid, href, icon, name in GDRIVE_ENTRY_RE.findall(r.text):
        mt = re.search(r"/type/([^?\"]+)", icon)
        mime = urllib.parse.unquote(mt.group(1)) if mt else ""
        is_dir = "/folders/" in href or mime == GDRIVE_FOLDER_MIME
        entries.append((iid, htmllib.unescape(name).strip(), mime, is_dir))
    return title, entries


def gdrive_folder(fid, url):
    """Рекурсивный список медиа в публичной папке Google Drive (подпапки -> пути вида 'A/B/файл')."""
    title, entries = _gdrive_listing(fid)
    items, seen = [], {fid}

    def walk(entries, prefix, depth):
        for iid, name, mime, is_dir in entries:
            name = _part(name or iid)
            if is_dir:
                if iid not in seen and depth < 30:
                    seen.add(iid)
                    walk(_gdrive_listing(iid)[1], f"{prefix}{name}/", depth + 1)
            elif _is_media(name, mime):
                items.append({"rel": prefix + name, "kind": "gdrive", "id": iid, "mime": mime,
                              "url": f"https://drive.google.com/file/d/{iid}"})
                _too_many(items)

    walk(entries, "", 0)
    return title, items


def gdrive_audio(item):
    # видео: сначала только звуковая дорожка из транскодов Drive (мало трафика), иначе исходный файл
    if not item.get("mime", "").startswith("audio/"):
        try:
            return youtube.decode_ytdlp_pipe(item["url"], "bestaudio")
        except JobStopped:
            raise
        except Exception as e:
            log.info("Drive audio-only stream unavailable (%s), using source file", str(e)[:200])
    u, _name, hdrs = gdrive_direct(item["id"])
    return common.decode_url(u, hdrs)


# --- Яндекс Диск (публичное API, без ключа)
def _ya_get(endpoint, public_key, path=None, **params):
    params = {"public_key": public_key, **params}
    if path:
        params["path"] = path
    r = requests.get(YADISK_API + endpoint, params=params, timeout=HTTP_TIMEOUT)
    if r.status_code == 404:
        raise RuntimeError("Яндекс Диск: ресурс не найден или ссылка закрыта")
    if not r.ok:
        raise RuntimeError(f"Яндекс Диск: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


YADISK_SUB_RE = re.compile(r"^(https?://[^/]+/(?:d|i)/[^/?#]+)(/[^?#]*)?")


def _ya_split(url):
    """Ссылка на подпапку внутри публичной папки (…/d/<ключ>/Папка/Подпапка) -> (ссылка на папку, '/Папка/Подпапка').
    API Яндекса принимает путь только отдельным параметром; целиком такая ссылка даёт 404."""
    m = YADISK_SUB_RE.match(url.strip())
    if not m:
        return url, None
    sub = urllib.parse.unquote(m.group(2) or "").rstrip("/")
    return m.group(1), (sub or None)


def yadisk_list(url):
    url, start = _ya_split(url)
    root = _ya_get("", url, start, limit=200)
    if root.get("type") == "file":
        return None, [{"rel": _part(root["name"]), "kind": "yadisk", "public_key": url, "path": start,
                       "url": url + (start or "")}]
    items = []

    def walk(path, prefix, data, depth):
        offset = 0
        while True:
            emb = data.get("_embedded") or {}
            batch = emb.get("items") or []
            for it in batch:
                name = _part(it["name"])
                if it["type"] == "dir":
                    if depth < 30:
                        walk(it["path"], f"{prefix}{name}/", _ya_get("", url, it["path"], limit=200), depth + 1)
                elif it.get("media_type") in ("video", "audio") or _is_media(name, it.get("mime_type")):
                    items.append({"rel": prefix + name, "kind": "yadisk", "public_key": url,
                                  "path": it["path"], "url": f"{url} :: {it['path']}"})
                    _too_many(items)
            offset += len(batch)
            if not batch or offset >= emb.get("total", 0):
                return
            data = _ya_get("", url, path, limit=200, offset=offset)

    walk(start or "/", "", root, 0)
    return root.get("name"), items


def yadisk_audio(item):
    # ссылка на скачивание живёт ограниченное время, поэтому берём её прямо перед обработкой
    href = _ya_get("/download", item["public_key"], item["path"])["href"]
    return common.decode_url(href, {"User-Agent": BROWSER_UA})


def list_url_items(url):
    """(название, [элементы]); элемент: rel (путь с подпапками), kind, url и данные для скачивания."""
    m = GDRIVE_FOLDER_RE.search(url)
    if m:
        return gdrive_folder(m.group(1), url)
    m = GDRIVE_FILE_RE.search(url)
    if m:
        fid = m.group(1) or m.group(2)
        _u, name, _h = gdrive_direct(fid)
        return None, [{"rel": _part(name), "kind": "gdrive", "id": fid, "mime": "",
                       "url": f"https://drive.google.com/file/d/{fid}"}]
    if YADISK_RE.match(url):
        return yadisk_list(url)
    return youtube.ytdlp_list(url)
