"""Cloud links: Google Drive (file/folder) and Yandex Disk (file/folder with subfolders), choosing the source by link.
Layer: adapter (Google Drive and Yandex Disk HTTP APIs; list_url_items picks the source).

Main: list_url_items (link -> title and items: Drive, Yandex Disk or yt-dlp), gdrive_direct
(direct URL, bypassing the "could not scan for viruses" page), gdrive_folder/_gdrive_listing, gdrive_audio,
yadisk_list/_ya_split/_ya_get, yadisk_audio. Public APIs without keys.
Depends on: app.sources.download, app.sources.link_items, app.sources.youtube, app.names.safe_names, app.errors.job_errors, requests.
Easy to break: decode_url and decode_ytdlp_pipe are called as download.decode_url / youtube.decode_ytdlp_pipe
(tests patch them in those modules); gdrive_direct and ytdlp_list — here/in youtube, patch in the owner module.
"""

import html as htmllib
import logging
import re
import urllib.parse

import requests

from app.errors.job_errors import JobStopped
from app.names.safe_names import name_part
from app.sources import download, youtube
from app.sources.download import BROWSER_UA, HTTP_TIMEOUT
from app.sources.link_items import check_item_limit, is_media

log = logging.getLogger("whisper")


GDRIVE_FOLDER_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders/|embeddedfolderview\?(?:[^#]*&)?id=)([\w-]{20,})"
)
GDRIVE_FILE_RE = re.compile(
    r"(?:drive|docs)\.google\.com/(?:file/d/|open\?(?:[^#]*&)?id=|uc\?(?:[^#]*&)?id=)([\w-]{20,})"
    r"|drive\.usercontent\.google\.com/download\?(?:[^#]*&)?id=([\w-]{20,})"
)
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
    """(direct URL of the original file, file name, headers) — bypassing the "could not scan for viruses" page."""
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
        form = page[tag.end() : page.find("</form>", tag.end())]
        params = {k: htmllib.unescape(v) for k, v in re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form)}
        url = action + ("&" if "?" in action else "?") + urllib.parse.urlencode(params)
    raise RuntimeError("Google Drive: не удалось подтвердить скачивание")


GDRIVE_ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-([\w-]+)".*?<a href="([^"]*)".*?'
    r'<div class="flip-entry-list-icon"><img src="([^"]*)".*?<div class="flip-entry-title">(.*?)</div>',
    re.S,
)


def _gdrive_listing(folder_id):
    """(folder title, [(id, name, mime by icon, is_folder)]) — from the embeddedfolderview page
    (public, no key; the internal Drive API yt-dlp uses answers 400)."""
    r = requests.get(
        "https://drive.google.com/embeddedfolderview",
        params={"id": folder_id},
        headers={"User-Agent": BROWSER_UA},
        timeout=HTTP_TIMEOUT,
    )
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
    """Recursive list of media in a public Google Drive folder (subfolders -> paths like 'A/B/file')."""
    title, entries = _gdrive_listing(fid)
    items, seen = [], {fid}

    def walk(entries, prefix, depth):
        for iid, name, mime, is_dir in entries:
            name = name_part(name or iid)
            if is_dir:
                if iid not in seen and depth < 30:
                    seen.add(iid)
                    walk(_gdrive_listing(iid)[1], f"{prefix}{name}/", depth + 1)
            elif is_media(name, mime):
                items.append(
                    {
                        "rel": prefix + name,
                        "kind": "gdrive",
                        "id": iid,
                        "mime": mime,
                        "url": f"https://drive.google.com/file/d/{iid}",
                    }
                )
                check_item_limit(items)

    walk(entries, "", 0)
    return title, items


def gdrive_audio(item):
    # video: first only the audio track from Drive transcodes (little traffic), otherwise the original file
    if not item.get("mime", "").startswith("audio/"):
        try:
            return youtube.decode_ytdlp_pipe(item["url"], "bestaudio")
        except JobStopped:
            raise
        except Exception as e:
            log.info("Drive audio-only stream unavailable (%s), using source file", str(e)[:200])
    u, _name, hdrs = gdrive_direct(item["id"])
    return download.decode_url(u, hdrs)


# --- Yandex Disk (public API, no key)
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
    """A link to a subfolder inside a public folder (…/d/<key>/Folder/Sub) -> (folder link, '/Folder/Sub').
    The Yandex API takes the path only as a separate parameter; such a link as a whole gives 404."""
    m = YADISK_SUB_RE.match(url.strip())
    if not m:
        return url, None
    sub = urllib.parse.unquote(m.group(2) or "").rstrip("/")
    return m.group(1), (sub or None)


def yadisk_list(url):
    url, start = _ya_split(url)
    root = _ya_get("", url, start, limit=200)
    if root.get("type") == "file":
        return None, [
            {
                "rel": name_part(root["name"]),
                "kind": "yadisk",
                "public_key": url,
                "path": start,
                "url": url + (start or ""),
            }
        ]
    items = []

    def walk(path, prefix, data, depth):
        offset = 0
        while True:
            emb = data.get("_embedded") or {}
            batch = emb.get("items") or []
            for it in batch:
                name = name_part(it["name"])
                if it["type"] == "dir":
                    if depth < 30:
                        walk(it["path"], f"{prefix}{name}/", _ya_get("", url, it["path"], limit=200), depth + 1)
                elif it.get("media_type") in ("video", "audio") or is_media(name, it.get("mime_type")):
                    items.append(
                        {
                            "rel": prefix + name,
                            "kind": "yadisk",
                            "public_key": url,
                            "path": it["path"],
                            "url": f"{url} :: {it['path']}",
                        }
                    )
                    check_item_limit(items)
            offset += len(batch)
            if not batch or offset >= emb.get("total", 0):
                return
            data = _ya_get("", url, path, limit=200, offset=offset)

    walk(start or "/", "", root, 0)
    return root.get("name"), items


def yadisk_audio(item):
    # the download link lives for a limited time, so it is fetched right before processing
    href = _ya_get("/download", item["public_key"], item["path"])["href"]
    return download.decode_url(href, {"User-Agent": BROWSER_UA})


def list_url_items(url):
    """(title, [items]); item: rel (path with subfolders), kind, url and download data."""
    m = GDRIVE_FOLDER_RE.search(url)
    if m:
        return gdrive_folder(m.group(1), url)
    m = GDRIVE_FILE_RE.search(url)
    if m:
        fid = m.group(1) or m.group(2)
        _u, name, _h = gdrive_direct(fid)
        return None, [
            {
                "rel": name_part(name),
                "kind": "gdrive",
                "id": fid,
                "mime": "",
                "url": f"https://drive.google.com/file/d/{fid}",
            }
        ]
    if YADISK_RE.match(url):
        return yadisk_list(url)
    return youtube.ytdlp_list(url)
