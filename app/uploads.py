"""Сохранение загруженных файлов в хранилище: INBOX_DIR/<дата>/<безопасное имя>.

Главное: day_dir() — папка сегодняшнего дня (создаётся); save_upload(uf, folder, max_bytes=None) — копирует
UploadFile кусками по 1 МБ, имя через _safe_name, при совпадении — суффикс времени; больше max_bytes — файл
удаляется, UploadTooLarge. Используют: /v1/upload (аудио и видео) и /v1/summary/md (готовые .md).
Зависимости: app.config (INBOX_DIR — при каждом вызове), app.sources.common._safe_name.
Легко сломать: имя файла приходит от клиента — только через _safe_name (без путей и запрещённых символов).
"""
import shutil
from datetime import datetime
from pathlib import Path

from app import config
from app.sources.common import _safe_name

CHUNK = 1024 * 1024


class UploadTooLarge(ValueError):
    pass


def day_dir():
    d = Path(config.INBOX_DIR) / datetime.now().strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_upload(uf, folder, max_bytes=None):
    dst = Path(folder) / _safe_name(uf.filename)
    if dst.exists():
        dst = dst.with_name(f"{dst.stem}_{datetime.now():%H%M%S}{dst.suffix}")
    if max_bytes is None:
        with open(dst, "wb") as out:
            shutil.copyfileobj(uf.file, out, CHUNK)
        return dst
    size = 0
    with open(dst, "wb") as out:
        while True:
            chunk = uf.file.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                break
            out.write(chunk)
    if size > max_bytes:
        dst.unlink(missing_ok=True)
        raise UploadTooLarge(f"{uf.filename}: больше {max_bytes // CHUNK} МБ")
    return dst
