"""Result files on disk: transcripts, summaries, zips and their folders.
Layer: adapter (the file system only; the job rules decide which files and names).

Main: read_text / read_bytes / size, write_text, ensure_dir, exists / is_file / all_files,
written_since (all files exist and were modified since a time), remove_file, unique_path (time suffix
if taken, then a counter), write_zip, prune_empty_dirs (only empty folders, never the storage or a day folder).
Depends on: nothing in app (callers pass INBOX_DIR).
Easy to break: text is UTF-8 without a BOM (read_bytes is for callers that decode themselves);
remove_file and the readers raise OSError, each caller decides whether to log or ignore it.
"""

import zipfile
from datetime import datetime
from pathlib import Path


def read_text(path):
    return Path(path).read_text(encoding="utf-8")


def read_bytes(path):
    return Path(path).read_bytes()


def size(path):
    return Path(path).stat().st_size


def write_text(path, body):
    Path(path).write_text(body, encoding="utf-8")


def ensure_dir(d):
    Path(d).mkdir(parents=True, exist_ok=True)


def exists(path):
    return Path(path).exists()


def is_file(path):
    return Path(path).is_file()


def all_files(paths):
    """Every path is an existing file (True for an empty list)."""
    return all(Path(x).is_file() for x in paths)


def written_since(paths, since):
    """paths is not empty, every one is a file modified at or after the timestamp since. OSError is raised."""
    paths = [Path(x) for x in paths]
    return bool(paths) and all(p.is_file() and p.stat().st_mtime >= since for p in paths)


def remove_file(path):
    """Deletes path if it is a file; returns whether it did. OSError (file busy) is raised."""
    p = Path(path)
    if not p.is_file():
        return False
    p.unlink()
    return True


def unique_path(p: Path):
    """p if free, otherwise p with a _HHMMSS suffix before the extension; if that is taken too (two results
    with one title in one second), _HHMMSS_2, _HHMMSS_3 and so on."""
    if not p.exists():
        return p
    base = f"{p.stem}_{datetime.now():%H%M%S}"
    candidate = p.with_name(f"{base}{p.suffix}")
    n = 2
    while candidate.exists():
        candidate = p.with_name(f"{base}_{n}{p.suffix}")
        n += 1
    return candidate


def write_zip(zpath, root, files, extra=None):
    """A deflated zip of files (named relative to root), plus extra {name: text} entries."""
    root = Path(root)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(p).relative_to(root).as_posix())
        for name, text in (extra or {}).items():
            z.writestr(name, text)


def prune_empty_dirs(d, inbox_dir):
    """Delete a results folder only if no files are left in it (and its subfolders) — rmtree is not
    used: the folder may hold other files (uploads, results of other jobs).
    The storage and day folders (inbox_dir/<date>) are never deleted."""
    inbox = Path(inbox_dir).resolve()
    try:
        root = Path(d).resolve()
        if root == inbox or root.parent == inbox or inbox not in root.parents or not root.is_dir():
            return False
        for sub in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            try:
                sub.rmdir()  # only an empty one
            except OSError:
                pass
        root.rmdir()
        return True
    except OSError:
        return False
