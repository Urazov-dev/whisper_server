"""Local audio files on the server disk: what a path is, the audio files of a folder, hint files next to the audio.
Layer: adapter (file system reads).

Main: path_kind(path) — "dir", "file" or None (missing or blank — pass the raw string, not Path("")); audio_files(folder, recursive, exts) — sorted files of the
folder (with subfolders if recursive) whose lowercased suffix is in exts; find_hint(start_dir, stop_dir, filename) —
a hint file (whisper_prompt.txt / whisper_hotwords.txt) in the audio folder or above, not above stop_dir.
Used by: app.api (path_kind), app.jobs.local_submit.
Depends on: nothing from app.* (extensions and file names are passed in).
Easy to break: find_hint must not climb above stop_dir (the request folder); hint files are read as utf-8-sig (a BOM
from Notepad) and their whitespace is collapsed into single spaces.
"""
from pathlib import Path


def path_kind(path):
    if not str(path).strip():  # Path("") is "." — an empty request path must not mean the server's working folder
        return None
    p = Path(path)
    if not p.exists():
        return None
    return "dir" if p.is_dir() else "file"


def audio_files(folder, recursive, exts):
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in Path(folder).glob(pattern) if p.is_file() and p.suffix.lower() in exts)


def find_hint(start_dir, stop_dir, filename):
    """Looks for a hint file in the audio folder and above, but not above stop_dir (the request folder)."""
    d = Path(start_dir)
    stop = Path(stop_dir) if stop_dir else d
    while True:
        f = d / filename
        if f.is_file():
            text = " ".join(f.read_text(encoding="utf-8-sig").split())
            return (text or None), str(f)
        if d == stop or d.parent == d:
            return None, None
        d = d.parent
