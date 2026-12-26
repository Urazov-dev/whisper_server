"""whisper.env next to the server: KEY=VALUE lines into os.environ before app.config reads them.
Layer: adapter (one file and the process environment; no app.config import: it runs before settings exist).

Main: load_env_file(path) — missing file ignored; UTF-8 with or without BOM; blank lines, lines starting with #
and lines without "=" skipped; surrounding spaces and double quotes stripped.
Used by: whisper_server.prepare(). Depends on: nothing in app.
Easy to break: environment variables win (setdefault, also when set to ""); a comment after a value is part of it.
"""

import os


def load_env_file(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))
