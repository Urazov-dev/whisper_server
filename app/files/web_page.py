"""The web page: web/index.html with style.css and app.js inlined into one self-contained document.
Layer: adapter (reads the files in web/).

Main: build() — the page text; index.html holds the {{INLINE_STYLE_CSS}} and {{INLINE_APP_JS}} placeholders.
Used by: app.api, which builds the page once at import (WEB_PAGE), so GET / stays a single response and no
extra HTTP routes exist.
Depends on: app.config (BASE_DIR).
Easy to break: the placeholders must stay exactly once in index.html (tests/test_web_files.py); app.js must not
contain "</script>".
"""
from app import config


def _read(name):
    return (config.BASE_DIR / "web" / name).read_text(encoding="utf-8")


def build():
    page = _read("index.html")
    page = page.replace("{{INLINE_STYLE_CSS}}", _read("style.css"))
    return page.replace("{{INLINE_APP_JS}}", _read("app.js"))
