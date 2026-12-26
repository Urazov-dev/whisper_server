"""The web page: web/index.html with the style sheets and app.js inlined into one self-contained document.
Layer: adapter (reads the files in web/).

Main: build() — the page text; index.html holds the {{INLINE_STYLE_CSS}} and {{INLINE_APP_JS}} placeholders.
Used by: app.api, which builds the page once at import (WEB_PAGE), so GET / stays a single response and no
extra HTTP routes exist.
Depends on: app.config (BASE_DIR).
Easy to break: the placeholders must stay exactly once in index.html (tests/test_web_page.py); app.js must not
contain "</script>".
"""
from app import config


def _read(name):
    return (config.BASE_DIR / "web" / name).read_text(encoding="utf-8")


_STYLES = ("tokens.css", "components.css", "style.css")   # this order: later rules use and override earlier ones


def build():
    page = _read("index.html")
    page = page.replace("{{INLINE_STYLE_CSS}}", "".join(_read(name) for name in _STYLES))
    return page.replace("{{INLINE_APP_JS}}", _read("app.js"))
