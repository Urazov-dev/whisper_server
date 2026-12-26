"""app/files/web_page.py: the page is built from web/ into one document."""
import importlib
from pathlib import Path

from app import config
from app.files import web_page


def test_build_equals_api_web_page_constant(ws):
    api = importlib.import_module("app.api")
    assert web_page.build() == api.WEB_PAGE == ws.WEB_PAGE


def test_build_is_independent_of_cwd(tmp_path, monkeypatch):
    expected = web_page.build()
    monkeypatch.chdir(tmp_path)                            # no web/ folder here: paths come from BASE_DIR
    assert web_page.build() == expected


def test_build_inlines_css_and_js_and_no_placeholders_left():
    page = web_page.build()
    base = Path(config.BASE_DIR) / "web"
    styles = [(base / n).read_text(encoding="utf-8") for n in ("tokens.css", "components.css", "style.css")]
    assert "".join(styles) in page                                # all three, tokens first
    assert (base / "app.js").read_text(encoding="utf-8") in page
    assert "{{INLINE_STYLE_CSS}}" not in page and "{{INLINE_APP_JS}}" not in page
