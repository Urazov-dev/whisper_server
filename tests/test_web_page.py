"""Web page GET / : simple string checks of the markup and JS (no browser here)."""
from fastapi.routing import APIRoute


def test_root_route_returns_html_page(ws):
    routes = [r for r in ws.app.routes if isinstance(r, APIRoute) and r.path == "/"]
    assert routes and "GET" in routes[0].methods
    assert routes[0].endpoint is ws.web_page
    assert ws.web_page() == ws.WEB_PAGE  # response_class=HTMLResponse wraps the string
    assert ws.WEB_PAGE.startswith("<!DOCTYPE html>")


def test_page_has_dec_helper_using_decodeURI(ws):
    page = ws.WEB_PAGE
    assert "function dec(u)" in page
    assert "decodeURI(u)" in page
    assert "return u}" in page  # on a decoding error return the original string
    assert "esc(dec(j.path))" in page
