"""Web page GET / : simple string checks of the markup and JS (no browser here)."""
from fastapi.routing import APIRoute


def test_root_route_returns_html_page(ws):
    routes = [r for r in ws.app.routes if isinstance(r, APIRoute) and r.path == "/"]
    assert routes and "GET" in routes[0].methods
    assert routes[0].endpoint is ws.web_page
    assert ws.web_page() == ws.WEB_PAGE  # response_class=HTMLResponse wraps the string
    assert ws.WEB_PAGE.startswith("<!DOCTYPE html>")


def test_page_has_remove_button_markup(ws):
    page = ws.WEB_PAGE
    assert "<button class=x" in page
    assert "class=x" in page and "td class=x" in page
    assert "Удалить…" in page and "Снять из очереди" in page


def test_page_remove_button_calls_delete_endpoint(ws):
    page = ws.WEB_PAGE
    assert "function delJob(id,running)" in page
    assert 'method:"DELETE"' in page
    assert '"/v1/jobs/"+id' in page
    assert "delJob('\"+id+\"'," in page  # id (escaped with esc) and the "is the job running" flag — in onclick
    assert '(j.status=="running")+")"' in page
    assert "const id=esc(j.id)" in page
    assert "function delDo(files)" in page and "delQRun" in page  # the confirmation dialog


def test_page_shows_delete_button_for_every_status(ws):
    assert 'const x=stop+again+btn(j.status=="queued"?t("unqueue"):t("remove"),"✕"' in ws.WEB_PAGE


def test_page_has_dec_helper_using_decodeURI(ws):
    page = ws.WEB_PAGE
    assert "function dec(u)" in page
    assert "decodeURI(u)" in page
    assert "return u}" in page  # on a decoding error return the original string
    assert "esc(dec(j.path))" in page


def test_page_polls_jobs_and_escapes_helper_present(ws):
    page = ws.WEB_PAGE
    assert "function esc(s)" in page
    assert '"/v1/jobs"' in page
    assert "setInterval(poll,4000)" in page
