"""Веб-страница: список задач по 20 на страницу, до 10 страниц."""
import json

import pytest

from test_summary import JOB_OK, needs_node, run_page

pytestmark = needs_node
EXPR = "JSON.stringify({rows: __api.byId.jobs.innerHTML, pages: __api.byId.pages.innerHTML})"


def jobs(n, **by_index):
    return [dict(JOB_OK, id=f"j{i}", path=f"C:/m/file{i:03d}.mp4", **by_index.get(f"i{i}", {})) for i in range(n)]


def show(ws, js, pre=""):
    out = json.loads(run_page(ws, jobs=js, expr=EXPR, pre=pre)["result"])
    names = [p[:7] for p in out["rows"].split("<tr><td>")[1:]]
    return names, out["pages"]


def expect(a, b):
    return [f"file{i:03d}" for i in range(a, b)]


@pytest.mark.parametrize("n,buttons", [(0, 0), (1, 0), (20, 0), (21, 2), (47, 3), (200, 10), (350, 10)])
def test_number_of_pages(ws, n, buttons):
    names, pages = show(ws, jobs(n))
    assert pages.count("<button") == buttons
    if n:
        assert names == expect(0, min(n, 20))
        assert pages.count("class=cur") == (1 if buttons else 0)


def test_go_to_page(ws):
    names, pages = show(ws, jobs(47), "goPage(3)")
    assert names == expect(40, 47)
    assert "class=cur onclick='goPage(3)'" in pages


@pytest.mark.parametrize("page,first", [(99, 40), (0, 0), (-5, 0)])
def test_page_out_of_range_is_clamped(ws, page, first):
    assert show(ws, jobs(47), f"goPage({page})")[0] == expect(first, min(first + 20, 47))


def test_old_jobs_beyond_ten_pages_are_not_shown(ws):
    assert show(ws, jobs(350), "goPage(10)")[0] == expect(180, 200)


def test_running_job_is_first_even_from_far_page(ws):
    names, _ = show(ws, jobs(250, i240={"status": "running", "progress": 5, "stage": ""}))
    assert names == ["file240"] + expect(0, 19)


def test_queue_after_running_in_start_order_then_finished(ws):
    q = {"status": "queued", "progress": 0}
    js = jobs(5, i0=dict(q, created="2026-12-06T12:00:00"), i1=dict(q, created="2026-12-06T11:00:00"),
              i2=dict(q, created="2026-12-06T11:00:00"), i4={"status": "running", "progress": 5, "stage": ""})
    assert show(ws, js)[0] == ["file004", "file001", "file002", "file000", "file003"]


def test_long_queue_is_never_hidden(ws):
    names, pages = show(ws, jobs(250, **{f"i{i}": {"status": "queued", "progress": 0} for i in range(250)}),
                        "goPage(13)")
    assert pages.count("<button") == 13 and names == expect(240, 250)
