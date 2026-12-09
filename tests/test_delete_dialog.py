"""The ✕ dialog on the web page: <dialog id=deldlg> with three buttons, DELETE requests and i18n.

Runs in node with the mini-DOM from test_summary.run_page. showModal/close stubs are in the pre-code:
the fake DOM has no dialog, so open/close are only recorded in __api.log."""
import json

import pytest

from test_summary import JOB_OK, needs_node, run_page

SETUP = """
__api.log = [];
(() => {
  const d = __api.byId.deldlg;
  d.showModal = () => { __api.log.push('open'); d.open = true; };
  d.close = () => { __api.log.push('close'); d.open = false; };
})();
"""


def job(status, jid="x1", **kw):
    return dict(json.loads(json.dumps(JOB_OK)), id=jid, status=status, **kw)


def deletes(out):
    return [f for f in out["fetches"] if f["method"] == "DELETE"]


def result(out):
    return json.loads(out["result"])


def i18n_js(key):
    return f"__api.all.find((e) => e.dataset.i18n === {json.dumps(key)}).textContent"


# ---------------------------------------------------------------- markup (strings)

def test_dialog_markup_before_script_with_three_actions(ws):
    page = ws.WEB_PAGE
    dlg = page.index("<dialog id=deldlg>")
    assert dlg < page.index("<script>"), "диалог должен быть в разметке до скрипта"
    assert page.index("</dialog>") < page.index("<script>")
    assert 'onclick="delDo(true)" data-i18n=delFiles' in page
    assert 'onclick="delDo(false)" data-i18n=delList' in page
    assert 'onclick="delDo(null)" data-i18n=delCancel' in page


def test_dialog_css_and_danger_button_present(ws):
    assert "dialog{" in ws.WEB_PAGE and "button.danger{" in ws.WEB_PAGE


def test_i18n_keys_exist_in_both_languages(ws):
    en_block, ru_block = ws.WEB_PAGE.split("ru:{", 1)
    for key in ("delQ", "delQRun", "delFiles", "delList", "delCancel"):
        assert f"{key}:" in en_block and f"{key}:" in ru_block


# ---------------------------------------------------------------- ✕ in the table

@pytest.mark.parametrize("status", ["done", "stopped", "error", "queued", "running"])
@needs_node
def test_delete_button_on_every_status_with_running_flag(ws, status):
    out = run_page(ws, jobs=[job(status)], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")
    html = json.loads(out["result"])["j"]
    flag = "true" if status == "running" else "false"
    assert f"onclick=\"delJob('x1',{flag})\">✕</button>" in html


@needs_node
def test_delete_button_titles_per_language(ws):
    row = job("queued")
    en = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    ru = json.loads(run_page(ws, jobs=[row], storage={"whisperLang": "ru"},
                             expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    assert "title='Remove from queue'" in en and "title='Снять из очереди'" in ru
    run = job("running")
    en_run = json.loads(run_page(ws, jobs=[run], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    ru_run = json.loads(run_page(ws, jobs=[run], storage={"whisperLang": "ru"},
                                 expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    assert "title='Delete…'" in en_run and "title='Удалить…'" in ru_run


# ---------------------------------------------------------------- the confirmation dialog

@needs_node
def test_open_for_queued_job_shows_plain_question(ws):
    expr = ("(() => { delJob('x1', false); return JSON.stringify({q: __api.byId.delq.textContent,"
            " log: __api.log, id: __api.byId.deldlg.dataset.id}); })()")
    out = run_page(ws, jobs=[job("queued")], pre=SETUP, expr=expr)
    assert result(out) == {"q": "Delete this job?", "log": ["open"], "id": "x1"}
    assert deletes(out) == [], "открытие окна ничего не удаляет"


@needs_node
def test_open_for_running_job_warns_it_will_be_stopped(ws):
    expr = "(() => { delJob('x1', true); return JSON.stringify({q: __api.byId.delq.textContent}); })()"
    out = run_page(ws, jobs=[job("running")], pre=SETUP, expr=expr)
    assert result(out)["q"] == "The job is running: it will be stopped in any case, then removed."


@needs_node
def test_open_in_russian_uses_russian_questions(ws):
    expr = "(() => { delJob('x1', true); return JSON.stringify({q: __api.byId.delq.textContent}); })()"
    out = run_page(ws, jobs=[job("running")], storage={"whisperLang": "ru"}, pre=SETUP, expr=expr)
    assert result(out)["q"] == "Задача выполняется: она будет остановлена в любом случае, затем удалена."


@needs_node
def test_dialog_retargets_to_last_clicked_job(ws):
    expr = ("(() => { delJob('a1', false); delJob('b2', true);"
            " return JSON.stringify({id: __api.byId.deldlg.dataset.id,"
            " q: __api.byId.delq.textContent}); })()")
    out = run_page(ws, jobs=[job("queued", "a1")], pre=SETUP, expr=expr)
    assert result(out) == {"id": "b2", "q": "The job is running: it will be stopped in any case, then removed."}


@needs_node
def test_cancel_sends_no_request_and_closes_dialog(ws):
    pre = SETUP + "delJob('x1', true); delDo(null);"
    out = run_page(ws, jobs=[job("running")], pre=pre, expr="JSON.stringify({log: __api.log})")
    assert deletes(out) == []
    assert result(out)["log"] == ["open", "close"]


@needs_node
def test_cancel_without_open_dialog_sends_nothing(ws):
    out = run_page(ws, jobs=[job("done")], pre=SETUP + "delDo(null); delDo(false);",
                   expr="JSON.stringify({log: __api.log})")
    assert deletes(out) == [], "без открытого окна id пуст — запроса быть не должно"


@needs_node
def test_delete_with_files_sends_query_flag(ws):
    pre = SETUP + "delJob('x1', false); delDo(true);"
    out = run_page(ws, jobs=[job("done")], pre=pre, expr="JSON.stringify({log: __api.log})")
    assert [d["url"] for d in deletes(out)] == ["/v1/jobs/x1?files=true"]
    assert result(out)["log"] == ["open", "close"]


@needs_node
def test_remove_from_list_only_sends_plain_delete(ws):
    pre = SETUP + "delJob('x1', false); delDo(false);"
    out = run_page(ws, jobs=[job("done")], pre=pre, expr="JSON.stringify(null)")
    assert [d["url"] for d in deletes(out)] == ["/v1/jobs/x1"]


@needs_node
def test_running_job_delete_with_files_targets_same_endpoint(ws):
    pre = SETUP + "delJob('x1', true); delDo(true);"
    out = run_page(ws, jobs=[job("running")], pre=pre, expr="JSON.stringify(null)")
    assert [d["url"] for d in deletes(out)] == ["/v1/jobs/x1?files=true"]


@needs_node
def test_error_response_shows_alert_with_status(ws):
    pre = SETUP + "delJob('x1', false); delDo(true);"
    out = run_page(ws, jobs=[job("done")], pre=pre, expr="JSON.stringify(null)",
                   postStatus=500, postText="disk is full")
    assert out["alerts"] == ["Error 500: disk is full"]


@needs_node
def test_not_found_is_silent(ws):
    """404 — the job is already gone (deleted in another tab): no error shown, the list is refreshed."""
    pre = SETUP + "delJob('x1', false); delDo(false);"
    out = run_page(ws, jobs=[job("done")], pre=pre, expr="JSON.stringify(null)",
                   postStatus=404, postText="{}")
    assert out["alerts"] == []
    assert [f["url"] for f in out["fetches"]].count("/v1/jobs") >= 2, "после ответа страница перечитывает список"


@needs_node
def test_dialog_buttons_translated_en(ws):
    expr = "JSON.stringify({files: %s, list: %s, cancel: %s, q: %s})" % (
        i18n_js("delFiles"), i18n_js("delList"), i18n_js("delCancel"), "__api.byId.delq.textContent")
    out = run_page(ws, jobs=[job("done")], expr=expr)
    assert result(out) == {"files": "Delete with result files", "list": "Remove from list only",
                           "cancel": "Cancel", "q": ""}


@needs_node
def test_dialog_buttons_translated_ru(ws):
    expr = "JSON.stringify({files: %s, list: %s, cancel: %s})" % (
        i18n_js("delFiles"), i18n_js("delList"), i18n_js("delCancel"))
    out = run_page(ws, jobs=[job("done")], storage={"whisperLang": "ru"}, expr=expr)
    assert result(out) == {"files": "Удалить вместе с файлами", "list": "Только убрать из списка",
                           "cancel": "Отмена"}


@needs_node
def test_switching_language_retranslates_dialog_buttons(ws):
    expr = ("(() => { __api.setLang('ru'); return JSON.stringify({files: %s, cancel: %s}); })()"
            % (i18n_js("delFiles"), i18n_js("delCancel")))
    out = run_page(ws, jobs=[job("done")], expr=expr)
    assert result(out) == {"files": "Удалить вместе с файлами", "cancel": "Отмена"}
