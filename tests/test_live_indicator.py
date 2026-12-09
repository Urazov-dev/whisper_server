"""The micro status in the page header (live(all) in WEB_PAGE).

String checks of the markup plus running the JS functions live() and poll() in node with a minimal fake DOM.
If node is not found, the JS tests are skipped."""
import json
import shutil
import subprocess

import pytest

NODE = shutil.which("node")

# Runner: reads {"body": ..., "cases": [...]} on stdin and prints JSON results.
RUNNER_JS = r"""
const fs = require('fs');
// страница по умолчанию английская; эти проверки — на русских подписях
globalThis.localStorage = { getItem: (k) => (k === 'whisperLang' ? 'ru' : null), setItem() {} };
const input = JSON.parse(fs.readFileSync(0, 'utf8'));

function makeDom() {
  const els = {};
  const mk = () => {
    const el = { title: '', textContent: '', value: '', innerHTML: '', _cls: {} };
    el.classList = {
      toggle(n, f) { const v = f === undefined ? !el._cls[n] : !!f; el._cls[n] = v; return v; },
      contains(n) { return !!el._cls[n]; },
      add(n) { el._cls[n] = true; }, remove(n) { el._cls[n] = false; },
    };
    return el;
  };
  const $ = (id) => (els[id] || (els[id] = mk()));
  const document = {
    title: 'Whisper', getElementById: $, querySelector: () => mk(), createElement: () => mk(),
    addEventListener() {},
  };
  return { els, $, document, mk };
}

const out = { live: [], poll: [] };

for (const c of input.cases) {
  const dom = makeDom();
  const live = new Function('$', 'document', input.body + '\nreturn live;')(dom.$, dom.document);
  live(c.jobs);
  out.live.push({
    text: dom.els.livetxt ? dom.els.livetxt.textContent : null,
    on: dom.els.live ? !!dom.els.live._cls.on : null,
    title: dom.els.live ? dom.els.live.title : null,
    doc: dom.document.title,
  });
}

(async () => {
  for (const p of input.polls) {
    const dom = makeDom();
    let mode = 'ok';
    const fetchFn = async (url, opts) => {
      if (mode === 'throw') throw new Error('network down');
      if (mode === 'hang') return new Promise((_, rej) =>  // висит, пока страница не отменит запрос по таймауту
        opts.signal.addEventListener('abort', () => rej(new Error('aborted'))));
      if (mode === 'status') return { ok: false, status: 401, json: async () => [], text: async () => '' };
      if (mode === 'status500') return { ok: false, status: 500, json: async () => [], text: async () => '' };
      if (mode === 'badjson') return { ok: true, status: 200, json: async () => { throw new SyntaxError('bad'); } };
      return { ok: true, status: 200, json: async () => p.jobs, text: async () => '' };
    };
    // страница сама объявляет const $ через document.getElementById, поэтому $ не передаём
    const api = new Function('document', 'fetch', 'setInterval', input.body + '\nreturn { poll, live };')(
      dom.document, fetchFn, () => 0);
    await api.poll();
    const first = { text: dom.els.livetxt.textContent, on: !!dom.els.live._cls.on, title: dom.els.live.title };
    mode = p.second;
    await api.poll();
    const second = { text: dom.els.livetxt.textContent, on: !!dom.els.live._cls.on, title: dom.els.live.title,
                     off: !!dom.els.live._cls.off, doc: dom.document.title };
    out.poll.push({ first, second });
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def _script(ws):
    page = ws.WEB_PAGE
    start = page.index("<script>") + len("<script>")
    return page[start:page.index("</script>")]


def _run_node(body, cases=(), polls=()):
    payload = json.dumps({"body": body, "cases": list(cases), "polls": list(polls)}, ensure_ascii=False)
    res = subprocess.run([NODE, "-e", RUNNER_JS], input=payload.encode("utf-8"),
                         capture_output=True, timeout=60)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


def _live_body(ws):
    s = _script(ws)
    return s[s.index("const TITLE="): s.index("async function poll(){")]


def _full_body(ws):
    s = _script(ws)
    return s[: s.index("poll(); setInterval(poll,4000);")]


def _job(**kw):
    base = {"kind": "url", "status": "queued", "progress": 0, "stage": "", "items_total": None,
            "items_done": 0, "errors": [], "title": None}
    base.update(kw)
    return base


RUNNING_URL = dict(status="running", title="Плейлист", stage="скачиваю звук: 1/76 a.mp4",
                   items_total=76, items_done=0, progress=0)
IDLE = "", False, "Очередь пуста", "Whisper"

# (id, jobs, expected (text, on, title, document.title))
LIVE_CASES = [
    ("idle_no_jobs", [], IDLE),
    ("idle_only_done_and_error", [_job(status="done", progress=100),
                                  _job(status="error", progress=40)], IDLE),
    ("url_first_file", [_job(**RUNNING_URL)],
     ("1/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "1/76 · Whisper")),
    ("url_middle_file", [_job(**{**RUNNING_URL, "items_done": 1})],
     ("2/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "2/76 · Whisper")),
    ("url_with_failed_items", [_job(**{**RUNNING_URL, "items_done": 3,
                                       "errors": ["a: x", "b: y"]})],
     ("6/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "6/76 · Whisper")),
    ("url_last_file", [_job(**{**RUNNING_URL, "items_done": 75})],
     ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper")),
    ("url_overcount_clamped", [_job(**{**RUNNING_URL, "items_done": 80})],
     ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper")),
    ("url_overcount_with_errors_clamped", [_job(**{**RUNNING_URL, "items_done": 74,
                                                   "errors": ["a", "b", "c", "d", "e"]})],
     ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper")),
    ("url_all_failed_until_last", [_job(status="running", title="T", stage="s", items_total=2,
                                        items_done=0, errors=["a", "b"])],
     ("2/2", True, "s — T", "2/2 · Whisper")),
    ("items_total_null_uses_percent", [_job(status="running", stage="распознаю: x", progress=42,
                                            items_total=None)],
     ("42%", True, "распознаю: x", "42% · Whisper")),
    ("items_total_one_uses_percent", [_job(status="running", stage="s", progress=50, items_total=1)],
     ("50%", True, "s", "50% · Whisper")),
    ("items_total_zero_uses_percent", [_job(status="running", stage="s", progress=7, items_total=0)],
     ("7%", True, "s", "7% · Whisper")),
    ("progress_missing_gives_zero_percent", [{"kind": "local", "status": "running", "stage": "s"}],
     ("0%", True, "s", "0% · Whisper")),
    ("items_done_missing_counts_as_zero", [{"kind": "url", "status": "running", "items_total": 5,
                                            "stage": "s", "progress": 0, "title": "T"}],
     ("1/5", True, "s — T", "1/5 · Whisper")),
    ("errors_null_and_items_done_null", [{"kind": "url", "status": "running", "items_total": 5,
                                          "items_done": None, "errors": None, "stage": "s",
                                          "progress": 0}],
     ("1/5", True, "s", "1/5 · Whisper")),
    ("queued_only_two", [_job(status="queued"), _job(status="queued")],
     ("+2 в очереди", True, "Задачи ждут в очереди", "+2 в очереди · Whisper")),
    ("queued_only_one", [_job(status="queued")],
     ("+1 в очереди", True, "Задачи ждут в очереди", "+1 в очереди · Whisper")),
    ("running_and_queued_percent", [_job(status="running", stage="распознаю", progress=30),
                                    _job(status="queued"), _job(status="queued")],
     ("30% · +2 в очереди", True, "распознаю", "30% · Whisper")),
    ("running_and_queued_url_counter", [_job(**{**RUNNING_URL, "items_done": 1, "items_total": 5}),
                                        _job(status="queued")],
     ("2/5 · +1 в очереди", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "2/5 · Whisper")),
    ("done_and_error_do_not_count_as_queue", [_job(status="done", progress=100),
                                              _job(status="error"), _job(status="queued")],
     ("+1 в очереди", True, "Задачи ждут в очереди", "+1 в очереди · Whisper")),
    ("stage_and_title_missing", [_job(status="running", progress=5)],
     ("5%", True, "распознаю", "5% · Whisper")),
    ("stage_empty_title_present", [_job(status="running", stage="", title="Видео", progress=5)],
     ("5%", True, "распознаю — Видео", "5% · Whisper")),
    ("stage_present_title_null", [_job(status="running", stage="упаковываю zip", title=None,
                                       progress=99)],
     ("99%", True, "упаковываю zip", "99% · Whisper")),
    ("two_running_uses_first", [_job(status="running", stage="a", progress=10),
                                _job(status="running", stage="b", progress=90)],
     ("10%", True, "a", "10% · Whisper")),
    ("title_with_cyrillic_and_quotes", [_job(status="running", stage="s", progress=1,
                                             title="Видео «Тест» \"1\"")],
     ("1%", True, "s — Видео «Тест» \"1\"", "1% · Whisper")),
]


@pytest.fixture
def node_required():
    if not NODE:
        pytest.skip("node не найден: JS-проверки live() пропущены")


# ---------- markup string checks ----------

def test_header_has_live_indicator_markup(ws):
    page = ws.WEB_PAGE
    assert '<span id=live class=live title="Очередь пуста">' in page
    assert '<i class=dot></i><span id=livetxt></span>' in page
    assert page.index("<h1>") < page.index('id=live') < page.index("</h1>")


def test_live_css_and_reduced_motion(ws):
    page = ws.WEB_PAGE
    assert ".live.on .dot{background:#22c55e;animation:pulse" in page
    assert "@keyframes pulse" in page
    assert "@media (prefers-reduced-motion:reduce){.live.on .dot{animation:none}}" in page


def test_live_called_with_full_list_before_slice(ws):
    page = ws.WEB_PAGE
    assert "function live(all){" in page
    assert "if(r.ok){try{all=await r.json()}" in page
    assert "live(all); const js=pageJobs(all);" in page


def test_live_sets_text_class_title_and_document_title(ws):
    page = ws.WEB_PAGE
    assert '$("live").classList.toggle("on",!!(run||queued))' in page
    assert '$("livetxt").textContent=txt' in page
    assert '$("live").title=tip' in page
    assert 'document.title=txt?txt.split(" · ")[0]+" · "+TITLE:TITLE' in page
    assert "const TITLE=document.title;" in page


def test_live_uses_items_done_plus_errors_plus_one(ws):
    page = ws.WEB_PAGE
    assert "const tot=run.items_total||0, seen=(run.items_done||0)+(run.errors||[]).length;" in page
    assert 'txt=tot>1?Math.min(seen+1,tot)+"/"+tot:(run.progress||0)+"%";' in page


# ---------- JS: live() in node ----------

@pytest.mark.parametrize("case_id,jobs,expected", LIVE_CASES, ids=[c[0] for c in LIVE_CASES])
def test_live_computed_text_class_title(ws, node_required, case_id, jobs, expected):
    got = _run_node(_live_body(ws), cases=[{"jobs": jobs}])["live"][0]
    text, on, title, doc = expected
    assert got == {"text": text, "on": on, "title": title, "doc": doc}


def test_live_is_idempotent_on_repeated_calls(ws, node_required):
    jobs = [_job(**{**RUNNING_URL, "items_done": 1}), _job(status="queued")]
    res = _run_node(_live_body(ws), cases=[{"jobs": jobs}, {"jobs": jobs}])["live"]
    assert res[0] == res[1]
    assert res[0]["text"] == "2/76 · +1 в очереди"


def test_live_resets_to_idle_after_jobs_finish(ws, node_required):
    busy = [_job(**RUNNING_URL)]
    idle = [_job(status="done", progress=100)]
    res = _run_node(_live_body(ws), cases=[{"jobs": busy}, {"jobs": idle}])["live"]
    assert res[0]["on"] is True
    assert res[1] == {"text": "", "on": False, "title": "Очередь пуста", "doc": "Whisper"}


# ---------- JS: poll() in node ----------

def test_poll_passes_jobs_beyond_30_to_live(ws, node_required):
    """live() gets the full list, so a running job at position 35 is visible too."""
    jobs = [_job(status="done", progress=100) for _ in range(34)] + [_job(**RUNNING_URL)]
    res = _run_node(_full_body(ws), polls=[{"jobs": jobs, "second": "ok"}])["poll"][0]
    assert res["first"]["text"] == "1/76"
    assert res["first"]["on"] is True


def test_poll_updates_indicator_on_success(ws, node_required):
    busy = [_job(**RUNNING_URL)]
    res = _run_node(_full_body(ws), polls=[{"jobs": busy, "second": "ok"}])["poll"][0]
    assert res["first"]["on"] is True
    assert res["second"]["text"] == "1/76"


def test_poll_network_error_resets_indicator(ws, node_required):
    busy = [_job(**RUNNING_URL)]
    res = _run_node(_full_body(ws), polls=[{"jobs": busy, "second": "throw"}])["poll"][0]
    assert res["first"]["on"] is True
    assert res["second"]["on"] is False
    assert res["second"]["text"] == "нет связи"


def test_poll_http_error_resets_indicator(ws, node_required):
    busy = [_job(**RUNNING_URL)]
    res = _run_node(_full_body(ws), polls=[{"jobs": busy, "second": "status"}])["poll"][0]
    assert res["second"]["on"] is False
    assert res["second"]["text"] == "нет доступа"
    assert "API-ключ" in res["second"]["title"]


def test_render_error_does_not_show_no_connection(ws, node_required):
    """A list rendering error (e.g. a done job without outputs) is not "no connection"."""
    jobs = [_job(status="done", progress=100)] + [_job(**RUNNING_URL)]  # _job has no outputs
    res = _run_node(_full_body(ws), polls=[{"jobs": jobs, "second": "ok"}])["poll"][0]
    assert res["first"]["text"] == "1/76" and res["first"]["on"] is True


@pytest.mark.parametrize("mode,text", [("status500", "ошибка 500"), ("badjson", "ошибка ответа"),
                                       ("throw", "нет связи"), ("status", "нет доступа")])
def test_poll_failure_sets_amber_state_and_restores_title(ws, node_required, mode, text):
    """Review item 5: the off class, the text by the kind of failure, the tab title without the old counter."""
    res = _run_node(_full_body(ws), polls=[{"jobs": [_job(**RUNNING_URL)], "second": mode}])["poll"][0]
    assert res["first"]["on"] is True
    assert res["second"]["text"] == text
    assert res["second"]["on"] is False and res["second"]["off"] is True
    assert res["second"]["doc"] == "Whisper"


def test_poll_hanging_request_times_out_to_no_connection(ws, node_required):
    """Review item 1: a request without an answer is aborted after 8 s, the indicator shows "no connection"."""
    res = _run_node(_full_body(ws), polls=[{"jobs": [_job(**RUNNING_URL)], "second": "hang"}])["poll"][0]
    assert res["second"]["text"] == "нет связи" and res["second"]["off"] is True
