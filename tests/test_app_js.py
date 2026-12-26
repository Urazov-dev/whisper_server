"""web/app.js: the page script run in node with a fake DOM — job list, pagination, dialogs,
translations, the live indicator, stop / rerun / summary buttons. Skipped without node.
"""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from app.errors.job_errors import YtBlocked
from app.jobs import url_job
from helpers import (
    WS,
    _block_run,
    _isolate,
    _real_runners,
    _ws_module,
    isolated,
    llm_srv,
    put_job_youtube_block,
    run_worker,
    youtube_job,
)

RUNNER_JS = r"""
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const els = {};
function mk() {
  const el = { value: '', textContent: '', innerHTML: '', title: '', files: [], disabled: false,
               onclick: null, onchange: null, _cls: {} };
  el.classList = {
    toggle(n, f) { const v = f === undefined ? !el._cls[n] : !!f; el._cls[n] = v; return v; },
    add(n) { el._cls[n] = true; }, remove(n) { el._cls[n] = false; },
    contains(n) { return !!el._cls[n]; },
  };
  return el;
}
const $ = (id) => (els[id] || (els[id] = mk()));
const store = Object.assign({ whisperLang: 'ru' }, input.storage || {});  // проверки на русских подписях
const ls = {
  getItem: (k) => { if (input.failStorage) throw new Error('denied'); return k in store ? store[k] : null; },
  setItem: (k, v) => { if (input.failStorage) throw new Error('denied'); store[k] = String(v); },
};
const rec = { fetch: [], forms: [], xhr: [], alerts: [] };
class FD { constructor() { this.items = []; }
  append(k, v) { this.items.push([k, typeof v === 'string' ? v : 'file:' + v.name]); } }
const fetchFn = async (url, opts = {}) => {
  rec.fetch.push({ url, method: opts.method || 'GET', body: opts.body || null });
  return { ok: true, status: 200, json: async () => input.jobs || [], text: async () => '' };
};
class XHR {
  constructor() { this.upload = {}; this.headers = {}; }
  open(m, u) { this.m = m; this.u = u; }
  setRequestHeader(k, v) { this.headers[k] = v; }
  send(fd) { rec.xhr.push({ url: this.u, items: fd.items });
    setTimeout(() => { this.status = 200; this.responseText = ''; if (this.onload) this.onload(); }, 0); }
}
const doc = { title: 'Whisper', getElementById: $ };
const api = new Function('document', 'fetch', 'FormData', 'XMLHttpRequest', 'localStorage', 'alert',
  'setInterval', input.body + '\nreturn { poll, sendUrls, upload };')(
  doc, fetchFn, FD, XHR, ls, (m) => rec.alerts.push(m), () => 0);
const wait = () => new Promise((r) => setTimeout(r, 15));
(async () => {
  for (const [k, v] of Object.entries(input.dom || {})) {
    if (k === 'files') $('files').files = v.map((n) => ({ name: n })); else $(k).value = v;
  }
  if (input.action === 'go') { $('go').onclick(); await wait(); await wait(); }
  if (input.action === 'poll') { await api.poll(); }
  if (input.action === 'mode') { $('mode').value = input.newMode; $('mode').onchange(); }
  process.stdout.write(JSON.stringify({
    rec, store, mode: $('mode').value, jobsHtml: $('jobs').innerHTML, ul: $('ul').textContent,
    up: $('up').textContent,
  }));
})();
"""


def _page_body(ws):
    page = ws.WEB_PAGE
    script = page[page.index("<script>") + len("<script>") : page.index("</script>")]
    return script[: script.index("poll(); setInterval(poll,4000);")]


NODE = shutil.which("node")


def _run(ws, **case):
    payload = dict(body=_page_body(ws), **case)
    res = subprocess.run(
        [NODE, "-e", RUNNER_JS],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


SETUP = """
__api.log = [];
(() => {
  const d = __api.byId.deldlg;
  d.showModal = () => { __api.log.push('open'); d.open = true; };
  d.close = () => { __api.log.push('close'); d.open = false; };
})();
"""


JOB_OK = {
    "id": "a1",
    "kind": "local",
    "path": "C:\\media\\lec.mp4",
    "status": "done",
    "progress": 100,
    "outputs": ["C:\\in\\lec.md", "C:\\in\\summary_lec.md"],
    "summary_outputs": ["C:\\in\\summary_lec.md"],
    "summary": True,
    "summary_error": None,
    "language": "ru",
    "duration": 600,
    "errors": [],
    "items_total": None,
    "items_done": 0,
    "batched": False,
    "resumed": 0,
    "reruns": 0,
    "created": "2026-12-06T10:00:00",
}


def job(status, jid="x1", **kw):
    return dict(json.loads(json.dumps(JOB_OK)), id=jid, status=status, **kw)


def deletes(out):
    return [f for f in out["fetches"] if f["method"] == "DELETE"]


def result(out):
    return json.loads(out["result"])


def i18n_js(key):
    return f"__api.all.find((e) => e.dataset.i18n === {json.dumps(key)}).textContent"


# Runner: reads {"body": ..., "cases": [...]} on stdin and prints JSON results.
RUNNER_JS_live_indicator = r"""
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
    return page[start : page.index("</script>")]


def _run_node(body, cases=(), polls=()):
    payload = json.dumps({"body": body, "cases": list(cases), "polls": list(polls)}, ensure_ascii=False)
    res = subprocess.run(
        [NODE, "-e", RUNNER_JS_live_indicator], input=payload.encode("utf-8"), capture_output=True, timeout=60
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


def _live_body(ws):
    s = _script(ws)
    return s[s.index("const TITLE=") : s.index("async function poll(){")]


def _full_body(ws):
    s = _script(ws)
    return s[: s.index("poll(); setInterval(poll,4000);")]


def _job(**kw):
    base = {
        "kind": "url",
        "status": "queued",
        "progress": 0,
        "stage": "",
        "items_total": None,
        "items_done": 0,
        "errors": [],
        "title": None,
    }
    base.update(kw)
    return base


RUNNING_URL = dict(
    status="running", title="Плейлист", stage="скачиваю звук: 1/76 a.mp4", items_total=76, items_done=0, progress=0
)


IDLE = "", False, "Очередь пуста", "Whisper"


# (id, jobs, expected (text, on, title, document.title))
LIVE_CASES = [
    ("idle_no_jobs", [], IDLE),
    ("idle_only_done_and_error", [_job(status="done", progress=100), _job(status="error", progress=40)], IDLE),
    ("url_first_file", [_job(**RUNNING_URL)], ("1/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "1/76 · Whisper")),
    (
        "url_middle_file",
        [_job(**{**RUNNING_URL, "items_done": 1})],
        ("2/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "2/76 · Whisper"),
    ),
    (
        "url_with_failed_items",
        [_job(**{**RUNNING_URL, "items_done": 3, "errors": ["a: x", "b: y"]})],
        ("6/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "6/76 · Whisper"),
    ),
    (
        "url_last_file",
        [_job(**{**RUNNING_URL, "items_done": 75})],
        ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper"),
    ),
    (
        "url_overcount_clamped",
        [_job(**{**RUNNING_URL, "items_done": 80})],
        ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper"),
    ),
    (
        "url_overcount_with_errors_clamped",
        [_job(**{**RUNNING_URL, "items_done": 74, "errors": ["a", "b", "c", "d", "e"]})],
        ("76/76", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "76/76 · Whisper"),
    ),
    (
        "url_all_failed_until_last",
        [_job(status="running", title="T", stage="s", items_total=2, items_done=0, errors=["a", "b"])],
        ("2/2", True, "s — T", "2/2 · Whisper"),
    ),
    (
        "items_total_null_uses_percent",
        [_job(status="running", stage="распознаю: x", progress=42, items_total=None)],
        ("42%", True, "распознаю: x", "42% · Whisper"),
    ),
    (
        "items_total_one_uses_percent",
        [_job(status="running", stage="s", progress=50, items_total=1)],
        ("50%", True, "s", "50% · Whisper"),
    ),
    (
        "items_total_zero_uses_percent",
        [_job(status="running", stage="s", progress=7, items_total=0)],
        ("7%", True, "s", "7% · Whisper"),
    ),
    (
        "progress_missing_gives_zero_percent",
        [{"kind": "local", "status": "running", "stage": "s"}],
        ("0%", True, "s", "0% · Whisper"),
    ),
    (
        "items_done_missing_counts_as_zero",
        [{"kind": "url", "status": "running", "items_total": 5, "stage": "s", "progress": 0, "title": "T"}],
        ("1/5", True, "s — T", "1/5 · Whisper"),
    ),
    (
        "errors_null_and_items_done_null",
        [
            {
                "kind": "url",
                "status": "running",
                "items_total": 5,
                "items_done": None,
                "errors": None,
                "stage": "s",
                "progress": 0,
            }
        ],
        ("1/5", True, "s", "1/5 · Whisper"),
    ),
    (
        "queued_only_two",
        [_job(status="queued"), _job(status="queued")],
        ("+2 в очереди", True, "Задачи ждут в очереди", "+2 в очереди · Whisper"),
    ),
    (
        "queued_only_one",
        [_job(status="queued")],
        ("+1 в очереди", True, "Задачи ждут в очереди", "+1 в очереди · Whisper"),
    ),
    (
        "running_and_queued_percent",
        [_job(status="running", stage="распознаю", progress=30), _job(status="queued"), _job(status="queued")],
        ("30% · +2 в очереди", True, "распознаю", "30% · Whisper"),
    ),
    (
        "running_and_queued_url_counter",
        [_job(**{**RUNNING_URL, "items_done": 1, "items_total": 5}), _job(status="queued")],
        ("2/5 · +1 в очереди", True, "скачиваю звук: 1/76 a.mp4 — Плейлист", "2/5 · Whisper"),
    ),
    (
        "done_and_error_do_not_count_as_queue",
        [_job(status="done", progress=100), _job(status="error"), _job(status="queued")],
        ("+1 в очереди", True, "Задачи ждут в очереди", "+1 в очереди · Whisper"),
    ),
    ("stage_and_title_missing", [_job(status="running", progress=5)], ("5%", True, "распознаю", "5% · Whisper")),
    (
        "stage_empty_title_present",
        [_job(status="running", stage="", title="Видео", progress=5)],
        ("5%", True, "распознаю — Видео", "5% · Whisper"),
    ),
    (
        "stage_present_title_null",
        [_job(status="running", stage="упаковываю zip", title=None, progress=99)],
        ("99%", True, "упаковываю zip", "99% · Whisper"),
    ),
    (
        "two_running_uses_first",
        [_job(status="running", stage="a", progress=10), _job(status="running", stage="b", progress=90)],
        ("10%", True, "a", "10% · Whisper"),
    ),
    (
        "title_with_cyrillic_and_quotes",
        [_job(status="running", stage="s", progress=1, title='Видео «Тест» "1"')],
        ("1%", True, 's — Видео «Тест» "1"', "1% · Whisper"),
    ),
]


@pytest.fixture
def node_required():
    if not NODE:
        pytest.skip("node не найден: JS-проверки live() пропущены")


EXPR = "JSON.stringify({rows: __api.byId.jobs.innerHTML, pages: __api.byId.pages.innerHTML})"


def jobs(n, **by_index):
    return [dict(JOB_OK, id=f"j{i}", path=f"C:/m/file{i:03d}.mp4", **by_index.get(f"i{i}", {})) for i in range(n)]


RUNNER_JS_summary = r"""
const fs = require('fs'); const vm = require('vm');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {fetches: [], xhr: [], alerts: [], errors: []};
const store = Object.assign({}, input.storage || {});
const localStorage = {
  getItem: (k) => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
};
function mkEl(spec) {
  return { id: spec.id || '', value: spec.value !== undefined ? spec.value : '', textContent: '', innerHTML: '',
           title: '', placeholder: '', disabled: false, onclick: null, onchange: null, files: [],
           dataset: spec.dataset || {}, classList: { toggle() {} } };
}
const allEls = input.elements.map(mkEl);
const byId = {};
for (const el of allEls) if (el.id) byId[el.id] = el;
for (const [id, v] of Object.entries(input.values || {})) {
  byId[id] = byId[id] || mkEl({id});
  byId[id].value = v;
}
byId.files = byId.files || mkEl({id: 'files'});
byId.files.files = (input.files || []).map((n) => new File(['x'], n));
function getById(id) { if (!byId[id]) byId[id] = mkEl({id}); return byId[id]; }
const document = {
  title: 'Whisper', documentElement: { lang: 'ru' }, getElementById: getById,
  querySelectorAll(sel) {
    const key = {'[data-i18n]': 'i18n', '[data-i18n-title]': 'i18nTitle', '[data-i18n-ph]': 'i18nPh'}[sel];
    return allEls.filter((e) => e.dataset[key] !== undefined);
  },
};
function resp(status, text) {
  return { ok: status < 400, status, text: async () => text, json: async () => JSON.parse(text) };
}
async function fetch(url, opts) {
  opts = opts || {};
  out.fetches.push({url, method: opts.method || 'GET', headers: opts.headers || {},
                    body: opts.body === undefined ? null : opts.body});
  if (input.netFail) throw new Error('offline');
  if (url === '/v1/jobs') return resp(200, JSON.stringify(input.jobs || []));
  return resp(input.postStatus || 200, input.postText || '{"ok":true}');
}
function XHR() { this.upload = {}; this.headers = {}; this.status = 0; this.responseText = ''; }
XHR.prototype.open = function (m, u) { this.m = m; this.u = u; };
XHR.prototype.setRequestHeader = function (k, v) { this.headers[k] = v; };
XHR.prototype.send = function (body) {
  const form = [];
  if (body && body.entries) for (const [k, v] of body.entries()) form.push([k, typeof v === 'string' ? v : 'file:' + v.name]);
  out.xhr.push({url: this.u, method: this.m, headers: this.headers, form});
  this.status = 200;
  const self = this;
  Promise.resolve().then(() => self.onload && self.onload());
};
const sandbox = {
  document, localStorage, fetch, XMLHttpRequest: XHR, FormData, AbortController, setTimeout, clearTimeout,
  setInterval: () => 0, alert: (m) => out.alerts.push(String(m)),
  console: { log() {}, warn() {}, error: (...a) => out.errors.push(String(a[0] && a[0].message || a[0])) },
  __api: {},
};
vm.createContext(sandbox);
sandbox.__api.all = allEls;
sandbox.__api.byId = byId;
sandbox.__api.store = store;
const tick = () => new Promise((r) => setTimeout(r, 30));
(async () => {
  const code = input.script + '\n;__api.t = (k) => t(k); __api.tStage = (s) => tStage(s);' +
    ' __api.setLang = (l) => setLang(l); __api.submit = (s) => submit(s);' +
    ' __api.I18N = I18N; __api.LANG = () => LANG;';
  vm.runInContext(code, sandbox, {filename: 'page.js'});
  await tick();
  if (input.pre) { vm.runInContext(input.pre, sandbox); await tick(); }
  out.result = vm.runInContext(input.expr, sandbox);
  out.store = store;
  process.stdout.write(JSON.stringify(out));
})().catch((e) => process.stdout.write(JSON.stringify({fatal: String(e && e.stack || e)})));
"""


class _Elements(HTMLParser):
    """Page elements with id or data-i18n attributes (for the mini-DOM in node)."""

    def __init__(self):
        super().__init__()
        self.out = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a or any(k.startswith("data-i18n") for k in a):
            ds = {}
            for k, v in a.items():
                if k.startswith("data-"):
                    parts = k[5:].split("-")
                    ds[parts[0] + "".join(p.capitalize() for p in parts[1:])] = v or ""
            self.out.append({"id": a.get("id") or "", "dataset": ds})


def page_script(html_src):
    scripts = re.findall(r"<script>(.*?)</script>", html_src, re.S)
    assert len(scripts) == 1
    return scripts[0]


def run_page(ws, expr="JSON.stringify(null)", pre="", storage=None, values=None, files=(), jobs=(), **extra):
    p = _Elements()
    p.feed(ws.WEB_PAGE)
    payload = {
        "script": page_script(ws.WEB_PAGE),
        "elements": p.out,
        "storage": storage or {},
        "values": values or {},
        "files": list(files),
        "jobs": list(jobs),
        "expr": expr,
        "pre": pre,
    }
    payload.update(extra)
    proc = subprocess.run(
        [NODE, "-e", RUNNER_JS_summary],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    out = json.loads(proc.stdout.decode("utf-8"))
    assert "fatal" not in out, out.get("fatal")
    return out


def show(ws, js, pre=""):
    out = json.loads(run_page(ws, jobs=js, expr=EXPR, pre=pre)["result"])
    names = [p[:7] for p in out["rows"].split("<tr><td>")[1:]]
    return names, out["pages"]


def expect(a, b):
    return [f"file{i:03d}" for i in range(a, b)]


def _node_body(ws):
    s = ws.WEB_PAGE
    script = s[s.index("<script>") + len("<script>") : s.index("</script>")]
    return script[: script.index("poll(); setInterval(poll,4000);")]


SB_RUNNER = r"""
const fs = require('fs');
// страница по умолчанию английская; эти проверки — на русских подписях
globalThis.localStorage = { getItem: (k) => (k === 'whisperLang' ? 'ru' : null), setItem() {} };
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
function makeEl() {
  const el = { title: '', textContent: '', value: '', innerHTML: '', disabled: false, onclick: null, _cls: {} };
  el.classList = {
    toggle(n, f) { const v = f === undefined ? !el._cls[n] : !!f; el._cls[n] = v; return v; },
    contains(n) { return !!el._cls[n]; }, add(n) { el._cls[n] = true; }, remove(n) { el._cls[n] = false; },
  };
  return el;
}
function makeEnv(mode) {
  const els = {};
  const $ = (id) => (els[id] || (els[id] = makeEl()));
  const document = { title: 'Whisper', getElementById: $, querySelector: () => makeEl(),
                     createElement: () => makeEl(), addEventListener() {} };
  const calls = [], alerts = [];
  const fetch = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || 'GET', headers: opts.headers || {} });
    if (url === '/v1/jobs') {
      if (mode.poll === 'throw') throw new Error('network down');
      return { ok: true, status: 200, json: async () => mode.jobs || [], text: async () => '' };
    }
    if (mode.stop === 'throw') throw new Error('network down');
    if (mode.stop === 'ok') return { ok: true, status: 200, json: async () => ({ ok: true }), text: async () => '' };
    return { ok: false, status: 401, json: async () => ({}), text: async () => 'Invalid API key' };
  };
  const alert = (m) => alerts.push(m);
  return { els, $, document, fetch, calls, alerts, alert };
}
function build(env) {
  return new Function('document', 'fetch', 'setInterval', 'alert', input.body + '\nreturn { live, poll, $ };')(
    env.document, env.fetch, () => 0, env.alert);
}
const out = { live: [], click: [] };
(async () => {
  for (const c of input.live) {
    const env = makeEnv({});
    const api = build(env);
    const seq = [];
    for (const jobs of c.sequence) { api.live(jobs); seq.push(api.$('stopall').disabled); }
    out.live.push(seq);
  }
  for (const c of input.click) {
    const env = makeEnv(c.mode);
    const api = build(env);
    api.$('key').value = c.key || '';
    const p = api.$('stopall').onclick();
    const sync = api.$('stopall').disabled;
    await p;
    await new Promise((r) => setTimeout(r, 20));  // poll() не ждётся в onclick — дать ему завершиться
    out.click.push({ sync, calls: env.calls, alerts: env.alerts, after: api.$('stopall').disabled });
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def _sb_run(payload):
    res = subprocess.run(
        [NODE, "-e", SB_RUNNER],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    return json.loads(res.stdout.decode("utf-8"))


def _pj(status, **kw):
    base = {
        "kind": "local",
        "status": status,
        "progress": 10,
        "stage": "",
        "path": "C:\\media\\a.mp3",
        "items_total": None,
        "items_done": 0,
        "errors": [],
        "title": None,
    }
    base.update(kw)
    return base


@pytest.fixture
def node_required_stop_rerun():
    if not NODE:
        pytest.skip("node не найден: JS-проверки кнопки пропущены")


needs_node = pytest.mark.skipif(NODE is None, reason="node не найден — тесты страницы пропущены")


def i18n_text(key):
    return f"__api.all.find((e) => e.dataset.i18n === {json.dumps(key)}).textContent"


TEXTS_EXPR = (
    "JSON.stringify({h1: %s, sum: %s, go: %s, stopall: %s, lang: document.documentElement.lang,"
    " uilang: __api.byId.uilang.value})"
) % (i18n_text("h1"), i18n_text("sum"), i18n_text("go"), i18n_text("stopAll"))


JOB_ERR = {
    "id": "b2",
    "kind": "local",
    "path": "C:\\media\\x.mp4",
    "status": "done",
    "progress": 100,
    "outputs": ["C:\\in\\x.md"],
    "summary_outputs": [],
    "summary": True,
    "summary_error": "model down",
    "language": "en",
    "duration": 60,
    "errors": [],
    "items_total": None,
    "items_done": 0,
    "batched": False,
    "resumed": 0,
    "reruns": 0,
    "created": "2026-12-06T09:00:00",
}


def _stages_js(ws):
    stages = re.search(r"const STAGES=(.*?);\n", ws.WEB_PAGE, re.S)
    to_stage = re.search(r"^function tStage.*$", ws.WEB_PAGE, re.M)
    assert stages and to_stage, "STAGES/tStage not found on page"
    return stages.group(1), to_stage.group(0)


def _translate(ws, lang, texts):
    node = shutil.which("node")
    if not node:
        pytest.skip("node не установлен")
    arr, fn = _stages_js(ws)
    code = (
        f"let LANG={json.dumps(lang)};\nconst STAGES={arr};\n{fn}\n"
        f"const xs={json.dumps(texts, ensure_ascii=False)};\n"
        f"process.stdout.write(JSON.stringify(xs.map(tStage)));"
    )
    out = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


# ---------------------------------------------------------------- batched mode and resume after a restart


def test_page_mode_select_has_two_options(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '<select id="mode"' in page
    assert '<option value="" data-i18n="modeSeq">пофайлово' in page
    assert '<option value="batch" data-i18n="modeBatch">пакетно' in page


@needs_node
@pytest.mark.parametrize("mode, sent", [("", False), ("batch", True)])
def test_js_url_request_sends_batched_only_in_batch_mode(_ws_module, mode, sent):
    out = _run(_ws_module, action="go", dom={"urls": "https://www.youtube.com/watch?v=a", "mode": mode, "fmt": "md"})
    body = json.loads(out["rec"]["fetch"][0]["body"])
    assert body["url"] == "https://www.youtube.com/watch?v=a"
    assert ("batched" in body) is sent
    if sent:
        assert body["batched"] is True  # a JSON boolean, not a string


@needs_node
@pytest.mark.parametrize("mode, sent", [("", False), ("batch", True)])
def test_js_upload_sends_batched_form_field_only_in_batch_mode(_ws_module, mode, sent):
    out = _run(_ws_module, action="go", dom={"files": ["clip.mp3"], "mode": mode, "fmt": "md"})
    fields = out["rec"]["xhr"][0]["items"]
    assert (["batched", "true"] in fields) is sent
    assert out["rec"]["xhr"][0]["url"] == "/v1/upload"


@needs_node
def test_js_mode_restored_from_localstorage_and_used_for_request(_ws_module):
    out = _run(_ws_module, action="go", storage={"whisperMode": "batch"}, dom={"urls": "https://example.com/a"})
    assert out["mode"] == "batch"
    assert json.loads(out["rec"]["fetch"][0]["body"])["batched"] is True


@needs_node
def test_js_unknown_stored_mode_sends_no_batched(_ws_module):
    out = _run(_ws_module, action="go", storage={"whisperMode": "turbo"}, dom={"urls": "https://example.com/a"})
    assert "batched" not in json.loads(out["rec"]["fetch"][0]["body"])


@needs_node
def test_js_mode_change_persists_to_localstorage(_ws_module):
    out = _run(_ws_module, action="mode", newMode="batch")
    assert out["store"]["whisperMode"] == "batch"
    out = _run(_ws_module, action="mode", newMode="", storage={"whisperMode": "batch"})
    assert out["store"]["whisperMode"] == ""


@needs_node
def test_js_broken_localstorage_does_not_break_page(_ws_module):
    out = _run(_ws_module, action="go", failStorage=True, dom={"urls": "https://example.com/a", "mode": "batch"})
    assert out["rec"]["fetch"], "запрос всё равно уходит"
    assert json.loads(out["rec"]["fetch"][0]["body"])["batched"] is True


@needs_node
def test_js_job_list_shows_batched_and_resumed_tags(_ws_module):
    jobs = [
        {
            "id": "aa11",
            "kind": "local",
            "path": "C:\\\\x\\\\a.mp3",
            "status": "queued",
            "progress": 0,
            "stage": "",
            "batched": True,
            "resumed": 1,
            "outputs": [],
            "errors": [],
        },
        {
            "id": "bb22",
            "kind": "local",
            "path": "C:\\\\x\\\\b.mp3",
            "status": "done",
            "progress": 100,
            "stage": "",
            "batched": False,
            "resumed": 0,
            "outputs": [],
            "errors": [],
            "language": "ru",
            "duration": 60,
        },
    ]
    out = _run(_ws_module, action="poll", jobs=jobs)
    html = out["jobsHtml"]
    assert "пакетно" in html and "продолжена после перезапуска" in html
    assert html.count("продолжена после перезапуска") == 1
    assert html.count("пакетно") == 1
    assert "a.mp3" in html and "b.mp3" in html  # both rows rendered


@needs_node
def test_js_tags_absent_for_plain_jobs(_ws_module):
    jobs = [
        {
            "id": "cc33",
            "kind": "local",
            "path": "C:\\\\x\\\\c.mp3",
            "status": "queued",
            "progress": 0,
            "stage": "",
            "outputs": [],
            "errors": [],
        }
    ]
    out = _run(_ws_module, action="poll", jobs=jobs)
    assert "пакетно" not in out["jobsHtml"] and "продолжена" not in out["jobsHtml"]


# ---------------------------------------------------------------- delete dialog


def test_dialog_markup_before_script_with_three_actions(ws):
    page = ws.WEB_PAGE
    dlg = page.index("<dialog id=deldlg ")
    assert dlg < page.index("<script>"), "диалог должен быть в разметке до скрипта"
    assert page.index("</dialog>") < page.index("<script>")
    assert 'onclick="delDo(true)" data-i18n=delFiles' in page
    assert 'onclick="delDo(false)" data-i18n=delList' in page
    assert 'onclick="delDo(null)" data-i18n=delCancel' in page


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
    ru = json.loads(
        run_page(ws, jobs=[row], storage={"whisperLang": "ru"}, expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")[
            "result"
        ]
    )["j"]
    assert "title='Remove from queue'" in en and "title='Снять из очереди'" in ru
    run = job("running")
    en_run = json.loads(run_page(ws, jobs=[run], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    ru_run = json.loads(
        run_page(ws, jobs=[run], storage={"whisperLang": "ru"}, expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")[
            "result"
        ]
    )["j"]
    assert "title='Delete…'" in en_run and "title='Удалить…'" in ru_run


@needs_node
def test_open_for_queued_job_shows_plain_question(ws):
    expr = (
        "(() => { delJob('x1', false); return JSON.stringify({q: __api.byId.delq.textContent,"
        " log: __api.log, id: __api.byId.deldlg.dataset.id}); })()"
    )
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
    expr = (
        "(() => { delJob('a1', false); delJob('b2', true);"
        " return JSON.stringify({id: __api.byId.deldlg.dataset.id,"
        " q: __api.byId.delq.textContent}); })()"
    )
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
    out = run_page(
        ws, jobs=[job("done")], pre=SETUP + "delDo(null); delDo(false);", expr="JSON.stringify({log: __api.log})"
    )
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
    out = run_page(
        ws, jobs=[job("done")], pre=pre, expr="JSON.stringify(null)", postStatus=500, postText="disk is full"
    )
    assert out["alerts"] == ["Error 500: disk is full"]


@needs_node
def test_not_found_is_silent(ws):
    """404 — the job is already gone (deleted in another tab): no error shown, the list is refreshed."""
    pre = SETUP + "delJob('x1', false); delDo(false);"
    out = run_page(ws, jobs=[job("done")], pre=pre, expr="JSON.stringify(null)", postStatus=404, postText="{}")
    assert out["alerts"] == []
    assert [f["url"] for f in out["fetches"]].count("/v1/jobs") >= 2, "после ответа страница перечитывает список"


@needs_node
def test_dialog_buttons_translated_en(ws):
    expr = "JSON.stringify({files: %s, list: %s, cancel: %s, q: %s})" % (
        i18n_js("delFiles"),
        i18n_js("delList"),
        i18n_js("delCancel"),
        "__api.byId.delq.textContent",
    )
    out = run_page(ws, jobs=[job("done")], expr=expr)
    assert result(out) == {
        "files": "Delete with result files",
        "list": "Remove from list only",
        "cancel": "Cancel",
        "q": "",
    }


@needs_node
def test_dialog_buttons_translated_ru(ws):
    expr = "JSON.stringify({files: %s, list: %s, cancel: %s})" % (
        i18n_js("delFiles"),
        i18n_js("delList"),
        i18n_js("delCancel"),
    )
    out = run_page(ws, jobs=[job("done")], storage={"whisperLang": "ru"}, expr=expr)
    assert result(out) == {"files": "Удалить вместе с файлами", "list": "Только убрать из списка", "cancel": "Отмена"}


@needs_node
def test_switching_language_retranslates_dialog_buttons(ws):
    expr = "(() => { __api.setLang('ru'); return JSON.stringify({files: %s, cancel: %s}); })()" % (
        i18n_js("delFiles"),
        i18n_js("delCancel"),
    )
    out = run_page(ws, jobs=[job("done")], expr=expr)
    assert result(out) == {"files": "Удалить вместе с файлами", "cancel": "Отмена"}


# ---------------------------------------------------------------- live indicator


def test_header_has_live_indicator_markup(ws):
    page = ws.WEB_PAGE
    assert '<span id=live class=live title="Очередь пуста">' in page
    assert "<i class=dot></i><span id=livetxt></span>" in page
    assert page.index("<h1>") < page.index("id=live") < page.index("</h1>")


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


@pytest.mark.parametrize(
    "mode,text",
    [("status500", "ошибка 500"), ("badjson", "ошибка ответа"), ("throw", "нет связи"), ("status", "нет доступа")],
)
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


# ---------------------------------------------------------------- summary from a ready .md


@needs_node
def test_page_md_with_transcribe_shows_message_and_posts_nothing(ws):
    res = run_page(
        ws,
        pre="__api.submit(false)",
        expr="JSON.stringify({up: __api.byId.up.textContent, want: __api.t('mdNeedsSum')})",
        files=["Лекция.md"],
    )
    out = json.loads(res["result"])
    assert out["up"] == out["want"] and out["up"]  # the message text, not empty
    assert [f for f in res["fetches"] if f["method"] == "POST"] == []
    assert res["xhr"] == []


@needs_node
def test_page_md_mixed_with_transcribe_sends_nothing_at_all(ws):
    res = run_page(ws, pre="__api.submit(false)", expr="JSON.stringify(null)", files=["a.md", "b.mp3"])
    assert res["xhr"] == []


@needs_node
@pytest.mark.parametrize(
    "storage, expected",
    [
        ({"whisperLang": "ru"}, "ru"),  # nothing chosen: the page language
        ({"whisperLang": "ru", "whisperSumLang": "auto"}, "auto"),  # the chosen value is sent
    ],
)
def test_page_md_with_summary_posts_to_summary_endpoint_with_chosen_lang(ws, storage, expected):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", files=["Лекция.MD"], storage=storage)
    assert len(res["xhr"]) == 1
    x = res["xhr"][0]
    assert x["url"] == "/v1/summary/md" and x["method"] == "POST"
    assert ["files", "file:Лекция.MD"] in x["form"]
    assert ["summary_lang", expected] in x["form"]
    assert "summary" not in [k for k, _ in x["form"]]


@needs_node
@pytest.mark.parametrize(
    "storage, expected",
    [
        ({"whisperLang": "en"}, "ru"),  # no saved choice: follows the page language
        ({"whisperLang": "en", "whisperSumLang": "en"}, "en"),  # a saved choice stays
    ],
)
def test_page_setlang_moves_summary_language_only_without_saved_choice(ws, storage, expected):
    res = run_page(ws, pre='__api.setLang("ru")', expr="JSON.stringify(__api.byId.sumlang.value)", storage=storage)
    assert json.loads(res["result"]) == expected


@needs_node
def test_page_mixed_md_and_media_with_summary_splits_requests(ws):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", files=["a.md", "b.mp4"])
    assert [x["url"] for x in res["xhr"]] == ["/v1/summary/md", "/v1/upload"]
    md_form, media_form = res["xhr"][0]["form"], res["xhr"][1]["form"]
    assert ["files", "file:a.md"] in md_form and all(v != "file:b.mp4" for _, v in md_form)
    assert ["files", "file:b.mp4"] in media_form and all(v != "file:a.md" for _, v in media_form)
    assert ["summary", "true"] in media_form


@needs_node
def test_page_md_only_success_clears_file_picker(ws):
    res = run_page(
        ws,
        pre="__api.submit(true)",
        expr="JSON.stringify({files: __api.byId.files.value})",
        files=["a.md"],
        values={"files": "C:\\fakepath\\a.md"},
    )
    assert json.loads(res["result"])["files"] == ""


# ---------------------------------------------------------------- pagination


@needs_node
@pytest.mark.parametrize("n,buttons", [(0, 0), (1, 0), (20, 0), (21, 2), (47, 3), (200, 10), (350, 10)])
def test_number_of_pages(ws, n, buttons):
    names, pages = show(ws, jobs(n))
    assert pages.count("<button") == buttons
    if n:
        assert names == expect(0, min(n, 20))
        assert pages.count("aria-current=page") == (1 if buttons else 0)


@needs_node
def test_go_to_page(ws):
    names, pages = show(ws, jobs(47), "goPage(3)")
    assert names == expect(40, 47)
    assert "aria-current=page onclick='goPage(3)'" in pages


@needs_node
@pytest.mark.parametrize("page,first", [(99, 40), (0, 0), (-5, 0)])
def test_page_out_of_range_is_clamped(ws, page, first):
    assert show(ws, jobs(47), f"goPage({page})")[0] == expect(first, min(first + 20, 47))


@needs_node
def test_old_jobs_beyond_ten_pages_are_not_shown(ws):
    assert show(ws, jobs(350), "goPage(10)")[0] == expect(180, 200)


@needs_node
def test_running_job_is_first_even_from_far_page(ws):
    names, _ = show(ws, jobs(250, i240={"status": "running", "progress": 5, "stage": ""}))
    assert names == ["file240"] + expect(0, 19)


@needs_node
def test_queue_after_running_in_start_order_then_finished(ws):
    q = {"status": "queued", "progress": 0}
    js = jobs(
        5,
        i0=dict(q, created="2026-12-06T12:00:00"),
        i1=dict(q, created="2026-12-06T11:00:00"),
        i2=dict(q, created="2026-12-06T11:00:00"),
        i4={"status": "running", "progress": 5, "stage": ""},
    )
    assert show(ws, js)[0] == ["file004", "file001", "file002", "file000", "file003"]


@needs_node
def test_long_queue_is_never_hidden(ws):
    names, pages = show(
        ws, jobs(250, **{f"i{i}": {"status": "queued", "progress": 0} for i in range(250)}), "goPage(13)"
    )
    assert pages.count("<button") == 13 and names == expect(240, 250)


# ---------------------------------------------------------------- stop while a link downloads


@pytest.mark.usefixtures("isolated")
def test_page_has_english_stage_for_post_live():
    page = WS.WEB_PAGE
    assert '"скачиваю звук недавнего стрима (медленно):"' in page
    assert '"downloading a recent stream (slow):"' in page
    # order: the long label comes before the short "downloading audio:" (otherwise the translation does not apply)
    assert page.index("скачиваю звук недавнего стрима") < page.index('["распознаю:"')


# ---------------------------------------------------------------- stop and run again


@pytest.mark.usefixtures("_real_runners")
def test_page_wires_stop_and_rerun_endpoints(_ws_module):
    page = _ws_module.WEB_PAGE
    assert '"/v1/jobs/"+id+"/"+act' in page
    assert "jobAct('\"+id+\"','stop')" in page
    assert "jobAct('\"+id+\"','rerun')" in page


@pytest.mark.usefixtures("_real_runners")
@pytest.mark.usefixtures("node_required")
def test_live_toggles_stopall_button(_ws_module):
    seqs = [
        [
            [],
            [_pj("running")],
            [],
            [_pj("queued"), _pj("queued")],
            [_pj("done"), _pj("error"), _pj("stopped")],
            [_pj("running"), _pj("queued")],
            [_pj("removed")],
        ],
        [[_pj("queued")], [_pj("running", stage="останавливаю…")]],
    ]
    res = _sb_run({"body": _node_body(_ws_module), "live": [{"sequence": s} for s in seqs], "click": []})
    assert res["live"] == [[True, False, True, False, True, False, True], [False, False]]


@pytest.mark.usefixtures("_real_runners")
@pytest.mark.usefixtures("node_required")
def test_stopall_click_disables_posts_and_repolls(_ws_module):
    body = _node_body(_ws_module)
    cases = [
        {"mode": {"stop": "ok", "poll": "ok", "jobs": []}, "key": ""},
        {"mode": {"stop": "ok", "poll": "ok", "jobs": [_pj("running", stage="останавливаю…")]}, "key": "abc"},
        {"mode": {"stop": "401", "poll": "ok", "jobs": [_pj("queued")]}, "key": ""},
        {"mode": {"stop": "throw", "poll": "throw"}, "key": ""},
    ]
    res = _sb_run({"body": body, "live": [], "click": cases})["click"]
    ok, with_key, unauth, net = res
    # right after the click the button is disabled, POST goes to stop-all with the hdr() headers
    assert ok["sync"] is True
    assert ok["calls"][0] == {"url": "/v1/jobs/stop-all", "method": "POST", "headers": {}}
    assert ok["calls"][1]["url"] == "/v1/jobs"  # then poll
    assert ok["alerts"] == [] and ok["after"] is True  # no jobs — the button stays disabled
    assert with_key["calls"][0]["headers"] == {"Authorization": "Bearer abc"}
    assert with_key["calls"][1]["headers"] == {"Authorization": "Bearer abc"}
    assert with_key["after"] is False  # the job is still "stopping" — the button is available again
    assert unauth["alerts"] == ["Ошибка 401: Invalid API key"]
    assert unauth["after"] is False  # poll saw the queue
    assert net["alerts"] == ["Ошибка сети"]


@pytest.mark.usefixtures("_real_runners")
@pytest.mark.usefixtures("node_required")
def test_stopall_whitespace_key_sends_no_auth_header(_ws_module):
    cases = [{"mode": {"stop": "ok", "poll": "ok", "jobs": []}, "key": "  "}]
    res = _sb_run({"body": _node_body(_ws_module), "live": [], "click": cases})["click"][0]
    assert res["calls"][0]["headers"] == {}  # spaces in the key field are the same as empty


# ---------------------------------------------------------------- summaries through the text model


@needs_node
def test_page_default_language_is_english(ws):
    out = json.loads(run_page(ws, expr=TEXTS_EXPR)["result"])
    assert out == {
        "h1": "Whisper — speech to text",
        "sum": "Summary",
        "go": "Transcribe",
        "stopall": "■ Stop all",
        "lang": "en",
        "uilang": "en",
    }


@needs_node
def test_page_stored_ru_renders_russian(ws):
    out = json.loads(run_page(ws, expr=TEXTS_EXPR, storage={"whisperLang": "ru"})["result"])
    assert out == {
        "h1": "Whisper — распознавание речи",
        "sum": "Саммари",
        "go": "Распознать",
        "stopall": "■ Остановить все",
        "lang": "ru",
        "uilang": "ru",
    }


@needs_node
def test_page_switch_to_ru_and_back_rerenders(ws):
    res = run_page(ws, pre='__api.setLang("ru")', expr=TEXTS_EXPR)
    out = json.loads(res["result"])
    assert out["h1"].startswith("Whisper — распознавание") and out["sum"] == "Саммари"
    assert res["store"]["whisperLang"] == "ru"
    res = run_page(ws, pre='__api.setLang("ru"); __api.setLang("en")', expr=TEXTS_EXPR)
    assert json.loads(res["result"])["sum"] == "Summary"
    assert res["store"]["whisperLang"] == "en"


@needs_node
def test_page_unknown_stored_language_falls_back_to_en(ws):
    res = run_page(
        ws, expr="JSON.stringify({lang: __api.LANG(), h1: %s})" % i18n_text("h1"), storage={"whisperLang": "de"}
    )
    assert json.loads(res["result"]) == {"lang": "en", "h1": "Whisper — speech to text"}


@needs_node
def test_page_setlang_unknown_code_becomes_en(ws):
    res = run_page(
        ws, pre='__api.setLang("fr")', expr="JSON.stringify({lang: __api.LANG()})", storage={"whisperLang": "ru"}
    )
    assert json.loads(res["result"]) == {"lang": "en"}


@needs_node
def test_page_t_returns_key_for_unknown_and_translates_known(ws):
    res = run_page(ws, expr='JSON.stringify({u: __api.t("noSuchKey"), k: __api.t("sumTip")})')
    out = json.loads(res["result"])
    assert out["u"] == "noSuchKey"
    assert out["k"].startswith("Transcribe and make a thesis-style summary")


@needs_node
@pytest.mark.parametrize(
    "lang,expect",
    [
        ("en", {"sum": "Summary", "pick": "Choose files or paste links"}),
        ("ru", {"sum": "Саммари", "pick": "Выберите файлы или вставьте ссылки"}),
    ],
)
def test_page_sum_with_nothing_picked_shows_message_and_sends_nothing(ws, lang, expect):
    res = run_page(
        ws,
        pre="__api.submit(true)",
        expr="JSON.stringify({up: __api.byId.up.textContent})",
        storage={"whisperLang": lang},
    )
    assert json.loads(res["result"])["up"] == expect["pick"]
    assert [f for f in res["fetches"] if f["method"] == "POST"] == []
    assert res["xhr"] == []


@needs_node
@pytest.mark.parametrize(
    "storage, expected",
    [
        ({"whisperLang": "en"}, "en"),  # not chosen yet: follows the page language
        ({"whisperLang": "ru"}, "ru"),
        ({"whisperLang": "ru", "whisperSumLang": "en"}, "en"),  # a saved choice wins over the page language
        ({"whisperLang": "en", "whisperSumLang": "auto"}, "auto"),  # "as recorded"
    ],
)
def test_page_sum_button_sends_chosen_summary_language_for_links(ws, storage, expected):
    res = run_page(
        ws,
        pre="__api.submit(true)",
        expr="JSON.stringify(null)",
        storage=storage,
        values={"urls": "https://example.com/v/1"},
    )
    posts = [f for f in res["fetches"] if f["url"] == "/v1/url/transcribe"]
    assert len(posts) == 1
    body = json.loads(posts[0]["body"])
    assert body["url"] == "https://example.com/v/1"
    assert body["summary"] is True and body["summary_lang"] == expected


@needs_node
def test_page_go_button_sends_no_summary_fields(ws):
    res = run_page(
        ws, pre="__api.submit(false)", expr="JSON.stringify(null)", values={"urls": "https://example.com/v/1"}
    )
    body = json.loads([f for f in res["fetches"] if f["url"] == "/v1/url/transcribe"][0]["body"])
    assert "summary" not in body and "summary_lang" not in body


@needs_node
def test_page_sum_upload_formdata_has_summary_flag_and_language(ws):
    res = run_page(
        ws, pre="__api.submit(true)", expr="JSON.stringify(null)", storage={"whisperLang": "ru"}, files=["лекция.mp4"]
    )
    assert len(res["xhr"]) == 1
    form = res["xhr"][0]["form"]
    assert ["files", "file:лекция.mp4"] in form
    assert ["summary", "true"] in form
    assert ["summary_lang", "ru"] in form


@needs_node
def test_page_go_upload_has_no_summary_fields(ws):
    res = run_page(ws, pre="__api.submit(false)", expr="JSON.stringify(null)", files=["a.mp4"])
    keys = [k for k, _ in res["xhr"][0]["form"]]
    assert "summary" not in keys and "summary_lang" not in keys


@needs_node
def test_page_stage_translation_en_and_ru(ws):
    cases = [
        ("делаю саммари: lec.mp4", "summarizing: lec.mp4"),
        ("распознаю: 2/3 x", "transcribing: 2/3 x"),
        ("останавливаю…", "stopping…"),
        ("скачиваю звук: a.mp3", "downloading audio: a.mp3"),
        ("упаковываю zip", "packing zip"),
        ("что-то новое", "что-то новое"),
    ]
    expr = "JSON.stringify(%s.map((s) => __api.tStage(s)))" % json.dumps([c[0] for c in cases])
    en = json.loads(run_page(ws, expr=expr)["result"])
    assert en == [c[1] for c in cases]
    ru = json.loads(run_page(ws, expr=expr, storage={"whisperLang": "ru"})["result"])
    assert ru == [c[0] for c in cases]


@needs_node
def test_page_stage_translation_keeps_empty_values(ws):
    res = run_page(ws, expr='JSON.stringify([__api.tStage(""), __api.tStage(null), __api.tStage(undefined)])')
    assert json.loads(res["result"]) == ["", None, None]


@needs_node
def test_page_job_rows_show_summary_links_tag_and_error(ws):
    res = run_page(ws, jobs=[JOB_OK, JOB_ERR], expr="JSON.stringify({jobs: __api.byId.jobs.innerHTML})")
    html_rows = json.loads(res["result"])["jobs"]
    assert html_rows.count("result?summary=1&fmt=md") == 1
    assert html_rows.count("result?fmt=md") == 2  # one transcript per line
    assert "summary.md" in html_rows
    assert " · with summary" in html_rows
    assert "summary failed: model down" in html_rows
    assert res["errors"] == []


@needs_node
def test_page_job_rows_russian_labels(ws):
    res = run_page(
        ws,
        jobs=[JOB_OK, JOB_ERR],
        storage={"whisperLang": "ru"},
        expr="JSON.stringify({jobs: __api.byId.jobs.innerHTML})",
    )
    html_rows = json.loads(res["result"])["jobs"]
    assert "саммари.md" in html_rows and " · с саммари" in html_rows
    assert "саммари не сделано: model down" in html_rows


@needs_node
def test_page_stopall_error_alert_is_translated(ws):
    res = run_page(ws, pre="__api.byId.stopall.onclick()", expr="JSON.stringify(null)", postStatus=500, postText="nope")
    assert res["alerts"] == ["Error 500: nope"]


@needs_node
def test_page_stopall_network_error_alert_is_translated(ws):
    res = run_page(
        ws, pre="__api.byId.stopall.onclick()", expr="JSON.stringify(null)", netFail=True, storage={"whisperLang": "ru"}
    )
    assert "Ошибка сети" in res["alerts"]


@needs_node
def test_page_every_i18n_key_exists_in_both_languages(ws):
    res = run_page(ws, expr="JSON.stringify({en: Object.keys(__api.I18N.en), ru: Object.keys(__api.I18N.ru)})")
    keys = json.loads(res["result"])
    assert sorted(keys["en"]) == sorted(keys["ru"])
    used = set(re.findall(r'data-i18n(?:-title|-ph)?="(\w+)"', ws.WEB_PAGE))
    assert used <= set(keys["en"])


@needs_node
def test_page_script_calls_to_t_have_english_text(ws):
    script = page_script(ws.WEB_PAGE)
    called = set(re.findall(r'\bt\("(\w+)"\)', script))
    res = run_page(ws, expr="JSON.stringify(Object.keys(__api.I18N.en))")
    assert called <= set(json.loads(res["result"]))


# ---------------------------------------------------------------- summary progress, summary language, rerun of finished jobs


@pytest.mark.usefixtures("llm_srv")
@needs_node
@pytest.mark.parametrize(
    "status, again, sym",
    [
        ("done", True, "↻"),
        ("stopped", True, "▶"),
        ("error", True, "▶"),
        ("queued", False, None),
        ("running", False, None),
    ],
)
def test_page_again_button_only_for_wanted_statuses(ws, status, again, sym):
    row = dict(json.loads(json.dumps(JOB_OK)), id="x1", status=status)
    html = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    if sym:  # the "run again" button with the right icon (▶ for stopped/error, ↻ for done)
        assert html.count(f"onclick=\"jobAct('x1','rerun')\">{sym}</button>") == 1
        assert html.count("jobAct('x1','rerun')") == 1
        assert ("↻" in html) == (sym == "↻")
    else:
        assert "jobAct('x1','rerun')" not in html and "↻" not in html
    assert "delJob('x1'," in html  # ✕ stays for all statuses (the running flag is a separate argument)


@pytest.mark.usefixtures("llm_srv")
@needs_node
def test_page_done_again_title_is_per_language(ws):
    row = dict(JOB_OK, id="x2", status="done")
    en = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    ru = json.loads(
        run_page(ws, jobs=[row], storage={"whisperLang": "ru"}, expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")[
            "result"
        ]
    )["j"]
    assert "Run again from scratch" in en and "Перезапустить заново" in ru
    assert "Перезапустить заново" not in en and "Run again from scratch" not in ru


@pytest.mark.usefixtures("llm_srv")
@needs_node
def test_page_done_url_playlist_also_gets_again_button(ws):
    row = dict(JOB_OK, id="x3", status="done", kind="url", items_total=5)
    html = json.loads(run_page(ws, jobs=[row], expr="JSON.stringify({j: __api.byId.jobs.innerHTML})")["result"])["j"]
    assert html.count("↻") == 1 and "jobAct('x3','rerun')" in html


# ---------------------------------------------------------------- page


def test_page_has_dec_helper_using_decodeURI(ws):
    page = ws.WEB_PAGE
    assert "function dec(u)" in page
    assert "decodeURI(u)" in page
    assert "return u}" in page  # on a decoding error return the original string
    assert "esc(dec(j.path))" in page


# ---------------------------------------------------------------- YouTube block, cookies and the waiting queue


@pytest.mark.usefixtures("_isolate")
def test_page_translates_waiting_stage_from_worker(ws, monkeypatch):
    monkeypatch.setattr(url_job, "run_url_job", _block_run(lambda: YtBlocked(True)))
    put_job_youtube_block(ws, youtube_job("pg1"))
    run_worker(ws, "pg1")
    stage = ws.JOBS["pg1"]["stage"]
    en = _translate(ws, "en", [stage])[0]
    assert en.startswith("YouTube is blocking requests, no cookies set up — retry at ")
    assert _translate(ws, "ru", [stage]) == [stage]


@pytest.mark.usefixtures("_isolate")
@pytest.mark.parametrize(
    "ru,en",
    [
        (
            "YouTube блокирует запросы, cookies не подключены — повтор в 12:00",
            "YouTube is blocking requests, no cookies set up — retry at 12:00",
        ),
        (
            "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново — повтор в 03:15",
            "YouTube is blocking requests even with cookies: sign in to YouTube again — retry at 03:15",
        ),
        ("YouTube блокирует запросы, cookies не подключены", "YouTube is blocking requests, no cookies set up"),
        (
            "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново",
            "YouTube is blocking requests even with cookies: sign in to YouTube again",
        ),
    ],
)
def test_page_stage_translations(ws, ru, en):
    assert _translate(ws, "en", [ru]) == [en]


@pytest.mark.usefixtures("_isolate")
def test_page_old_stage_translations_still_work(ws):
    assert _translate(ws, "en", ["через 5 мин"]) == ["in 5 мин"]
    assert _translate(ws, "en", ["ждёт продолжения после перезапуска"]) == ["waiting to resume after restart"]


@pytest.mark.usefixtures("_isolate")
def test_page_error_text_is_translated_for_error_jobs(ws):
    err = "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново"
    assert _translate(ws, "en", [err]) == ["YouTube is blocking requests even with cookies: sign in to YouTube again"]


@pytest.mark.usefixtures("_isolate")
def test_page_error_handler_uses_stage_translation(ws):
    # errors are shown through tStage (like stages): otherwise the English page would show Russian text
    assert "esc(tStage(j.error))" in ws.WEB_PAGE
