"""Граничные случаи саммари из готового .md: загрузка (POST /v1/summary/md), задача kind="md" (ошибки, повтор,
стоп, удаление с файлами, stop-all), перезапуск (восстановление из STATE_FILE), пачка вместе с аудио в очереди,
GET /v1/jobs/{id}/result, страница (node). Офлайн: Whisper, llama-server и выгрузки — заглушки из test_summary.py.
Ошибки приложения помечены xfail(strict=True) с префиксом BUG."""
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.summary.llm as llm_mod
from app import config, models as models_mod, transcribe as transcribe_mod, uploads
from app.jobs import md_summary, store, worker as worker_mod
from test_md_summary import MD, enqueue_md, post_md  # хелперы тех же тестов
from test_summary import (  # фикстуры и хелперы тестов саммари
    FakeManager, _idle_worker, asgi_call, enqueue_local, llm_srv, local_env, multipart, needs_node,
    real_runners, run_page)

REAL_QUEUE = store.JOB_QUEUE  # очередь, которую читает общий воркер (тесты подменяют store.JOB_QUEUE на время)


# ------------------------------------------------------------ помощники

@pytest.fixture
def parked(monkeypatch):
    """Задачи попадают в очередь, которую воркер не читает: состояние «в очереди» без запуска."""
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    return q


def use_real_queue(monkeypatch):
    monkeypatch.setattr(store, "JOB_QUEUE", REAL_QUEUE)


def hold_chat(llm):
    """Саммари держится на старте потока llama-server, пока тест не отпустит. Возвращает (entered, release)."""
    entered, release = threading.Event(), threading.Event()

    def hook():
        entered.set()
        release.wait(10)
    llm.before_stream = hook
    return entered, release


def hold_audio(ws, env, name):
    """Аудио без саммари, которое держит воркер, пока тест не отпустит (задача «занимает» очередь)."""
    env.gates[name] = threading.Event()
    job, _ = enqueue_local(ws, env, name, summary=False)
    return job, env.gates[name]


def spy(monkeypatch, env):
    """Порядок шагов: ("tr", метка) распознавание, ("sum", имя) саммари, ("whisper_unload",) выгрузка Whisper."""
    order = []
    prev_tr = transcribe_mod.transcribe_audio  # уже подменён фейком из local_env (с воротами)
    real_js = store.job_summary
    real_unload = env.mgr.unload

    def tr(audio, *a, label="", **kw):
        name = label.split(" ")[-1]                          # метка: «job <id> <имя>»
        order.append(("tr", name))
        return prev_tr(audio, *a, label=label, **kw)

    def js(job, md_text, out_dir, stem, where, **kw):
        order.append(("sum", where))
        return real_js(job, md_text, out_dir, stem, where, **kw)

    def unload(*a, **kw):
        order.append(("whisper_unload",))
        return real_unload(*a, **kw)

    monkeypatch.setattr(transcribe_mod, "transcribe_audio", tr)
    monkeypatch.setattr(store, "job_summary", js)
    monkeypatch.setattr(env.mgr, "unload", unload)
    return order


def md_file(folder, name, data=MD):
    p = Path(folder) / name
    p.write_bytes(data)
    return p


def fixed_clock(monkeypatch):
    """Суффикс времени детерминирован: 10:00:00 для всех запросов теста."""
    class FixedDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 9, 10, 0, 0)
    monkeypatch.setattr(uploads, "datetime", FixedDT)


def set_inbox(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INBOX_DIR", str(tmp_path / "inbox"))
    return tmp_path / "inbox"


def no_files(folder):
    """Папки дня могут остаться (их создаёт day_dir); важно — что ни одного файла не сохранено."""
    return not folder.exists() or not any(p.is_file() for p in folder.rglob("*"))


def post_raw(ws, files, fields=None):
    body, ctype = multipart(fields or {}, files=files)
    return asgi_call(ws, "POST", "/v1/summary/md", multipart=(body, ctype))


# ============================================================ 1. загрузка: имена и файлы

def test_upper_case_extension_accepted(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("LEC.MD", MD)])
    assert r["status"] == 200, r["body"]
    assert Path(r["json"]["jobs"][0]["path"]).name == "LEC.MD"


def test_cyrillic_and_spaces_in_name_kept_as_is(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    name = "Лекция 1 (черновик) №2.md"
    r = post_md(ws, [(name, MD)])
    assert r["status"] == 200, r["body"]
    job = r["json"]["jobs"][0]
    assert Path(job["path"]).name == name and Path(job["path"]).read_bytes() == MD


def test_windows_path_in_filename_is_cut_to_name(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("..\\..\\evil\\lec.md", MD)])
    assert r["status"] == 200, r["body"]
    p = Path(r["json"]["jobs"][0]["path"])
    assert p.name == "lec.md" and p.parent.parent == inbox   # внутри папки дня, не выше INBOX


@pytest.mark.parametrize("name", ["notes.md.mp3", "lec.mdx", "lec.md.", "lec.md/evil.mp3", "lec.md "])
def test_names_that_only_look_like_md_rejected(ws, monkeypatch, tmp_path, name):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("ok.md", MD), (name, MD)])
    assert r["status"] == 400, name
    assert no_files(inbox) and not ws.JOBS


@pytest.mark.xfail(strict=True, reason="BUG: app/uploads.py:_safe_name strip(\" .\") — имя «.md» становится «md», "
                                       "файл сохраняется без суффикса .md")
def test_bare_dot_md_name_keeps_md_suffix(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [(".md", MD)])
    assert r["status"] == 200, r["body"]
    assert Path(r["json"]["jobs"][0]["path"]).suffix == ".md"


def test_same_name_in_two_requests_no_overwrite(ws, monkeypatch, tmp_path):
    """Повтор того же файла отдельным запросом: второй не затирает первый, получает суффикс времени."""
    set_inbox(monkeypatch, tmp_path)
    fixed_clock(monkeypatch)
    a = post_md(ws, [("lec.md", b"# first\n")])["json"]["jobs"][0]
    b = post_md(ws, [("lec.md", b"# second\n")])["json"]["jobs"][0]
    assert a["path"] != b["path"]
    assert Path(a["path"]).read_bytes() == b"# first\n"
    assert Path(b["path"]).read_bytes() == b"# second\n"
    assert Path(b["path"]).name == "lec_100000.md"


@pytest.mark.xfail(strict=True, reason="BUG: app/uploads.py:save_upload — при третьем одноимённом файле в одном "
                                       "запросе суффикс времени уже занят вторым, он перезаписывается")
def test_three_same_name_files_in_one_request_none_overwritten(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    fixed_clock(monkeypatch)
    r = post_md(ws, [("a.md", b"# one\n"), ("a.md", b"# two\n"), ("a.md", b"# three\n")])
    assert r["status"] == 200, r["body"]
    contents = [Path(j["path"]).read_bytes() for j in r["json"]["jobs"]]
    assert contents == [b"# one\n", b"# two\n", b"# three\n"]


def test_second_file_too_large_keeps_nothing(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 2 * uploads.CHUNK)  # лимит 2 МБ
    r = post_md(ws, [("a.md", MD), ("b.md", b"x" * (2 * uploads.CHUNK + 1))])
    assert r["status"] == 400 and "больше" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS                         # и первый, и недокачанный — удалены


def test_size_limit_boundary_exact_ok_plus_one_rejected(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 40)
    assert post_md(ws, [("ok.md", b"#" * 40)])["status"] == 200
    bad = post_md(ws, [("big.md", b"#" * 41)])
    assert bad["status"] == 400 and "больше" in bad["body"].decode("utf-8")
    assert not list(inbox.rglob("big.md"))


def test_non_utf8_second_file_removes_first(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("a.md", MD), ("b.md", b"\xff\xfe\x00")])
    assert r["status"] == 400 and "UTF-8" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS


def test_bom_only_file_is_empty(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("a.md", b"\xef\xbb\xbf")])
    assert r["status"] == 400 and "пустой" in r["body"].decode("utf-8")


def test_valid_md_then_audio_in_batch_keeps_nothing(ws, monkeypatch, tmp_path):
    """Расширения проверяются до сохранения: ни один файл пачки не остаётся на диске."""
    inbox = set_inbox(monkeypatch, tmp_path)
    r = post_md(ws, [("a.md", MD), ("b.mp3", b"ID3")])
    assert r["status"] == 400 and "b.mp3" in r["body"].decode("utf-8")
    assert no_files(inbox) and not ws.JOBS


def test_no_file_part_is_422_not_500(ws, monkeypatch, tmp_path):
    set_inbox(monkeypatch, tmp_path)
    assert post_raw(ws, [], {"summary_lang": "ru"})["status"] == 422


@pytest.mark.parametrize("sent,expect", [(None, "en"), ("ru", "ru"), ("xx", "en"), ("", "en")])
def test_summary_lang_default_and_unknown_fall_back_to_en(ws, monkeypatch, tmp_path, sent, expect):
    set_inbox(monkeypatch, tmp_path)
    fields = {} if sent is None else {"summary_lang": sent}
    r = post_raw(ws, [("files", "a.md", MD)], fields)
    assert r["status"] == 200, r["body"]
    assert r["json"]["jobs"][0]["summary_lang"] == expect


def test_api_key_missing_keeps_nothing(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "API_KEY", "secret")
    r = post_raw(ws, [("files", "a.md", MD)])  # без заголовка Authorization
    assert r["status"] == 401
    assert no_files(inbox) and not ws.JOBS


def test_parallel_uploads_with_distinct_names_all_kept(ws, monkeypatch, tmp_path):
    inbox = set_inbox(monkeypatch, tmp_path)
    results, lock = [], threading.Lock()

    def go(i):
        r = post_md(ws, [(f"lec {i}.md", MD + str(i).encode())])
        with lock:
            results.append(r)
    threads = [threading.Thread(target=go, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert [r["status"] for r in results] == [200] * 5
    assert len({j["id"] for r in results for j in r["json"]["jobs"]}) == 5
    assert len(list(inbox.rglob("lec *.md"))) == 5


# ============================================================ 2. задача kind="md": выполнение и ошибки

@pytest.mark.xfail(strict=True, reason="BUG: app/jobs/store.py:summary_lang_for / job_summary — для kind=md язык, "
                                       "который шлёт страница (summary_lang), затирается на «en», если в .md нет "
                                       "frontmatter language (job['language'] пуст у md-задач)")
def test_md_summary_language_from_request_is_used(ws, local_env):
    _idle_worker(ws)
    p = md_file(local_env.tmp, "page_ru.md")
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == "ru"


def test_md_frontmatter_language_wins_over_request(ws, local_env):
    """.md, сделанный этим сервером (frontmatter language), сохраняет язык записи."""
    _idle_worker(ws)
    text = "---\nlanguage: ru\n---\n# Лекция\n\nтекст\n".encode("utf-8")
    p = md_file(local_env.tmp, "fm.md", text)
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "en")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert job["summary_lang"] == "ru"


def test_md_job_emptied_after_enqueue_is_error(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "blocker.mp3")      # воркер занят, md ждёт в очереди
    p = md_file(local_env.tmp, "emptied.md")
    job, ev = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    p.write_bytes(b"  \n")
    gate.set()
    assert ev.wait(10) and job["status"] == "error" and "пустой" in job["error"]


def test_md_job_too_big_at_run_is_error(ws, local_env, monkeypatch):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "blocker2.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "grew.md"), local_env.tmp, "ru")
    monkeypatch.setattr(md_summary, "MAX_MD_BYTES", 5)      # лимит ужесточён после постановки
    gate.set()
    assert ev.wait(10) and job["status"] == "error" and "больше" in job["error"]


def test_md_summary_empty_model_reply_is_error_without_file(ws, local_env):
    _idle_worker(ws)
    local_env.llm.reply = []                                # модель ответила пусто
    job, ev = enqueue_md(local_env, "empty_reply.md")
    assert ev.wait(10) and job["status"] == "error"
    assert "пуст" in job["error"]
    assert not (local_env.tmp / "summary_empty_reply.md").exists()
    assert job["summary_outputs"] == []


def test_md_summary_error_then_rerun_succeeds(ws, local_env, wait_for):
    _idle_worker(ws)
    local_env.llm.chat_code = 500
    job, ev = enqueue_md(local_env, "retry.md")
    assert ev.wait(10) and job["status"] == "error"
    local_env.llm.chat_code = 200
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert (local_env.tmp / "summary_retry.md").is_file()
    assert "summary_error" not in job and job["error"] is None


def test_md_job_rerun_of_queued_is_409(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_q.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "q.md"), local_env.tmp, "ru")
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 409
    gate.set()
    assert ev.wait(10) and job["status"] == "done"


def test_md_job_result_plain_404_summary_200(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "res.md")
    assert ev.wait(10) and job["status"] == "done", job.get("error")
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?fmt=md")["status"] == 404   # расшифровки нет
    summ = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert summ["status"] == 200
    assert summ["body"] == (local_env.tmp / "summary_res.md").read_bytes()
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=json")["status"] == 404


def test_md_job_result_404_while_queued(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_r.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "waiting.md"), local_env.tmp, "ru")
    assert asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")["status"] == 404
    gate.set()
    assert ev.wait(10)


# ============================================================ 3. стоп, удаление, stop-all

def test_stop_queued_md_never_runs(ws, local_env):
    _idle_worker(ws)
    _, gate = hold_audio(ws, local_env, "hold_s.mp3")
    job, ev = md_summary.enqueue_md_summary(md_file(local_env.tmp, "skip.md"), local_env.tmp, "ru")
    r = asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    assert r["status"] == 200 and r["json"]["was"] == "queued"
    assert job["status"] == "stopped"
    gate.set()
    time.sleep(0.3)                                         # воркер доберётся до снятой задачи
    assert job["status"] == "stopped"
    assert not (local_env.tmp / "summary_skip.md").exists()
    assert local_env.llm.requests == []


def test_stop_running_md_writes_nothing_and_unloads(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "stop_me.md")
    assert entered.wait(10)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")["status"] == 200
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped", job.get("error")
    assert not (local_env.tmp / "summary_stop_me.md").exists()
    assert local_env.mgr.unloads >= 1 and local_env.unloads == [1]


def test_stop_then_rerun_md_makes_summary(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    job, ev = enqueue_md(local_env, "again.md")
    assert entered.wait(10)
    asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/stop")
    release.set()
    local_env.llm.before_stream = None
    assert ev.wait(10) and job["status"] == "stopped"
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    wait_for(lambda: job["status"] in ("done", "error"), timeout=10, msg="rerun finished")
    assert job["status"] == "done", job.get("error")
    assert (local_env.tmp / "summary_again.md").is_file()


def test_delete_done_md_with_files_removes_summary_keeps_source(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "del.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_del.md"
    assert summary.is_file()
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["deleted"] == 1
    assert not summary.exists()
    assert Path(job["path"]).is_file()                      # загруженный .md не трогается (как исходник аудио)
    assert job["id"] not in ws.JOBS


def test_delete_done_md_without_files_keeps_summary(ws, local_env):
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "keep.md")
    assert ev.wait(10) and job["status"] == "done"
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}")
    assert r["status"] == 200 and r["json"]["deleted"] == 0
    assert (local_env.tmp / "summary_keep.md").is_file()


def test_delete_queued_md_with_files_removes_nothing(ws, local_env, parked):
    _idle_worker(ws)
    p = md_file(local_env.tmp, "qdel.md")
    job, _ = md_summary.enqueue_md_summary(p, local_env.tmp, "ru")
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["was"] == "queued" and r["json"]["deleted"] == 0
    assert p.is_file() and job["id"] not in ws.JOBS


def test_delete_running_md_with_files_removes_old_summary_after_stop(ws, local_env, wait_for):
    """Повтор готовой задачи, ✕ с файлами во время прогона: прежнее саммари снимается после остановки."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "rdel.md")
    assert ev.wait(10) and job["status"] == "done"
    summary = local_env.tmp / "summary_rdel.md"
    assert summary.is_file()
    entered, release = hold_chat(local_env.llm)
    assert asgi_call(ws, "POST", f"/v1/jobs/{job['id']}/rerun")["status"] == 200
    assert entered.wait(10)
    r = asgi_call(ws, "DELETE", f"/v1/jobs/{job['id']}?files=true")
    assert r["status"] == 200 and r["json"]["pending"] is True
    release.set()
    local_env.llm.before_stream = None
    wait_for(lambda: job["id"] not in ws.JOBS, timeout=10, msg="removed after stop")
    assert not summary.exists()
    assert Path(job["path"]).is_file()


def test_stop_all_with_running_and_queued_md(ws, local_env, wait_for):
    _idle_worker(ws)
    entered, release = hold_chat(local_env.llm)
    j1, e1 = enqueue_md(local_env, "sa1.md")
    assert entered.wait(10)
    # второй — в очереди за первым (воркер занят первым)
    j2, _ = md_summary.enqueue_md_summary(md_file(local_env.tmp, "sa2.md"), local_env.tmp, "ru", deferred=True)
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert r["status"] == 200
    assert r["json"]["stopping"] == [j1["id"]] and r["json"]["stopped"] == [j2["id"]]
    assert local_env.mgr.unloads == 0 and local_env.unloads == []  # выгрузит воркер, когда остановит идущую
    release.set()
    local_env.llm.before_stream = None
    assert e1.wait(10) and j1["status"] == "stopped"
    wait_for(lambda: local_env.unloads == [1], timeout=10, msg="single LLM unload")
    assert local_env.mgr.unloads == 1
    assert not (local_env.tmp / "summary_sa1.md").exists() and not (local_env.tmp / "summary_sa2.md").exists()


def test_stop_all_queued_md_batch_unloads_once(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    fm = FakeManager()
    monkeypatch.setattr(models_mod, "manager", fm)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    jobs = [md_summary.enqueue_md_summary(md_file(tmp_path, n), tmp_path, "ru", deferred=True)[0]
            for n in ("b1.md", "b2.md", "b3.md")]
    r = asgi_call(ws, "POST", "/v1/jobs/stop-all")
    assert sorted(r["json"]["stopped"]) == sorted(j["id"] for j in jobs)
    assert unloads == [1] and fm.unloads == 1


def test_stop_last_deferred_md_unloads_llm_only_when_last(ws, parked, monkeypatch, tmp_path):
    _idle_worker(ws)
    unloads = []
    monkeypatch.setattr(worker_mod, "unload_llm_async", lambda: unloads.append(1))
    a = md_summary.enqueue_md_summary(md_file(tmp_path, "s1.md"), tmp_path, "ru", deferred=True)[0]
    b = md_summary.enqueue_md_summary(md_file(tmp_path, "s2.md"), tmp_path, "ru", deferred=True)[0]
    assert asgi_call(ws, "POST", f"/v1/jobs/{a['id']}/stop")["status"] == 200
    assert unloads == []                                    # b ещё ждёт саммари пачки
    assert asgi_call(ws, "POST", f"/v1/jobs/{b['id']}/stop")["status"] == 200
    assert unloads == [1]                                   # последняя отложенная снята — модель выгружена


# ============================================================ 4. перезапуск (STATE_FILE)

def _write_state(jobs):
    Path(config.STATE_FILE).write_text(
        json.dumps({"version": 1, "saved": "2026-12-09T10:00:00", "jobs": jobs}, ensure_ascii=False),
        encoding="utf-8")


def _md_job(env, name, deferred=False, **changes):
    """Задача kind=md в том виде, как её сохранил бы save_jobs (очередь подменена — воркер её не берёт)."""
    job, _ = md_summary.enqueue_md_summary(md_file(env.tmp, name), env.tmp, "ru", deferred=deferred)
    job = dict(job)
    job.update(changes)
    return job


def _reset_with_state(ws, jobs):
    with ws.JOBS_LOCK:
        ws.JOBS.clear()
        ws.JOB_EVENTS.clear()
    _write_state(jobs)


def test_restart_queued_md_summarized_without_whisper(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "restart.md")
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    assert store.restore_jobs() == 1
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "done", restored.get("error")
    assert (local_env.tmp / "summary_restart.md").is_file()
    assert local_env.calls == [] and local_env.mgr.unloads == 0   # Whisper не вызывался


def test_restart_running_md_resumes_and_counts(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "resume.md", status="running", started="2026-12-09T10:00:00")
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    assert store.restore_jobs() == 1
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "done", restored.get("error")
    assert restored["resumed"] == 1 and restored["interrupts"] == 1


def test_restart_running_md_with_stop_requested_is_stopped(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    job = _md_job(local_env, "stopped_restart.md", status="running", stop_requested=True)
    parked.queue.clear()                                    # постановка задачи в тесте — не то, что проверяем
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0
    assert ws.JOBS[job["id"]]["status"] == "stopped"
    assert parked.empty()                                   # restore не ставит остановленную в очередь


def test_restart_md_over_max_resumes_is_error(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    job = _md_job(local_env, "loop.md", status="running", interrupts=config.MAX_RESUMES, resumed=5)
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0
    assert ws.JOBS[job["id"]]["status"] == "error"
    assert "прерывалась" in ws.JOBS[job["id"]]["error"]


def test_restart_md_source_deleted_is_error_not_stuck(ws, local_env, parked, monkeypatch, wait_for):
    _idle_worker(ws)
    job = _md_job(local_env, "vanished.md")
    Path(job["path"]).unlink()
    _reset_with_state(ws, [job])
    use_real_queue(monkeypatch)
    store.restore_jobs()
    restored = ws.JOBS[job["id"]]
    wait_for(lambda: restored["status"] in ("done", "error"), timeout=10, msg="restored finished")
    assert restored["status"] == "error" and "не найден" in restored["error"]


def test_restart_done_md_summary_still_downloadable(ws, local_env, parked, monkeypatch):
    _idle_worker(ws)
    summary = local_env.tmp / "summary_kept.md"
    summary.write_text("# саммари\n", encoding="utf-8")
    job = _md_job(local_env, "kept.md", status="done", progress=100, outputs=[str(summary)],
                  summary_outputs=[str(summary)])
    _reset_with_state(ws, [job])
    assert store.restore_jobs() == 0                        # готовая — не в очередь
    r = asgi_call(ws, "GET", f"/v1/jobs/{job['id']}/result?summary=1&fmt=md")
    assert r["status"] == 200 and r["body"] == summary.read_bytes()


def test_restart_orders_audio_and_plain_md_before_deferred_batch(ws, local_env, parked, monkeypatch):
    """Восстановление: отложенное саммари пачки — после всех распознаваний и обычных задач."""
    _idle_worker(ws)
    audio = {"id": "aud00001", "kind": None, "path": str(local_env.tmp / "x.mp3"), "status": "queued",
             "created": "2026-12-09T09:00:00", "started": None, "summary": True, "formats": ["md"],
             "output_dir": str(local_env.tmp), "summary_lang": "en", "summary_outputs": [], "outputs": []}
    batch = _md_job(local_env, "batch_a.md", deferred=True, status="queued", created="2026-12-09T08:00:00")
    plain_md = _md_job(local_env, "plain.md", status="queued", created="2026-12-09T10:00:00")
    _reset_with_state(ws, [batch, plain_md, audio])
    q = queue.Queue()
    monkeypatch.setattr(store, "JOB_QUEUE", q)
    store.restore_jobs()
    order = []
    while not q.empty():
        order.append(q.get())
    assert order == [audio["id"], plain_md["id"], batch["id"]]


# ============================================================ 5. пачка .md вместе с аудио в очереди

def test_mixed_queue_audio_then_md_batch_then_audio_summary(ws, local_env, monkeypatch, wait_for):
    """Очередь: распознавание A (держим) → пачка .md из двух → аудио B с саммари."""
    _idle_worker(ws)
    order = spy(monkeypatch, local_env)
    jx, gate = hold_audio(ws, local_env, "gate.mp3")
    wait_for(lambda: jx["status"] == "running", msg="gate running")
    m1, e1 = enqueue_md(local_env, "m1.md", deferred=True)
    m2, e2 = enqueue_md(local_env, "m2.md", deferred=True)
    jy, ey = enqueue_local(ws, local_env, "y.mp3", summary=True, lang="ru")
    gate.set()
    assert ey.wait(15) and jy["status"] == "done", jy.get("error")
    assert m1["status"] == m2["status"] == "done"
    assert order[0] == ("tr", "gate.mp3")
    i = order.index
    assert i(("sum", "m1.md")) < i(("sum", "m2.md")) < i(("tr", "y.mp3")) < i(("sum", "y.mp3"))
    assert i(("whisper_unload",)) < i(("sum", "m1.md"))     # перед саммари пачки Whisper выгружен
    assert local_env.unloads == [1]                         # модель выгружена один раз — после последней саммари
    assert local_env.llm.start_args[0] == llm_mod.LLM_BATCH_ARGS


def test_md_batch_only_unloads_llm_once_and_md_not_transcribed(ws, local_env, monkeypatch):
    _idle_worker(ws)
    order = spy(monkeypatch, local_env)
    m1, e1 = enqueue_md(local_env, "bb1.md", deferred=True)
    m2, e2 = enqueue_md(local_env, "bb2.md", deferred=True)
    assert e1.wait(10) and e2.wait(10)
    assert m1["status"] == m2["status"] == "done"
    assert [o for o in order if o[0] == "tr"] == []         # .md не распознаются
    assert local_env.unloads == [1]


def test_single_md_does_not_switch_model_to_full_gpu(ws, local_env):
    """Одиночная .md (не пачка) не переводит текстовую модель на весь GPU."""
    _idle_worker(ws)
    job, ev = enqueue_md(local_env, "single.md")
    assert ev.wait(10) and job["status"] == "done"
    assert local_env.llm.start_args == []


# ============================================================ 6. страница (node): .md в выборе файлов

@needs_node
def test_page_md_with_transcribe_shows_message_and_posts_nothing(ws):
    res = run_page(ws, pre="__api.submit(false)",
                   expr="JSON.stringify({up: __api.byId.up.textContent, want: __api.t('mdNeedsSum')})",
                   files=["Лекция.md"])
    out = json.loads(res["result"])
    assert out["up"] == out["want"] and out["up"]           # текст сообщения, не пусто
    assert [f for f in res["fetches"] if f["method"] == "POST"] == []
    assert res["xhr"] == []


@needs_node
def test_page_md_mixed_with_transcribe_sends_nothing_at_all(ws):
    res = run_page(ws, pre="__api.submit(false)", expr="JSON.stringify(null)", files=["a.md", "b.mp3"])
    assert res["xhr"] == []


@needs_node
def test_page_md_with_summary_posts_to_summary_endpoint_with_page_lang(ws):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", files=["Лекция.MD"],
                   storage={"whisperLang": "ru"})
    assert len(res["xhr"]) == 1
    x = res["xhr"][0]
    assert x["url"] == "/v1/summary/md" and x["method"] == "POST"
    assert ["files", "file:Лекция.MD"] in x["form"]
    assert ["summary_lang", "ru"] in x["form"]
    assert "summary" not in [k for k, _ in x["form"]]


@needs_node
def test_page_mixed_md_and_media_with_summary_splits_requests(ws):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify(null)", files=["a.md", "b.mp4"])
    assert [x["url"] for x in res["xhr"]] == ["/v1/summary/md", "/v1/upload"]
    md_form, media_form = res["xhr"][0]["form"], res["xhr"][1]["form"]
    assert ["files", "file:a.md"] in md_form and all(v != "file:b.mp4" for _, v in md_form)
    assert ["files", "file:b.mp4"] in media_form and all(v != "file:a.md" for _, v in media_form)
    assert ["summary", "true"] in media_form


@needs_node
@pytest.mark.xfail(strict=True, reason="BUG: web/app.js postFiles/submit — после успешной загрузки одних .md "
                                       "выбор файлов не очищается (next() без медиа ничего не делает), и повторное "
                                       "«Саммари» отправит те же .md второй раз")
def test_page_md_only_success_clears_file_picker(ws):
    res = run_page(ws, pre="__api.submit(true)", expr="JSON.stringify({files: __api.byId.files.value})",
                   files=["a.md"], values={"files": "C:\\fakepath\\a.md"})
    assert json.loads(res["result"])["files"] == ""
