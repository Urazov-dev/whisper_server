"""Edge cases of the split of app/jobs/runners.py into runners, url_job, retries and download.for_job.
Offline: no network, no subprocess, no model. Files live in temp folders; time and retry_pause are faked.
Existing tests cover the behaviour of each function; this file covers the wiring between the modules:
patch points, the thread-local download job, the worker dispatch, import cycles and re-exports."""
import ast
import threading
from pathlib import Path

import pytest

from app import config
from app.jobs import retries, runners, url_job
from app.jobs.url_job import _UrlRun, _item_key
from app.sources import download


REPO = Path(__file__).resolve().parent.parent


JOBS_DIR = REPO / "app" / "jobs"


def _imports(path):
    """(module names, (module, name) pairs) from every import statement in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods, pairs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            pairs.update((node.module or "", a.name) for a in node.names)
    return mods, pairs


def _batch_run(tmp_path, monkeypatch, n_items, summary=True, formats=("md",)):
    """A _UrlRun over n_items transcribed items whose .md files are ready for the second phase."""
    items, files, stems, todo = [], {}, {}, []
    for i in range(n_items):
        it = {"rel": f"f{i}.mp3", "url": f"http://example.invalid/{i}", "title": f"T{i}"}
        md = tmp_path / f"f{i}.md"
        md.write_text("# t\n", encoding="utf-8")
        key = _item_key(it)
        items.append(it)
        files[key] = [str(md)]
        stems[key] = ["", f"f{i}"]
        todo.append(key)
    job = {"id": "u1", "kind": "url", "path": "http://example.invalid/list", "title": "List",
           "formats": list(formats), "summary": summary, "status": "running", "outputs": [],
           "resume": {"done": list(files), "files": files, "stems": stems, "sum_todo": todo}}
    run = _UrlRun(job, items, "List")
    summarized = []
    monkeypatch.setattr(run, "summarize_item", lambda key, *a, **k: summarized.append(key))
    return run, items, summarized


def test_batch_phase_switch_is_taken_from_runners_module(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job["id"]))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=2)
    assert run.two_phase is True
    run.summarize_todo(items)
    assert calls == ["u1"]           # the patch in runners is seen by url_job
    assert len(summarized) == 2      # both files summarised after the switch


def test_single_file_batch_does_not_enter_summary_phase(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=1)
    assert run.two_phase is False
    run.summarize_todo(items)
    assert calls == []
    assert len(summarized) == 1


def test_no_summary_requested_clears_todo_without_phase_switch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runners, "enter_summary_phase", lambda job: calls.append(job))
    run, items, summarized = _batch_run(tmp_path, monkeypatch, n_items=2, summary=False)
    run.summarize_todo(items)
    assert calls == [] and summarized == [] and run.todo == []


def test_outputs_exist_patch_in_runners_changes_single_file_stem(tmp_path, monkeypatch):
    run, _, _ = _batch_run(tmp_path, monkeypatch, n_items=1)
    # real check: no file on disk, so the stem is kept as is
    assert run._pick_stem(run.root, "", "clip") == "clip"
    # the same name is taken on disk: a timestamp is appended
    (run.root / "clip.md").write_text("x", encoding="utf-8")
    stem = run._pick_stem(run.root, "", "clip")
    assert stem.startswith("clip_") and stem != "clip"
    # the patch in runners wins over the disk check
    monkeypatch.setattr(runners, "outputs_exist", lambda *a: False)
    assert run._pick_stem(run.root, "", "clip") == "clip"


def test_multi_file_stem_ignores_outputs_exist(tmp_path, monkeypatch):
    # several files: the uniqueness comes from self.used, not from outputs_exist
    run, _, _ = _batch_run(tmp_path, monkeypatch, n_items=2)
    monkeypatch.setattr(runners, "outputs_exist", lambda *a: True)
    assert run._pick_stem(run.root, "", "a") == "a"
    assert run._pick_stem(run.root, "", "a") == "a (2)"


def test_with_retries_pauses_through_retries_retry_pause(monkeypatch):
    pauses = []
    monkeypatch.setattr(retries, "retry_pause", lambda job, delay: pauses.append(delay))
    monkeypatch.setattr(config, "URL_RETRIES", 2)
    monkeypatch.setattr(config, "URL_RETRY_DELAY", 30)
    job = {"id": "r1", "stage": ""}
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= 2:
            raise ConnectionError("connection reset")
        return "ok"

    assert url_job.with_retries(fn, job, "file") == "ok"
    assert pauses == [30, 60]                       # growing pause, 1x then 2x the delay
    assert "повтор 2/2" in job["stage"]


def test_with_retries_zero_retries_raises_without_pause(monkeypatch):
    monkeypatch.setattr(retries, "retry_pause", lambda *a: (_ for _ in ()).throw(AssertionError("pause")))
    monkeypatch.setattr(config, "URL_RETRIES", 0)
    calls = []

    def fn():
        calls.append(1)
        raise ConnectionError("timeout")

    with pytest.raises(ConnectionError):
        url_job.with_retries(fn, {"id": "r2", "stage": ""}, "file")
    assert len(calls) == 1


@pytest.mark.parametrize("exc, expected", [
    (ConnectionError("x"), True),
    (TimeoutError(), True),
    (Exception(), False),                           # empty message is not a network error
    (RuntimeError("Video unavailable"), False),     # permanent error: no retry
    (RuntimeError("HTTP Error 503: Service Unavailable"), True),
    (RuntimeError("ssl: EOF occurred in violation of protocol"), True),
    (RuntimeError("[WinError 10054] connection aborted"), True),
    (RuntimeError("Unsupported URL: http://x"), False),
])
def test_is_network_error_edges(exc, expected):
    assert retries.is_network_error(exc) is expected


def test_for_job_is_per_thread():
    job_a, job_b = {"id": "ta"}, {"id": "tb"}
    seen, ready, done = {}, threading.Event(), threading.Event()

    def other():
        with download.for_job(job_b):
            seen["other"] = download._DL.job
            ready.set()
            done.wait(5)
        seen["other_after"] = getattr(download._DL, "job", None)

    with download.for_job(job_a):
        t = threading.Thread(target=other)
        t.start()
        assert ready.wait(5)
        assert download._DL.job is job_a            # the other thread does not change this one
        done.set()
        t.join(5)
    assert seen == {"other": job_b, "other_after": None}


def test_runners_does_not_import_url_job_or_retries():
    mods, _ = _imports(JOBS_DIR / "runners.py")
    assert "app.jobs.url_job" not in mods
    assert "app.jobs.retries" not in mods


def test_retries_imports_nothing_from_app_jobs():
    mods, _ = _imports(JOBS_DIR / "retries.py")
    assert not [m for m in mods if m.startswith("app.jobs")]
