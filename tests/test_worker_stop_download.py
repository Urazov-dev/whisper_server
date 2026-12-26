"""app/jobs/worker.py and the job services: stopping a job while a link downloads."""

import threading
from pathlib import Path

import pytest

from app import config
from app.jobs import store, url_job
from helpers import (
    AUDIO,
    WS,
    isolated,
    make_url_job,
    scripts,
    sleep_download,
    wait_status_stop_download,
    wait_until as wait_until_stop_download,
    worker_stop_download,
)


@pytest.mark.usefixtures("isolated")
def test_stop_running_twice_is_harmless(worker_stop_download, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rr"] = make_url_job("rr", status="queued")
    worker_stop_download.put("rr")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    assert WS.stop_job("rr")["was"] == "running"
    assert WS.stop_job("rr")["was"] == "running"
    assert wait_status_stop_download("rr", ("stopped",)) == "stopped"


@pytest.mark.usefixtures("isolated")
def test_stop_all_stops_queued_and_running(worker_stop_download, monkeypatch, scripts):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["run1"] = make_url_job("run1", status="queued")
    WS.JOBS["wait1"] = make_url_job("wait1", status="queued", path="https://example.com/other")
    worker_stop_download.put("run1")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    r = WS.stop_all_jobs()
    assert "wait1" in r["stopped"] and "run1" in r["stopping"]
    assert WS.JOBS["wait1"]["status"] == "stopped"
    assert wait_status_stop_download("run1", ("stopped",)) == "stopped"


@pytest.mark.usefixtures("isolated")
def test_rerun_after_stopped_download_completes_in_same_folder(worker_stop_download, monkeypatch, scripts, isolated):
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["rs"] = make_url_job("rs", status="queued")
    worker_stop_download.put("rs")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    WS.stop_job("rs")
    assert wait_status_stop_download("rs", ("stopped",)) == "stopped"
    # the worker clears stop_requested in its finally block, a moment after the status
    wait_until_stop_download(lambda: "stop_requested" not in WS.JOBS["rs"], msg="stop flag cleared")
    folder = WS.JOBS["rs"].get("output_dir")

    # second run: the audio downloads normally
    monkeypatch.setattr(url_job, "item_audio", lambda item: AUDIO)
    WS.rerun_job("rs")
    assert wait_status_stop_download("rs", ("done",)) == "done"
    assert WS.JOBS["rs"]["reruns"] == 1
    assert WS.JOBS["rs"]["output_dir"] == folder  # the same results folder
    assert (Path(folder) / "Лекция 1.md").exists()


@pytest.mark.usefixtures("isolated")
def test_state_file_has_no_stop_flags_after_stop(worker_stop_download, monkeypatch, scripts):
    """After the job is removed the last snapshot on disk holds no internal stop flags.
    The file is read right after the worker writes it (from the same thread): a parallel read disturbs os.replace on Windows."""
    seen = sleep_download(monkeypatch, scripts)
    WS.JOBS["sf"] = make_url_job("sf", status="queued")
    written = threading.Event()
    real_save = store.save_jobs

    def spy_save():
        real_save()
        if "sf" not in WS.JOBS and not written.is_set():
            written.set()

    monkeypatch.setattr(store, "save_jobs", spy_save)
    worker_stop_download.put("sf")
    wait_until_stop_download(lambda: "proc" in seen, msg="download started")
    WS.delete_job("sf", files=False)  # pending_delete together with stop_requested
    assert written.wait(10), "state was not saved after the job was removed"
    text = Path(config.STATE_FILE).read_text(encoding="utf-8")
    assert '"sf"' not in text
    assert "stop_requested" not in text and "pending_delete" not in text
