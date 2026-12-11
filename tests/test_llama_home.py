"""LLAMA_HOME and the start / stop script paths of the text LLM (app.summary.llm).

Offline and fast: only the module constants are checked, no script is run, no process is started,
no network is used. LLM_* values are read at import time, so the module is reloaded under a
monkeypatched environment; the fixture restores the environment and the original module attributes
afterwards, so other tests keep the objects they imported (classes, the llm singleton, constants).
Scripts are Windows paths: the tests build expected values with os.path (ntpath on Windows)."""
import importlib
import os

import pytest


MODULE = "app.summary.llm"


ENV_NAMES = ("LLAMA_HOME", "LLM_START_SCRIPT", "LLM_STOP_SCRIPT")


START_NAME = "start-text-qwen4.ps1"


STOP_NAME = "stop-llama.ps1"


DEFAULT_HOME = r"C:\Projects\llama"


@pytest.fixture
def reload_llm(monkeypatch):
    """Return a function: reload_llm(**env) reloads the module with only the given env values set."""
    mod = importlib.import_module(MODULE)
    snapshot = dict(vars(mod))

    def _reload(**env):
        for name in ENV_NAMES:
            monkeypatch.delenv(name, raising=False)  # the machine may already have these set
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(mod)

    yield _reload

    # restore the environment first, then the original objects of the module
    monkeypatch.undo()
    vars(mod).update(snapshot)


def test_llama_home_set_puts_both_scripts_under_it(reload_llm):
    # a folder with a space and Cyrillic letters, as on a real Windows profile
    home = r"D:\Инструменты\llama cpp"
    mod = reload_llm(LLAMA_HOME=home)

    assert mod.LLAMA_HOME == home
    assert mod.LLM_START_SCRIPT == os.path.join(home, "scripts", START_NAME)
    assert mod.LLM_STOP_SCRIPT == os.path.join(home, "scripts", STOP_NAME)


def test_llama_home_with_trailing_backslash_has_no_double_separator(reload_llm):
    mod = reload_llm(LLAMA_HOME="D:\\llama\\")

    assert mod.LLM_START_SCRIPT == "D:\\llama\\scripts\\" + START_NAME
    assert mod.LLM_STOP_SCRIPT == "D:\\llama\\scripts\\" + STOP_NAME


def test_llama_home_unset_falls_back_to_default_folder(reload_llm):
    mod = reload_llm()  # no LLAMA_HOME, no script overrides

    assert mod.LLAMA_HOME == DEFAULT_HOME
    assert mod.LLM_START_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", START_NAME)
    assert mod.LLM_STOP_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", STOP_NAME)


def test_explicit_script_paths_win_over_llama_home(reload_llm):
    start = r"E:\custom\start.ps1"
    stop = r"E:\custom\stop.ps1"
    mod = reload_llm(LLAMA_HOME=r"D:\llama", LLM_START_SCRIPT=start, LLM_STOP_SCRIPT=stop)

    assert mod.LLM_START_SCRIPT == start
    assert mod.LLM_STOP_SCRIPT == stop


def test_only_start_script_set_stop_still_follows_llama_home(reload_llm):
    mod = reload_llm(LLAMA_HOME=r"D:\llama", LLM_START_SCRIPT=r"E:\custom\start.ps1")

    assert mod.LLM_START_SCRIPT == r"E:\custom\start.ps1"
    assert mod.LLM_STOP_SCRIPT == os.path.join(r"D:\llama", "scripts", STOP_NAME)


def test_only_stop_script_set_start_still_follows_llama_home(reload_llm):
    mod = reload_llm(LLAMA_HOME=r"D:\llama", LLM_STOP_SCRIPT=r"E:\custom\stop.ps1")

    assert mod.LLM_STOP_SCRIPT == r"E:\custom\stop.ps1"
    assert mod.LLM_START_SCRIPT == os.path.join(r"D:\llama", "scripts", START_NAME)


def test_empty_llama_home_falls_back_to_default_folder(reload_llm):
    mod = reload_llm(LLAMA_HOME="")

    assert mod.LLM_START_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", START_NAME)
    assert mod.LLM_STOP_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", STOP_NAME)


def test_blank_llama_home_falls_back_to_default_folder(reload_llm):
    mod = reload_llm(LLAMA_HOME="   ")

    assert mod.LLM_START_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", START_NAME)
    assert mod.LLM_STOP_SCRIPT == os.path.join(DEFAULT_HOME, "scripts", STOP_NAME)
