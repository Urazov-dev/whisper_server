"""app/startup/cuda_dlls.py: NVIDIA bin folders are added to the DLL search path."""

import os
from pathlib import Path

import pytest

from app.startup import cuda_dlls
from helpers import clean_env, entry


@pytest.mark.skipif(os.name != "nt", reason="CUDA DLL folders are Windows only")
def test_add_nvidia_dll_dirs_registers_bin_folders(entry, tmp_path, monkeypatch, clean_env):
    import site

    sp = tmp_path / "site"
    (sp / "nvidia" / "cublas" / "bin").mkdir(parents=True)
    (sp / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
    (sp / "nvidia" / "empty").mkdir(parents=True)  # no bin: ignored
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(sp)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path / "no-user-site"))
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p), raising=False)
    monkeypatch.setenv("PATH", "C:\\Windows")
    cuda_dlls.add_nvidia_dll_dirs()
    assert sorted(Path(p).parent.name for p in added) == ["cublas", "cudnn"]
    assert os.environ["PATH"].split(os.pathsep)[-1] == "C:\\Windows"
    assert len(os.environ["PATH"].split(os.pathsep)) == 3
