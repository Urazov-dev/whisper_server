"""CUDA DLLs on Windows from the pip packages nvidia-cublas-cu12 / nvidia-cudnn-cu12.
Layer: adapter (site-packages folders, os.add_dll_directory and PATH of this process).

Main: add_nvidia_dll_dirs() — every <site-packages>/nvidia/*/bin is added to the DLL search path and to the
front of PATH; does nothing outside Windows.
Used by: whisper_server.prepare(), before ctranslate2 is imported by app.config. Depends on: nothing in app.
Easy to break: it must run before the first CUDA call, otherwise cuBLAS / cuDNN are not found.
"""

import os
from pathlib import Path


def add_nvidia_dll_dirs():
    if os.name != "nt":
        return
    import site

    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for root in roots:
        nv = Path(root) / "nvidia"
        if not nv.is_dir():
            continue
        for bin_dir in nv.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
