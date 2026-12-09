"""Lazy CuPy bootstrap and per-component GPU switches.

GPU acceleration is optional and off by default unless the environment opts in:
  ZOGY_GPU=1                     master switch (default: 1 = auto)
  ZOGY_GPU_ZOGY=1                ZOGY tile FFTs via CuPy
  ZOGY_GPU_BACKGROUND=0          galaxy background model via CuPy -- OFF by default
Set any switch to 0 to disable that component; every path falls back to CPU.

``ZOGY_GPU_BACKGROUND`` defaults to 0 because on 2026-11-04 the GPU background
path was measured for the first time (it had never actually run: a missing
``nvrtc-builtins64_124.dll`` made every attempt raise into a silent CPU
fallback).  Measured on a real 2048^2 M31 frame: CPU 9.20 s vs GPU 13.47 s --
the GPU path is *slower*, it runs in float64, and its background model differs
from the CPU one by rms 5.9 ADU (0.3 sigma of the frame noise).  A slower path
that also moves the science is not an optimisation; it stays opt-in.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def _bootstrap_cuda() -> None:
    """Make CuPy find CUDA via torch-bundled DLLs and nvidia runtime headers."""
    root_env = os.environ.get("ZOGY_CUDA_ROOT", "").strip()
    root = (
        Path(root_env)
        if root_env
        else Path(os.environ.get("TEMP", "/tmp")) / "cuda-torch-root"
    )
    root = root.resolve()
    bin_dir = root / "bin"

    def _publication_ready() -> bool:
        return bool(
            (bin_dir / "nvrtc64_120_0.dll").is_file()
            and any(bin_dir.glob("nvrtc-builtins64_*.dll"))
            and any(bin_dir.glob("cufft64_*.dll"))
        )

    if not _publication_ready():
        _publish_cuda_dlls(bin_dir)
    include_dir = root / "include"
    if not (include_dir / "cuda_fp16.h").is_file():
        import site

        for sp in site.getsitepackages():
            nv = Path(sp) / "nvidia" / "cuda_runtime" / "include"
            if nv.is_dir() and (nv / "cuda_fp16.h").is_file():
                include_dir.mkdir(parents=True, exist_ok=True)
                for h in nv.glob("*.h"):
                    shutil.copy2(h, include_dir / h.name)
                break
    os.environ["CUDA_PATH"] = str(root)
    os.environ["CUDA_PATH_V12_4"] = str(root)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(str(bin_dir))
    except Exception:
        pass


def _publish_cuda_dlls(bin_dir: Path) -> None:
    """Copy the CUDA runtime pieces CuPy needs into one directory.

    Only runs when that directory is incomplete, because ``import torch`` alone
    costs ~2 s and the realtime monitor starts one process per field: paying it
    on every field would spend 60 s a night to save nothing.
    """
    import torch

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if torch_lib.is_dir():
        for dll in torch_lib.glob("*.dll"):
            if dll.name.lower().startswith(
                (
                    "cudart",
                    "cufft",
                    "cublas",
                    "cusolver",
                    "curand",
                    "cufftw",
                    "nvrtc",
                    "nvrtc-builtins",
                    "cusparse",
                    "nvjitlink",
                )
            ):
                shutil.copy2(dll, bin_dir / dll.name)
    # CUDA 12 pip wheels (nvidia-cuda-nvrtc-cu12) carry the ``-builtins64-`` DLL
    # the torch bundle lacks; without it NVRTC loads but every compile fails.
    import site

    for sp in site.getsitepackages():
        for extra in (Path(sp) / "nvidia").glob("*/bin/*.dll"):
            if extra.name.lower().startswith(
                ("nvrtc", "nvrtc-builtins", "cudart", "cufft", "cublas", "nvjitlink")
            ):
                shutil.copy2(extra, bin_dir / extra.name)


def _flag_enabled(name: str) -> bool:
    # Components that were measured to be slower or to move the science default
    # to off; the caller can still turn them on explicitly.
    default = "0" if name == "ZOGY_GPU_BACKGROUND" else "1"
    raw = os.environ.get(name, default).strip().lower()
    return raw not in {"0", "false", "off", "no", ""}


_WARNED: set[str] = set()


def _warn_once(component: str, message: str) -> None:
    """Report a GPU bootstrap failure ONCE per component, on stderr.

    ``get_cupy`` returning None is a legitimate state (CPU fallback), but for two
    months it also masked a broken NVRTC: the caller's ``except Exception`` made
    a 14 s CPU path look like a GPU path.  A missing GPU is normal; a silent one
    is not.
    """
    if component in _WARNED:
        return
    _WARNED.add(component)
    import sys

    print(
        f"[gpu] component {component!r} unavailable, falling back to CPU: {message}",
        file=sys.stderr,
        flush=True,
    )


def get_cupy(component: str = "any"):
    """Return the CuPy module for one component, or None when disabled/unavailable."""
    if not _flag_enabled("ZOGY_GPU"):
        return None
    flag = {
        "zogy": "ZOGY_GPU_ZOGY",
        "background": "ZOGY_GPU_BACKGROUND",
    }.get(component)
    if flag and not _flag_enabled(flag):
        return None
    try:
        _bootstrap_cuda()
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
        _warn_once(component, "no CUDA device reported")
    except Exception as exc:  # noqa: BLE001
        _warn_once(component, f"{type(exc).__name__}: {exc}")
    return None
