"""Helpers for long CPU jobs."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor


def full_speed() -> None:
    """Ask Windows not to power-throttle this process. By default Windows can confine background
    processes to a laptop's low-power cores, which made ten solver workers share about two cores.
    Affects only the calling process; does nothing on other systems."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    s = State(1, 1, 0)                        # control execution speed throttling: off
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))


def _start(init, initargs) -> None:
    full_speed()
    if init:
        init(*initargs)


def pool(workers: int = 8, init=None, initargs=()) -> ProcessPoolExecutor:
    """Worker processes with one math thread each (many small matrices: more threads are slower)."""
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"
    return ProcessPoolExecutor(workers, initializer=_start, initargs=(init, initargs))
