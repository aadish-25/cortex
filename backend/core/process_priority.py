"""Keep Windows from power-throttling this process.

Windows 11 runs threads of processes it considers background work (no focused window, such as a
server started from a terminal) in its efficiency mode: lower clock speed, efficiency cores. Plain
Python barely notices, but the ONNX reranker and embedder run several threads that wait for each
other after every layer, so one slowed thread stalls all of them. Measured on a hybrid-core laptop
on 2026-12-18: the same 25-chunk rerank took 10-11 s in the throttled server and 0.74 s once the
process was opted out with the call below.

The opt-out is per process and lasts until it exits, so every process that runs local models
(API server, Celery worker) calls this at start. Does nothing on other platforms.
"""
import logging
import sys

logger = logging.getLogger(__name__)

_PROCESS_POWER_THROTTLING = 4  # ProcessPowerThrottling (PROCESS_INFORMATION_CLASS)
_THROTTLING_CURRENT_VERSION = 1
_THROTTLING_EXECUTION_SPEED = 0x1
_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4


def disable_power_throttling() -> bool:
    """Ask Windows never to throttle this process. Returns True when the call succeeded."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        mask = _THROTTLING_EXECUTION_SPEED | _THROTTLING_IGNORE_TIMER_RESOLUTION
        # ControlMask = what we decide; StateMask = 0 means "off" for each of those.
        state = _State(_THROTTLING_CURRENT_VERSION, mask, 0)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)
        )
        if not ok:
            logger.warning("Could not turn off Windows power throttling (error %s)", ctypes.get_last_error())
            return False
        logger.info("Windows power throttling turned off for this process")
        return True
    except Exception as exc:  # never block startup on this
        logger.warning("Could not turn off Windows power throttling: %s", exc)
        return False
