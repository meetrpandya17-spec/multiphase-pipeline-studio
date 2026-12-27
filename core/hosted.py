"""Guards for low-memory hosting (Render 512 MB, HF Spaces, Streamlit Cloud)."""

from __future__ import annotations

import contextlib
import functools
import gc
import os
import threading
from typing import Callable, Iterator, ParamSpec, TypeVar

_HEAVY_LOCK = threading.RLock()

P = ParamSpec("P")
R = TypeVar("R")


class ServerBusyError(RuntimeError):
    """Raised when a hosted simulation cannot acquire the shared solver lock immediately."""


def is_hosted_env() -> bool:
    """Return True when running on a managed public host (Render / HF Spaces / Streamlit Cloud)."""
    return bool(
        os.environ.get("RENDER")
        or os.environ.get("SPACE_ID")
        or os.environ.get("STREAMLIT_SHARING_MODE")
    )


IS_HOSTED: bool = is_hosted_env()


@contextlib.contextmanager
def hosted_heavy_guard(timeout_s: float = 0.25) -> Iterator[None]:
    """Acquire the process-wide heavy-study lock; raise ServerBusyError if another job holds it."""
    if not is_hosted_env():
        yield
        return
    acquired = _HEAVY_LOCK.acquire(timeout=max(0.0, timeout_s))
    if not acquired:
        raise ServerBusyError(
            "Another simulation is currently running on this shared server. Please wait a few seconds and retry."
        )
    try:
        yield
    finally:
        _HEAVY_LOCK.release()
        gc.collect()


def one_at_a_time(fn: Callable[P, R]) -> Callable[P, R]:
    """Let only one heavy study run per server process; others wait their turn."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with _HEAVY_LOCK:
            try:
                return fn(*args, **kwargs)
            finally:
                if is_hosted_env():
                    gc.collect()

    return wrapper
