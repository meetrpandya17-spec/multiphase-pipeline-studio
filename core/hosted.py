"""Guards for low-memory hosting (Render 512 MB, HF Spaces, Streamlit Cloud)."""

from __future__ import annotations

import functools
import os
import threading
from typing import Callable, ParamSpec, TypeVar

_HEAVY_LOCK = threading.RLock()

P = ParamSpec("P")
R = TypeVar("R")


def is_hosted_env() -> bool:
    """Return True when running on a managed public host (Render / HF Spaces / Streamlit Cloud)."""
    return bool(
        os.environ.get("RENDER")
        or os.environ.get("SPACE_ID")
        or os.environ.get("STREAMLIT_SHARING_MODE")
    )


IS_HOSTED: bool = is_hosted_env()


def one_at_a_time(fn: Callable[P, R]) -> Callable[P, R]:
    """Let only one heavy study run per server process; others wait their turn."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with _HEAVY_LOCK:
            return fn(*args, **kwargs)

    return wrapper
