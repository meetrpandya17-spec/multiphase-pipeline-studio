"""Guards for low-memory hosting (Render 512 MB)."""

from __future__ import annotations

import functools
import os
import threading
from typing import Callable, ParamSpec, TypeVar

IS_HOSTED = bool(os.environ.get("RENDER"))
_HEAVY_LOCK = threading.RLock()

P = ParamSpec("P")
R = TypeVar("R")


def one_at_a_time(fn: Callable[P, R]) -> Callable[P, R]:
    """Let only one heavy study run per server process; others wait their turn."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with _HEAVY_LOCK:
            return fn(*args, **kwargs)

    return wrapper
