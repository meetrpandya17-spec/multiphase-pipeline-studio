"""Thread-safe JPype worker pool helper for parallel NeqSim evaluations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, TypeVar

import jpype

from core.fluids import get_jneqsim

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


def run_in_jvm_thread(fn: Callable[[TIn], TOut], item: TIn) -> TOut:
    """Attach the current worker thread to JVM cleanly if needed, run `fn(item)`, then detach."""
    get_jneqsim()
    attached_here = False
    if not jpype.java.lang.Thread.isAttached():
        jpype.java.lang.Thread.attach()
        attached_here = True
    try:
        return fn(item)
    finally:
        if attached_here and jpype.java.lang.Thread.isAttached():
            jpype.java.lang.Thread.detach()


def run_parallel_jvm_tasks(
    items: list[TIn],
    worker_fn: Callable[[TIn], TOut],
    max_workers: int = 4,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[TOut | None], bool]:
    """Execute independent NeqSim tasks across threads with progress & cancellation support.

    Returns `(results_aligned_with_items, was_cancelled)`.
    """
    n = len(items)
    if n == 0:
        return [], False

    get_jneqsim()
    out: list[TOut | None] = [None] * n
    cancelled = False

    if n == 1 or max_workers <= 1:
        for idx, item in enumerate(items):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            out[idx] = run_in_jvm_thread(worker_fn, item)
            if progress_cb is not None:
                progress_cb(idx + 1, n)
        return out, cancelled

    workers = min(max_workers, n)
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_in_jvm_thread, worker_fn, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(futures):
            idx = futures[fut]
            out[idx] = fut.result()
            done_cnt += 1
            if progress_cb is not None:
                progress_cb(done_cnt, n)
            if cancel_check is not None and cancel_check():
                cancelled = True
                for f_rem in futures:
                    if not f_rem.done():
                        f_rem.cancel()
                break
    return out, cancelled
