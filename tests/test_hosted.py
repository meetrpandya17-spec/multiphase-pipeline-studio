"""Unit tests for low-memory hosted-mode serialization guards (core/hosted.py)."""

from __future__ import annotations

import threading
import time

from core.hosted import ServerBusyError, hosted_heavy_guard, is_hosted_env, one_at_a_time


def test_hosted_heavy_guard_raises_when_busy(monkeypatch) -> None:
    """In hosted mode, a second concurrent caller gets ServerBusyError instead of hanging."""
    import pytest

    monkeypatch.setenv("RENDER", "true")
    entered = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with hosted_heavy_guard(timeout_s=0.1):
            entered.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=2.0)
    try:
        with pytest.raises(ServerBusyError):
            with hosted_heavy_guard(timeout_s=0.05):
                pass
    finally:
        release.set()
        t.join(timeout=2.0)


def test_is_hosted_env_detects_managed_hosts(monkeypatch) -> None:
    """is_hosted_env returns True on Render/HF Spaces/Streamlit Cloud and False locally."""
    for var in ("RENDER", "SPACE_ID", "STREAMLIT_SHARING_MODE"):
        monkeypatch.delenv(var, raising=False)
    assert is_hosted_env() is False

    monkeypatch.setenv("RENDER", "true")
    assert is_hosted_env() is True

    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    assert is_hosted_env() is True


def test_one_at_a_time_serializes_concurrent_calls() -> None:
    """Concurrent calls wrapped with one_at_a_time must never overlap."""
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    @one_at_a_time
    def work(value: int) -> int:
        nonlocal active, max_active
        with counter_lock:
            active += 1
            if active > max_active:
                max_active = active
        try:
            time.sleep(0.05)
            return value * 2
        finally:
            with counter_lock:
                active -= 1

    results: list[int] = []
    errors: list[BaseException] = []

    def runner(val: int) -> None:
        try:
            results.append(work(val))
        except BaseException as exc:  # pragma: no cover - assertion guard
            errors.append(exc)

    threads = [threading.Thread(target=runner, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert sorted(results) == [0, 2, 4, 6]
    assert max_active == 1


def test_one_at_a_time_allows_reentrant_call() -> None:
    """Nested wrapped calls on the same thread must not deadlock."""

    @one_at_a_time
    def inner(x: int) -> int:
        return x + 1

    @one_at_a_time
    def outer(x: int) -> int:
        return inner(x) * 3

    assert outer(4) == 15
