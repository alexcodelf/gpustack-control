"""Deadline enforcement for synchronous observations in the POSIX CLI."""

from __future__ import annotations

import os
import signal
from argparse import ArgumentTypeError
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from math import isfinite
from threading import Event, Thread, current_thread, get_ident, main_thread
from time import monotonic
from typing import Any

from .errors import DependencyError

_deadline_active = False
_deadline_at: float | None = None
_PA = ("getitimer", "pthread_sigmask", "pthread_kill", "SIGALRM", "ITIMER_REAL")


def is_deadline_active() -> bool:
    """Return whether a synchronous read deadline is active."""
    return _deadline_active


def remaining_seconds() -> float | None:
    """Return remaining seconds on the active read deadline, or None."""
    return None if _deadline_at is None else max(0.0, _deadline_at - monotonic())


def register_read_timeout(parser: Any, *, default: float = 30.0) -> None:
    """Register the --read-timeout option on a command parser."""
    d_lbl = int(default) if float(default).is_integer() else default
    h = f"Total read deadline across all pages (default: {d_lbl} seconds); no partial success."
    kw = {
        "type": _positive_seconds,
        "default": float(default),
        "metavar": "SECONDS",
        "help": h,
    }
    parser.add_argument("--read-timeout", **kw)


def _positive_seconds(value: str) -> float:
    s = float("nan")
    with suppress(ValueError):
        s = float(value)
    if not isfinite(s) or s <= 0:
        raise ArgumentTypeError("read timeout must be finite and positive")
    return s


class ReadDeadlineExpired(BaseException):
    """Raised when a synchronous observation exceeds its deadline."""


def validate_read_deadline_runtime() -> None:
    """Check POSIX main-thread signal availability before bounded reads."""
    ok = current_thread() is main_thread()
    if not ok or not all(hasattr(signal, a) for a in _PA):
        m = "Bounded synchronous observations require the POSIX main thread."
        raise DependencyError(m, details={"reason": "read_deadline_unavailable"})
    bad = _deadline_active or signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0)
    if bad or signal.getsignal(signal.SIGALRM) is None:
        m = "Another timer owns SIGALRM; the CLI cannot safely replace it."
        raise DependencyError(m, details={"reason": "read_deadline_timer_in_use"})


@contextmanager
def read_timeout(seconds: float) -> Iterator[None]:
    """Bound one CLI read and restore caller signal handlers on all exits."""
    global _deadline_active, _deadline_at
    if not isfinite(seconds) or seconds <= 0:
        raise ReadDeadlineExpired()
    validate_read_deadline_runtime()
    prev_alrm = signal.getsignal(signal.SIGALRM)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    dl, owner = monotonic() + seconds, get_ident()
    fired, closing, starting = False, False, True
    pend_int: tuple[int, Any] | None = None
    stop = Event()

    def expired(_s: int, _f: Any) -> None:
        nonlocal fired
        fired = True
        if not closing:
            raise ReadDeadlineExpired()

    def notify() -> None:
        if not stop.wait(max(0, dl - monotonic())):
            signal.pthread_kill(owner, signal.SIGALRM)

    def interrupt(s: int, f: Any) -> None:
        nonlocal pend_int
        if starting or closing:
            pend_int = (s, f)
        elif callable(prev_int):
            prev_int(s, f)

    def flush() -> None:
        nonlocal pend_int
        if pend_int is not None and callable(prev_int):
            s, f = pend_int
            pend_int = None
            prev_int(s, f)

    watcher = Thread(target=notify, name="gpustack-read-deadline")
    blk = {signal.SIGALRM, signal.SIGINT}
    try:
        _deadline_active, _deadline_at = True, dl
        # SIGINT on another thread dispatches on main despite its OS mask.
        if callable(prev_int):
            signal.signal(signal.SIGINT, interrupt)
        signal.pthread_sigmask(signal.SIG_BLOCK, blk)
        signal.signal(signal.SIGALRM, expired)
        if monotonic() >= dl:
            raise ReadDeadlineExpired()
        watcher.start()
        starting = False
        signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        flush()
        yield
    finally:
        closing = True
        signal.pthread_sigmask(signal.SIG_BLOCK, blk)
        try:
            stop.set()
            if watcher.ident is not None:
                watcher.join()
            # Join guarantees no sender enqueues SIGALRM after SIG_IGN discards pending.
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            if prev_alrm is not None:
                signal.signal(signal.SIGALRM, prev_alrm)
        finally:
            _deadline_active, _deadline_at = False, None
            try:
                if callable(prev_int):
                    signal.signal(signal.SIGINT, prev_int)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        flush()
    if fired or monotonic() >= dl:
        raise ReadDeadlineExpired()


def bounded_read(seconds: float, operation: Callable[[], Any]) -> Any:
    """Run a synchronous observation within one finite wall-clock budget."""
    if os.name != "posix":
        if not isfinite(seconds) or seconds <= 0:
            raise ReadDeadlineExpired()
        dl = monotonic() + seconds
        res = operation()
        if monotonic() >= dl:
            raise ReadDeadlineExpired()
        return res
    with read_timeout(seconds):
        return operation()
