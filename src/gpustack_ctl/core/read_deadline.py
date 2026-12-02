"""Deadline enforcement for synchronous observations in the POSIX CLI.

A joined watchdog sends a scoped signal to interrupt ordinary SDK reads; a monotonic check rejects
late returns when a callback swallows the interrupt. Python cannot force signal
delivery inside every extension, so transport I/O limits still apply. Only use
this around observations, never deployment writes.
"""

from __future__ import annotations

import os
import signal
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from threading import Event, Thread, current_thread, get_ident, main_thread
from time import monotonic
from typing import TypeVar

from .errors import DependencyError

T = TypeVar("T")
_deadline_active = False


def register_read_timeout(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--read-timeout",
        type=_positive_seconds,
        default=30.0,
        metavar="SECONDS",
        help="Total read deadline across all pages (default: 30 seconds); no partial success.",
    )


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise ArgumentTypeError("read timeout must be finite and positive") from exc
    if not isfinite(seconds) or seconds <= 0:
        raise ArgumentTypeError("read timeout must be finite and positive")
    return seconds


class ReadDeadlineExpired(BaseException):
    """Leave SDK compatibility/error fallbacks immediately when the budget ends."""


def validate_read_deadline_runtime() -> None:
    """Check observation support before any write that promises a later wait."""
    if current_thread() is not main_thread() or not all(
        hasattr(signal, name)
        for name in (
            "getitimer",
            "pthread_sigmask",
            "pthread_kill",
            "SIGALRM",
            "ITIMER_REAL",
        )
    ):
        raise DependencyError(
            "Bounded synchronous observations require the POSIX main thread.",
            details={"reason": "read_deadline_unavailable"},
        )
    if (
        _deadline_active
        or signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0)
        or signal.getsignal(signal.SIGALRM) is None
    ):
        raise DependencyError(
            "Another timer owns SIGALRM; the CLI cannot safely replace it.",
            details={"reason": "read_deadline_timer_in_use"},
        )


@contextmanager
def read_timeout(seconds: float) -> Iterator[None]:
    """Bound one CLI read and restore the caller's signal handler on all exits.

    Fail explicitly when embedded in a worker thread or another alarm owner;
    silently replacing an application's timer would be unsafe. The CLI already
    requires POSIX for its local session locks and runs observations on main.
    """
    global _deadline_active
    if not isfinite(seconds) or seconds <= 0:
        raise ReadDeadlineExpired()
    validate_read_deadline_runtime()
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_interrupt = signal.getsignal(signal.SIGINT)
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    deadline = monotonic() + seconds
    interrupted = False
    starting = True
    closing = False
    pending_interrupt = None
    stopped = Event()
    owner = get_ident()

    def expired(signum, frame):
        nonlocal interrupted
        interrupted = True
        if not closing:
            raise ReadDeadlineExpired()

    def notify():
        if not stopped.wait(max(0, deadline - monotonic())):
            signal.pthread_kill(owner, signal.SIGALRM)

    def interrupt(signum, frame):
        nonlocal pending_interrupt
        if starting or closing:
            pending_interrupt = (signum, frame)
        else:
            previous_interrupt(signum, frame)

    def dispatch_pending_interrupt():
        nonlocal pending_interrupt
        if pending_interrupt is not None:
            notification = pending_interrupt
            pending_interrupt = None
            previous_interrupt(*notification)

    watcher = Thread(target=notify, name="gpustack-read-deadline")
    try:
        _deadline_active = True
        # SIGINT received on another thread can dispatch a Python handler on
        # main despite its mask. Defer that callback across start/join too.
        if callable(previous_interrupt):
            signal.signal(signal.SIGINT, interrupt)
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM, signal.SIGINT})
        signal.signal(signal.SIGALRM, expired)
        if monotonic() >= deadline:
            raise ReadDeadlineExpired()
        watcher.start()
        starting = False
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        dispatch_pending_interrupt()
        yield
    finally:
        closing = True
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM, signal.SIGINT})
        try:
            stopped.set()
            if watcher.ident is not None:
                watcher.join()
            # Unlike setitimer(0), join proves no sender can enqueue another
            # alarm after pending delivery is discarded and SIG_DFL restored.
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            if previous_handler is not None:
                signal.signal(signal.SIGALRM, previous_handler)
        finally:
            _deadline_active = False
            try:
                if callable(previous_interrupt):
                    signal.signal(signal.SIGINT, previous_interrupt)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        dispatch_pending_interrupt()
    # Callbacks can suppress exceptions, and teardown can discard a late alarm.
    # Neither makes an observation that exceeded its deadline successful.
    if interrupted or monotonic() >= deadline:
        raise ReadDeadlineExpired()


def bounded_read(seconds: float, operation: Callable[[], T]) -> T:
    """Run a synchronous observation inside one finite wall-clock budget."""
    if os.name != "posix":
        if not isfinite(seconds) or seconds <= 0:
            raise ReadDeadlineExpired()
        deadline = monotonic() + seconds
        result = operation()
        if monotonic() >= deadline:
            raise ReadDeadlineExpired()
        return result
    with read_timeout(seconds):
        return operation()
