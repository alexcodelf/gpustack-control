"""Callback exception suppression must not turn an expired read into success."""

from __future__ import annotations

import signal
import sys
import weakref

import pytest

from gpustack_ctl.core import read_deadline


def test_swallowed_alarm_is_rejected_when_observation_returns(monkeypatch):
    captured = []
    monkeypatch.setattr(
        sys, "unraisablehook", lambda event: captured.append(type(event.exc_value))
    )
    previous = signal.getsignal(signal.SIGALRM)

    class Target:
        pass

    def observed():
        # Deliver the installed handler inside a real weakref callback instead
        # of relying on a race between the timer and garbage collection.
        handler = signal.getsignal(signal.SIGALRM)
        item = Target()
        reference = weakref.ref(item, lambda _: handler(signal.SIGALRM, None))
        del item
        assert reference() is None
        return "must-not-be-accepted"

    with pytest.raises(read_deadline.ReadDeadlineExpired):
        read_deadline.bounded_read(10, observed)
    assert captured == [read_deadline.ReadDeadlineExpired]
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


def test_late_return_is_rejected_even_when_alarm_was_not_delivered(monkeypatch):
    clock = iter((10.0, 12.0))
    monkeypatch.setattr(read_deadline, "monotonic", lambda: next(clock), raising=False)
    with pytest.raises(read_deadline.ReadDeadlineExpired):
        read_deadline.bounded_read(1, lambda: "late-observation")
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


def test_normal_observation_and_original_errors_are_preserved():
    assert read_deadline.bounded_read(10, lambda: 42) == 42
    failure = ValueError("original observation error")

    def observed():
        raise failure

    with pytest.raises(ValueError) as caught:
        read_deadline.bounded_read(10, observed)
    assert caught.value is failure
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
