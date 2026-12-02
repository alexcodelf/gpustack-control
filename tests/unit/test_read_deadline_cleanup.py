"""Alarm teardown must not kill the caller or retain an armed handler."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from gpustack_ctl.core import read_deadline
from gpustack_ctl.core.errors import DependencyError


@pytest.mark.parametrize(
    "scenario",
    [
        "pending_alarm",
        "alarm_during_join",
        "alarm_before_block",
        "alarm_during_start",
        "sender_in_flight",
        "thread_start_error",
        "nested",
        "swallowed_deadline",
        "keyboard_interrupt",
        "sigint_during_start",
        "sigint_during_join",
        "repeated_deadlines",
        "normal_return",
        "body_error",
        "custom_handler",
        "late_kernel_delivery",
    ],
)
def test_alarm_cleanup_survives_pending_or_interrupting_signal(scenario):
    script = dedent(
        """
        import signal
        import sys
        import time
        import threading
        from gpustack_ctl.core import read_deadline
        from gpustack_ctl.core.errors import DependencyError
        from gpustack_ctl.core.read_deadline import ReadDeadlineExpired, read_timeout

        scenario = sys.argv[1]
        if scenario == "custom_handler":
            signal.signal(signal.SIGALRM, lambda *_: None)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        original_handler = signal.getsignal(signal.SIGALRM)
        original_interrupt = signal.getsignal(signal.SIGINT)
        original_setitimer = signal.setitimer
        original_signal = signal.signal
        original_mask = signal.pthread_sigmask
        original_start = threading.Thread.start
        original_join = threading.Thread.join
        original_kill = signal.pthread_kill
        entered = threading.Event()
        release = threading.Event()
        interrupt_at = threading.Event()
        interrupt_sent = threading.Event()
        helper = None
        before_mask = original_mask(signal.SIG_BLOCK, set())
        initial_mask = None
        injected = False
        body_error = ValueError("original observation error")
        caught_error = None
        kernel_callback_in_flight = False

        if scenario == "pending_alarm":
            initial_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        elif scenario == "alarm_during_join":
            def join(self, *args, **kwargs):
                signal.raise_signal(signal.SIGALRM)
                return original_join(self, *args, **kwargs)
            threading.Thread.join = join
        elif scenario == "alarm_before_block":
            def block(how, mask):
                global injected
                if (how == signal.SIG_BLOCK and signal.SIGALRM in mask
                    and signal.getsignal(signal.SIGALRM) != original_handler
                    and not injected):
                    injected = True
                    signal.raise_signal(signal.SIGALRM)
                return original_mask(how, mask)
            signal.pthread_sigmask = block
        elif scenario == "alarm_during_start":
            def start(self):
                original_start(self)
                signal.raise_signal(signal.SIGALRM)
            threading.Thread.start = start
        elif scenario == "thread_start_error":
            def start(self):
                raise body_error
            threading.Thread.start = start
        elif scenario == "sender_in_flight":
            def send(owner, signum):
                entered.set()
                assert release.wait(2), "cleanup did not join the sender"
                return original_kill(owner, signum)
            def join(self, *args, **kwargs):
                assert signal.getsignal(signal.SIGALRM) != original_handler
                release.set()
                return original_join(self, *args, **kwargs)
            signal.pthread_kill = send
            threading.Thread.join = join
        elif scenario in ("sigint_during_start", "sigint_during_join"):
            def interrupt():
                assert interrupt_at.wait(2)
                # This thread has SIGINT unblocked. Python dispatches its
                # handler on main even while main's OS signal mask blocks it.
                signal.raise_signal(signal.SIGINT)
                interrupt_sent.set()
            helper = threading.Thread(target=interrupt)
            helper.start()
            if scenario == "sigint_during_start":
                def start(self):
                    original_start(self)
                    interrupt_at.set()
                    assert interrupt_sent.wait(2)
                threading.Thread.start = start
            else:
                def join(self, *args, **kwargs):
                    interrupt_at.set()
                    assert interrupt_sent.wait(2)
                    return original_join(self, *args, **kwargs)
                threading.Thread.join = join
        elif scenario == "late_kernel_delivery":
            # Model an already-running kernel callout: cancelling its timer
            # does not join the callback that will subsequently send SIGALRM.
            def timer(which, seconds, interval=0):
                global kernel_callback_in_flight
                result = original_setitimer(which, seconds, interval)
                if seconds:
                    kernel_callback_in_flight = True
                return result
            def restore(signum, handler):
                result = original_signal(signum, handler)
                if handler == original_handler and kernel_callback_in_flight:
                    signal.raise_signal(signal.SIGALRM)
                return result
            signal.setitimer = timer
            signal.signal = restore

        if scenario == "repeated_deadlines":
            for i in range(2000):
                try:
                    with read_timeout((1, 2, 5, 10)[i % 4] / 1_000_000):
                        for _ in range(i % 40):
                            pass
                except ReadDeadlineExpired:
                    pass
                assert signal.getsignal(signal.SIGALRM) == original_handler
                assert original_mask(signal.SIG_BLOCK, set()) == before_mask

        timed_out = False
        user_interrupted = False
        short = initial_mask is not None or scenario in ("sender_in_flight", "swallowed_deadline")
        try:
            with read_timeout(0.01 if short else 10):
                if initial_mask is not None:
                    wait_until = time.monotonic() + 2.0
                    while (
                        signal.SIGALRM not in signal.sigpending()
                        and time.monotonic() < wait_until
                    ):
                        time.sleep(0.005)
                    assert signal.SIGALRM in signal.sigpending()
                elif scenario == "body_error":
                    raise body_error
                elif scenario == "keyboard_interrupt":
                    raise KeyboardInterrupt()
                elif scenario == "sender_in_flight":
                    assert entered.wait(2), "sender did not reach its deadline"
                elif scenario == "swallowed_deadline":
                    try:
                        time.sleep(1)
                    except ReadDeadlineExpired:
                        pass
                elif scenario == "nested":
                    try:
                        with read_timeout(1):
                            raise AssertionError("nested deadline was accepted")
                    except DependencyError as error:
                        assert error.details["reason"] == "read_deadline_timer_in_use"
        except ReadDeadlineExpired:
            timed_out = True
        except ValueError as error:
            caught_error = error
        except KeyboardInterrupt:
            user_interrupted = True
            assert scenario in ("keyboard_interrupt", "sigint_during_start", "sigint_during_join")

        if helper is not None:
            original_join(helper)
            assert user_interrupted

        if initial_mask is not None:
            assert signal.SIGALRM in original_mask(signal.SIG_BLOCK, set())
            signal.pthread_sigmask(signal.SIG_SETMASK, initial_mask)
            assert timed_out
        if scenario == "alarm_before_block":
            assert injected and timed_out
        if scenario in ("alarm_during_start", "sender_in_flight", "swallowed_deadline"):
            assert timed_out
        if scenario in ("normal_return", "body_error", "custom_handler"):
            assert not timed_out
        assert caught_error is (body_error if scenario in ("body_error", "thread_start_error") else None)
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
        assert signal.getsignal(signal.SIGALRM) == original_handler
        assert signal.getsignal(signal.SIGINT) == original_interrupt
        assert original_mask(signal.SIG_BLOCK, set()) == before_mask
        assert not any(t.name == "gpustack-read-deadline" for t in threading.enumerate())
        read_deadline.validate_read_deadline_runtime()
        print("cleanup verified")
        """
    )
    root = Path(__file__).resolve().parents[2]
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GPUSTACK_", "RUN_GPUSTACK_"))
    }
    environment.update(PYTHONPATH=str(root / "src"), PYTHONFAULTHANDLER="1")
    installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
    if installed:
        environment.pop("PYTHONPATH")
        environment.pop("PYTHONHOME", None)
    python = str(Path(installed).with_name("python")) if installed else sys.executable
    result = subprocess.run(
        [python, "-I" if installed else "-B", "-c", script, scenario],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"{scenario}: exit={result.returncode}, "
        f"stdout={result.stdout!r}, stderr={result.stderr!r}"
    )
    assert result.stdout.strip() == "cleanup verified"


@pytest.mark.parametrize("capability", ["getitimer", "pthread_sigmask", "pthread_kill"])
def test_missing_signal_support_is_rejected_before_observation(monkeypatch, capability):
    monkeypatch.delattr(read_deadline.signal, capability)
    with pytest.raises(DependencyError) as caught:
        with read_deadline.read_timeout(1):
            pytest.fail("unsupported observation must not start")
    assert caught.value.details == {"reason": "read_deadline_unavailable"}
