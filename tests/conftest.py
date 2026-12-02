"""Shared test isolation.

Saved plans, receipts and snapshots default to ``~/.gpustackctl``. Redirect that
to a private temporary directory for the whole session so tests never write into
the developer's home and never share state between runs.
"""

from __future__ import annotations

import os
import signal
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_state_dir() -> Iterator[Path]:
    """Point every CLI state write at one disposable session directory."""

    with tempfile.TemporaryDirectory(prefix="gpustackctl-state-") as directory:
        previous = os.environ.get("GPUSTACKCTL_STATE_DIR")
        os.environ["GPUSTACKCTL_STATE_DIR"] = directory
        try:
            yield Path(directory)
        finally:
            if previous is None:
                os.environ.pop("GPUSTACKCTL_STATE_DIR", None)
            else:
                os.environ["GPUSTACKCTL_STATE_DIR"] = previous


@pytest.fixture(scope="session", autouse=True)
def default_sigint() -> Iterator[None]:
    """Run the session with a normal SIGINT, as an interactive shell would.

    A shell that starts the suite in the background leaves SIGINT ignored, and
    child processes inherit that. Tests that send SIGINT then fail for a reason
    unrelated to the code under test.
    """

    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
