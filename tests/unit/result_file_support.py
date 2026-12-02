"""Inject storage faults below the result-file interface, using real private files."""

from __future__ import annotations

import errno
import os
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def result_file_fault(*phases):
    fdopen = os.fdopen
    streams = []

    def fail(phase):
        if phase in phases:
            raise OSError(errno.ENOSPC, "synthetic-storage-secret")

    class FaultyStream:
        def __init__(self, fd, *args, **kwargs):
            self.stream = fdopen(fd, *args, **kwargs)
            self.close_count = 0
            streams.append(self)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, text):
            fail("write")
            return self.stream.write(text)

        def flush(self):
            fail("flush")
            return self.stream.flush()

        def close(self):
            self.close_count += 1
            self.stream.close()
            # The injected close error does not imply that bytes were lost.
            fail("close")

    fsync = os.fsync

    def sync(fd):
        fail("fsync")
        return fsync(fd)

    def open_stream(fd, mode="r", *args, **kwargs):
        if mode == "w":
            return FaultyStream(fd, mode, *args, **kwargs)
        return fdopen(fd, mode, *args, **kwargs)

    with (
        patch("gpustack_ctl.runtime.operation_records.os.fdopen", open_stream),
        patch("gpustack_ctl.runtime.operation_records.os.fsync", sync),
    ):
        yield streams
