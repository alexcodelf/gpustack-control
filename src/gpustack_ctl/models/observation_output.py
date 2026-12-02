"""Incremental observation output, separate from final command responses."""

from __future__ import annotations

import os
import shutil
import sys
import unicodedata
from contextlib import suppress
from typing import Any, TextIO

from ..core.errors import CLIError
from ..output.event_stream import EventStream, scrub_event_identity
from ..output.rendering import download_percentage
from ..output.terminal import terminal_text


class WaitProgress:
    def __init__(
        self,
        mode: str | None,
        *,
        pretty: bool,
        stream: TextIO | None = None,
        identity: dict | None = None,
        label: str = "deploy",
    ):
        self.stream = stream if stream is not None else sys.stderr
        self.label = label
        self.mode = mode or ("auto" if pretty else "quiet")
        if self.mode == "auto":
            self.mode = (
                "tty"
                if self.stream.isatty() and os.environ.get("TERM") != "dumb"
                else "plain"
            )
        self.events = EventStream(self.stream, jsonl=True, identity=identity)
        self.last: dict[str, Any] | None = None
        self.emitted: dict[str, Any] | None = None
        self.last_change = 0.0
        self.active = False
        self.active_lines = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.active:
            self.stream.write("\n\x1b[?25h")
            self.stream.flush()
            self.active = False
            self.active_lines = 0
        if isinstance(exc, CLIError) and self.mode == "jsonl":
            self.events.error(exc)

    def __call__(self, entry: dict[str, Any]) -> None:
        if self.mode == "quiet":
            return
        entry = dict(entry)
        percent = download_percentage(entry.get("download_progress"))
        if percent is None:
            entry.pop("download_progress", None)
        else:
            entry["download_progress"] = percent
        if "instances" in entry:
            entry["instances"] = [
                {
                    **item,
                    "download_progress": download_percentage(
                        item.get("download_progress")
                    ),
                }
                for item in entry["instances"]
            ]
        elapsed = entry.get("elapsed_seconds", 0.0)
        keys = ("phase", "ready_replicas", "download_progress", "observation_stale")
        if (
            self.last is None
            or any(entry.get(k) != self.last.get(k) for k in keys)
            or self._instance_progress(entry) != self._instance_progress(self.last)
        ):
            self.last_change = elapsed
        phase_changed = self.last is not None and entry.get("phase") != self.last.get(
            "phase"
        )
        if isinstance(entry.get("identity"), dict):
            entry["identity"] = scrub_event_identity(entry["identity"])
        self.last = entry
        self.events.identity.update(entry.get("identity") or {})
        if self.mode == "jsonl":
            self.events.emit("progress", scrub_event_identity(entry))
            return
        if self.mode == "plain" and not self._should_emit(entry):
            return
        self.emitted = entry
        phase = entry.get("phase", "waiting")
        parts = [f"[{self.label}] {phase}"]
        percent = entry.get("download_progress")
        if percent is not None:
            if self.mode == "tty":
                blocks = int(percent / 5)
                parts.append("[" + "#" * blocks + "-" * (20 - blocks) + "]")
            parts.append(f"{percent:.2f}% (files)")
        elif phase == "downloading":
            parts.append("download progress unavailable")
        if "ready_replicas" in entry:
            parts.append(
                f"ready {entry['ready_replicas']}/{entry.get('expected_replicas', '?')}"
            )
        parts.append(f"elapsed {elapsed:.0f}s")
        if elapsed - self.last_change >= 30:
            parts.append(f"unchanged {elapsed - self.last_change:.0f}s")
        if entry.get("observation_stale"):
            parts.append(
                f"status update failed; last observed at {entry.get('last_observed_at', 'unknown')}"
            )
        if entry.get("message"):
            parts.append(entry["message"])
        line = terminal_text(" | ".join(parts)).replace("\n", " ")
        if self.mode == "tty":
            if not self.active:
                model_id = self.events.identity.get("model_id")
                if model_id is not None:
                    self.stream.write(
                        f"Logs: gpustackctl --pretty models logs --id {model_id} --follow\n"
                    )
                self.stream.write(
                    "Ctrl+C stops waiting; the deployment is not cancelled.\n\x1b[?25l"
                )
                self.active = True
            elif phase_changed:
                self.stream.write("\n")
            elif self.active_lines > 1:
                self.stream.write(f"\x1b[{self.active_lines - 1}A")
            size = shutil.get_terminal_size((80, 24))
            with suppress(OSError, ValueError):
                size = os.get_terminal_size(self.stream.fileno())
            if size.columns <= 0 or size.lines <= 0:
                size = shutil.get_terminal_size((80, 24))
            width = max(1, size.columns - 1)
            rows = [line]
            instances = sorted(
                entry.get("instances", []),
                key=lambda i: (i.get("state") == "running", str(i.get("id"))),
            )
            limit = min(5, max(0, size.lines - 4))
            for instance in instances[:limit]:
                rows.append(_instance_line(instance))
            if len(instances) > limit:
                rows.append(
                    f"  +{len(instances) - limit} instances; gpustackctl models status --id {self.events.identity.get('model_id')}"
                )
            self.stream.write(
                "\r\x1b[J"
                + "\n".join("\x1b[2K" + _fit_terminal_line(row, width) for row in rows)
            )
            self.active_lines = len(rows)
        else:
            self.stream.write(line + "\n")
            for item in entry.get("instances", []):
                self.stream.write(_instance_line(item) + "\n")
        self.stream.flush()

    def _should_emit(self, entry: dict[str, Any]) -> bool:
        previous = self.emitted
        if previous is None:
            return True
        if any(
            entry.get(k) != previous.get(k)
            for k in ("phase", "ready_replicas", "observation_stale")
        ):
            return True
        before, after = (
            previous.get("download_progress"),
            entry.get("download_progress"),
        )
        if (before is None) != (after is None) or (
            before is not None and abs(after - before) >= 5
        ):
            return True
        before_instances = {i[0]: i[1:] for i in self._instance_progress(previous)}
        after_instances = {i[0]: i[1:] for i in self._instance_progress(entry)}
        if before_instances.keys() != after_instances.keys():
            return True
        for instance_id, (state, percent) in after_instances.items():
            old_state, old_percent = before_instances[instance_id]
            if state != old_state or (old_percent is None) != (percent is None):
                return True
            if old_percent is not None and abs(percent - old_percent) >= 5:
                return True
        return (
            entry.get("elapsed_seconds", 0) - previous.get("elapsed_seconds", 0) >= 30
        )

    @staticmethod
    def _instance_progress(entry):
        return sorted(
            [
                (str(i.get("id")), i.get("state"), i.get("download_progress"))
                for i in entry.get("instances", [])
            ],
            key=lambda item: item[0],
        )


def _fit_terminal_line(text: str, width: int) -> str:
    cells = 0
    for index, char in enumerate(text):
        cells += (
            0
            if unicodedata.combining(char)
            else 2
            if unicodedata.east_asian_width(char) in {"W", "F"}
            else 1
        )
        if cells > width:
            return text[:index]
    return text


def _instance_line(instance: dict) -> str:
    state = instance.get("state") or "unknown"
    detail = f"  instance {instance.get('id')}: {state}"
    percent = instance.get("download_progress")
    if percent is not None:
        if str(state).lower() == "downloading":
            detail += f" {percent:.2f}%"
        else:
            detail += f" (files {percent:.2f}%)"
    return terminal_text(detail).replace("\n", " ")
