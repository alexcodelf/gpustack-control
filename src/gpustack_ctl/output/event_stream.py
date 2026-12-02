"""Incremental JSONL and human-readable event streaming."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

from ..core.errors import CLIError
from ..core.redaction import redact_error_payload
from .terminal import terminal_text


def scrub_event_identity(identity: dict[str, Any] | None) -> dict[str, Any]:
    if not identity:
        return {}
    cleaned = redact_error_payload({"data": dict(identity)})
    data = cleaned.get("data") if isinstance(cleaned, dict) else None
    return data if isinstance(data, dict) else {}


class EventStream:
    def __init__(self, stream: TextIO, *, jsonl: bool, identity: dict | None = None):
        self.stream = stream
        self.jsonl = jsonl
        self.identity = scrub_event_identity(identity)
        self.sequence = 0
        self._line_open = False

    def emit(self, kind: str, data: dict[str, Any]) -> None:
        self.sequence += 1
        if kind in {"error", "warning"} and isinstance(data, dict):
            payload_data: dict[str, Any] = redact_error_payload(data)
        elif kind == "progress" and isinstance(data, dict):
            payload_data = scrub_event_identity(data)
        elif isinstance(data, dict) and isinstance(data.get("identity"), dict):
            payload_data = {
                **data,
                "identity": scrub_event_identity(data["identity"]),
            }
        else:
            payload_data = data
        if self.jsonl:
            event = {
                "schema_version": 1,
                "type": kind,
                "sequence": self.sequence,
                "observed_at": datetime.now(UTC).isoformat(),
                "identity": scrub_event_identity(self.identity),
                "data": payload_data,
            }
            self.stream.write(
                json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n"
            )
        elif kind == "log":
            text = terminal_text(
                payload_data["text"].replace("\r\n", "\n").replace("\r", "\n")
            )
            self.stream.write(text)
            if text:
                self._line_open = not text.endswith("\n")
        else:
            if self._line_open:
                self.stream.write("\n")
                self._line_open = False
            message = payload_data.get("message") or payload_data.get("reason") or kind
            self.stream.write(f"[{kind}] {terminal_text(str(message))}\n")
        self.stream.flush()

    def error(self, error: CLIError) -> None:
        if not self.jsonl and self.stream is not sys.stderr:
            EventStream(sys.stderr, jsonl=False, identity=self.identity).error(error)
            return
        raw_payload = {
            "code": error.code,
            "message": error.message,
            "details": error.details,
        }
        redacted_payload = redact_error_payload(raw_payload)
        payload = (
            redacted_payload if isinstance(redacted_payload, dict) else raw_payload
        )
        self.emit("error", payload)
        if not self.jsonl:
            details = payload.get("details")
            if isinstance(details, dict):
                for candidate in details.get("instances", []):
                    if isinstance(candidate, dict):
                        self.stream.write(
                            f"Instance {candidate.get('id')}: {terminal_text(str(candidate.get('state') or 'unknown'))}; select with --instance-id\n"
                        )
                for command in details.get("suggested_commands", []):
                    self.stream.write(f"Next: {terminal_text(str(command))}\n")
        self.emit("end", {"reason": error.code, "exit_code": int(error.exit_code)})
