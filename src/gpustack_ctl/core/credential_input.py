"""One bounded credential boundary for configuration, inference and access snippets."""

from __future__ import annotations

from .errors import ArgumentError, CLIError
from .file_input import read_credential_file_bytes, read_stdin_bytes

MAX_CREDENTIAL_BYTES = 8192


def read_credential(
    *, value: str | None = None, path: str | None = None, use_stdin: bool = False
) -> str | None:
    """Read one token without disclosing it; callers own prompting and authorization."""
    if sum((value is not None, path is not None, use_stdin)) > 1:
        raise ArgumentError(
            "Choose only one credential input: explicit value, private file or piped stdin."
        )
    if value is None and path is None and not use_stdin:
        return None
    try:
        if path is not None:
            raw = read_credential_file_bytes(path, max_bytes=MAX_CREDENTIAL_BYTES)
            value = raw.decode("utf-8")
        elif use_stdin:
            value = read_stdin_bytes(max_bytes=MAX_CREDENTIAL_BYTES).decode("utf-8")
        if value is None:
            raise ValueError("credential input missing")
        if len(value.encode("utf-8")) > MAX_CREDENTIAL_BYTES:
            raise ValueError("credential too large")
        value = value.strip()
        if not value or any(
            not character.isprintable() or character.isspace() for character in value
        ):
            raise ValueError("credential must be a single nonempty token")
    except (OSError, UnicodeError, ValueError, CLIError):
        raise ArgumentError(
            "Credential input must be one nonempty token of at most 8192 bytes; files must be private regular files or read-only mounted secret files in non-writable directories. TTY stdin is not a credential pipe.",
            details={"reason": "credential_input_invalid"},
        ) from None
    return value
