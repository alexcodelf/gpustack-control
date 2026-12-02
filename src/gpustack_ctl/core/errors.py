"""Shared exception types for CLI command execution."""

from __future__ import annotations

from typing import Any

from .exit_codes import ExitCode


class CLIError(Exception):
    """Base exception mapped to a structured CLI error payload."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        exit_code: ExitCode = ExitCode.UNKNOWN_ERROR,
        details: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        warnings: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.details = details or {}
        # A completed observation may fail its objective and still carry a
        # useful report. Keep that report in data, not buried in error details.
        self.data = data or {}
        self.warnings = warnings or []


class ConfigError(CLIError):
    """Raised when required runtime configuration is missing or invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="config_error",
            message=message,
            exit_code=ExitCode.CONFIG_ERROR,
            details=details,
        )


class ValidationError(CLIError):
    """Raised when user input or locally derived data is invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="validation_error",
            message=message,
            exit_code=ExitCode.ARGUMENT_ERROR,
            details=details,
        )


class ArgumentError(ValidationError):
    """Raised for parser-level argument failures."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)
        self.code = "argument_error"


class APIError(CLIError):
    """Raised for remote GPUStack API failures."""

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        code: str = "api_error",
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            exit_code=ExitCode.API_ERROR,
            details=details,
        )


class PlanExpiredError(CLIError):
    """Raised when a deployment plan is no longer valid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="plan_expired",
            message=message,
            exit_code=ExitCode.PLAN_INVALID,
            details=details,
        )


class PlanInvalidError(CLIError):
    """Raised when a deployment plan contract is structurally unsupported."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="plan_invalid",
            message=message,
            exit_code=ExitCode.PLAN_INVALID,
            details=details,
        )


class UserActionRequiredError(CLIError):
    """Raised when the user must confirm or fix something before continuing."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="user_action_required",
            message=message,
            exit_code=ExitCode.USER_ACTION_REQUIRED,
            details=details,
        )


class WaitTimeoutError(CLIError):
    """Raised when a long-running action does not become ready in time."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="wait_timeout",
            message=message,
            exit_code=ExitCode.USER_ACTION_REQUIRED,
            details=details,
        )


class DependencyError(CLIError):
    """Raised when a required runtime dependency is unavailable."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            code="dependency_error",
            message=message,
            exit_code=ExitCode.UNKNOWN_ERROR,
            details=details,
        )
