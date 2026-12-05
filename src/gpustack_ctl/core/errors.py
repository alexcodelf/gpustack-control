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
        self.code, self.message, self.exit_code = code, message, exit_code
        self.details = details or {}
        # Keep completed observation reports in data rather than error details.
        self.data, self.warnings = data or {}, warnings or []


class _CodedError(CLIError):
    def __init__(self, msg: str, *, details: dict[str, Any] | None = None) -> None:
        c, ec = self._code, self._ec  # type: ignore[attr-defined]
        super().__init__(code=c, message=msg, exit_code=ec, details=details)


def _sub(n: str, c: str, ec: ExitCode, base: type = _CodedError) -> Any:
    return type(n, (base,), {"_code": c, "_ec": ec, "__module__": __name__})


class APIError(CLIError):
    """Error raised on GPUStack API failure or invalid response payload."""

    def __init__(
        self, msg: Any, *, details: Any = None, code: str = "api_error"
    ) -> None:
        super().__init__(
            code=code, message=msg, exit_code=ExitCode.API_ERROR, details=details
        )


_E, _UA = ExitCode, ExitCode.USER_ACTION_REQUIRED
ConfigError = _sub("ConfigError", "config_error", _E.CONFIG_ERROR)
ValidationError = _sub("ValidationError", "validation_error", _E.ARGUMENT_ERROR)
_V = ValidationError
ArgumentError = _sub("ArgumentError", "argument_error", _E.ARGUMENT_ERROR, _V)
PlanExpiredError = _sub("PlanExpiredError", "plan_expired", _E.PLAN_INVALID)
PlanInvalidError = _sub("PlanInvalidError", "plan_invalid", _E.PLAN_INVALID)
UserActionRequiredError = _sub("UserActionRequiredError", "user_action_required", _UA)
WaitTimeoutError = _sub("WaitTimeoutError", "wait_timeout", _UA)
DependencyError = _sub("DependencyError", "dependency_error", _E.UNKNOWN_ERROR)
